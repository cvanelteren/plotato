"""Figure, AxesGrid, and top-level `subplots` / `figure` entrypoints for Plotato."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import sys
import weakref
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._plotato import (
    FigureHandle,
    available_backends,
    available_geo_projections,
    available_journals,
    embed_html_runtime_js as _rust_embed_html_runtime_js,
    journal_preset_info as _journal_preset_info,
)
from ._typing import (
    BackendName,
    FigureFormatKwargs,
    LegendLoc,
    Unpack,
    _FigureAxesBroadcastKwargs,
)
from . import axes as _axes_mod

if TYPE_CHECKING:
    from .gridspec import GridSpec
    from .viewer import LiveViewerSession

_MultiPanelCount = Literal[
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20
]
from .axes import (
    Axes,
    Mappable,
    _Affine2D,
    _ArtistHandle,
    _INSET_COLORBAR_LOCS,
    _coerce_colorbar_length,
    _coerce_colorbar_width_pt,
    _coerce_fontsize_pt,
    _coerce_unit_pt,
    _normalize_guide_loc,
)
from .colors import (
    Colormap,
    Cycle,
    parse_color_rgba,
    resolve_cmap_name,
    resolve_cycle_spec,
    to_hex,
)
from .legends import (
    LegendEntry,
    _build_legend_entries,
    _extract_mappable_color,
    _handle_to_entry_dict,
    _resolve_country_geometry as _legend_resolve_country_geometry,
    _rgba_dict_to_hex,
    _series_variant_to_entry,
)
from .rc import rc
from .units import units

# Route Axes.legend() through the unified, spec-aware legend entry builder.
_axes_mod._handle_to_entry_dict = _handle_to_entry_dict
_axes_mod._build_legend_entries = _build_legend_entries

_GEO_2_TO_1_PROJECTIONS = frozenset(
    {
        "platecarree",
        "mercator",
        "robinson",
        "mollweide",
        "equal_earth",
        "hammer",
        "aitoff",
        "sinu",
        "eck1",
        "eck2",
        "eck3",
        "eck4",
        "eck5",
        "eck6",
        "kav7",
        "wintri",
        "mill",
        "cea",
        "behrmann",
        "gall",
        "peters",
        "igh",
    }
)

_ABC_START_TEMPLATES = frozenset(
    {
        "a",
        "a.",
        "(a)",
        "[a]",
        "a)",
        "A",
        "A.",
        "(A)",
        "[A]",
        "A)",
        "1",
        "1.",
        "(1)",
        "[1]",
        "1)",
    }
)


def _index_to_alpha(idx: int, upper: bool) -> str:
    n = int(idx)
    base = ord("A") if upper else ord("a")
    chars: list[str] = []
    while True:
        chars.append(chr(base + (n % 26)))
        if n < 26:
            break
        n = n // 26 - 1
    return "".join(reversed(chars))


def _format_abc_style(style: str, idx: int) -> str:
    if "a" in style:
        return style.replace("a", _index_to_alpha(idx, False), 1)
    if "A" in style:
        return style.replace("A", _index_to_alpha(idx, True), 1)
    if "1" in style:
        return style.replace("1", str(idx + 1), 1)
    return f"{style}{_index_to_alpha(idx, False)}"


def _default_proj_aspect(proj_item: Any) -> float:
    """Return natural width/height aspect ratio for a reference subplot projection."""
    if proj_item is None:
        return 1.0
    if isinstance(proj_item, Proj):
        return _default_proj_aspect(proj_item.name)
    crs_params = _extract_cartopy_crs_params(proj_item)
    if crs_params is not None:
        return 2.0 if crs_params[0] in _GEO_2_TO_1_PROJECTIONS else 1.0
    if isinstance(proj_item, str):
        p = proj_item.strip().lower()
        if p in ("ternary", "simplex"):
            return 1.16
        canon = _GEO_PROJECTION_ALIASES.get(p)
        if canon in _GEO_2_TO_1_PROJECTIONS:
            return 2.0
    return 1.0


_SERDE_MARKER_TO_SPEC: dict[str, str] = {
    "None": "none",
    "Circle": "o",
    "Square": "s",
    "TriangleUp": "^",
    "TriangleDown": "v",
    "Diamond": "D",
    "Plus": "+",
    "Cross": "x",
    "Star": "*",
    "Hexagon": "h",
}


def _list_has_none(seq: Any) -> bool:
    return isinstance(seq, list) and any(item is None for item in seq)


def _restore_nan_1d(seq: Sequence[Any]) -> np.ndarray:
    return np.array(
        [float("nan") if v is None else float(v) for v in seq], dtype=np.float64
    )


def _restore_nan_2d(seq: Sequence[Any], nrows: int, ncols: int) -> np.ndarray:
    return _restore_nan_1d(seq).reshape((int(nrows), int(ncols)))


def _split_finite_runs(
    body: dict[str, Any], keys: tuple[str, ...]
) -> list[dict[str, Any]]:
    """Split a contiguous curve/band series at `None` (`NaN`) gaps without inventing `0.0`."""
    arrays = [body.get(k) for k in keys]
    if not all(isinstance(a, list) for a in arrays):
        return [body]
    n = min(len(a) for a in arrays)
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for i in range(n):
        valid = all(a[i] is not None for a in arrays)
        if valid:
            if start is None:
                start = i
        elif start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, n))
    if not runs:
        empty_body = dict(body)
        for k in keys:
            empty_body[k] = []
        return [empty_body]
    out: list[dict[str, Any]] = []
    for seg_idx, (s0, s1) in enumerate(runs):
        seg = dict(body)
        for k in keys:
            seg[k] = body[k][s0:s1]
        if seg_idx > 0 and "label" in seg:
            seg["label"] = None
        out.append(seg)
    return out


def _filter_indices(
    body: dict[str, Any],
    required_keys: tuple[str, ...],
    optional_aligned_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Drop entries where any required coordinate is `None`, keeping aligned arrays in lockstep."""
    req_lists = [body.get(k) for k in required_keys]
    if not all(isinstance(a, list) for a in req_lists):
        return body
    n = min(len(a) for a in req_lists)
    keep: list[int] = []
    for i in range(n):
        if any(a[i] is None for a in req_lists):
            continue
        ok = True
        for ok_key in optional_aligned_keys:
            opt = body.get(ok_key)
            if (
                isinstance(opt, list)
                and len(opt) == n
                and ok_key not in ("category_labels", "labels", "colors")
                and opt[i] is None
            ):
                ok = False
                break
        if ok:
            keep.append(i)
    cleaned = dict(body)
    for k in required_keys:
        src = body[k]
        cleaned[k] = [src[i] for i in keep]
    for ok_key in optional_aligned_keys:
        opt = body.get(ok_key)
        if isinstance(opt, list):
            if len(opt) == n:
                cleaned[ok_key] = [opt[i] for i in keep]
            elif ok_key not in ("category_labels", "labels", "colors"):
                cleaned[ok_key] = [v for v in opt if v is not None]
    return cleaned


def _roundtrip_spec_doc(spec_doc: dict[str, Any]) -> FigureHandle:
    """Round-trip a mutated `FigureSpec` dict through `FigureHandle.from_json` preserving `NaN` semantics."""
    deferred_readds: list[tuple[int, str, dict[str, Any]]] = []

    def _sanitize_series_list(axes_id: int, series_list: list[Any]) -> list[Any]:
        new_series: list[Any] = []
        for item in series_list:
            if not (isinstance(item, dict) and len(item) == 1):
                new_series.append(item)
                continue
            variant, body = next(iter(item.items()))
            if not isinstance(body, dict):
                new_series.append(item)
                continue

            if variant == "Line":
                if _list_has_none(body.get("x")) or _list_has_none(body.get("y")):
                    for seg in _split_finite_runs(body, ("x", "y")):
                        new_series.append({"Line": seg})
                else:
                    new_series.append(item)
            elif variant == "Line3D":
                if (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("z"))
                ):
                    for seg in _split_finite_runs(body, ("x", "y", "z")):
                        new_series.append({"Line3D": seg})
                else:
                    new_series.append(item)
            elif variant == "FillBetween":
                if (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y1"))
                    or _list_has_none(body.get("y2"))
                ):
                    for seg in _split_finite_runs(body, ("x", "y1", "y2")):
                        new_series.append({"FillBetween": seg})
                else:
                    new_series.append(item)
            elif variant == "Scatter":
                if (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("sizes"))
                    or _list_has_none(body.get("c_values"))
                ):
                    new_series.append(
                        {
                            "Scatter": _filter_indices(
                                body, ("x", "y"), ("sizes", "c_values")
                            )
                        }
                    )
                else:
                    new_series.append(item)
            elif variant == "Scatter3D":
                if (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("z"))
                    or _list_has_none(body.get("sizes"))
                    or _list_has_none(body.get("c_values"))
                ):
                    new_series.append(
                        {
                            "Scatter3D": _filter_indices(
                                body, ("x", "y", "z"), ("sizes", "c_values")
                            )
                        }
                    )
                else:
                    new_series.append(item)
            elif variant == "Bar":
                if (
                    _list_has_none(body.get("positions"))
                    or _list_has_none(body.get("heights"))
                    or _list_has_none(body.get("bottoms"))
                ):
                    new_series.append(
                        {
                            "Bar": _filter_indices(
                                body,
                                ("positions", "heights"),
                                ("bottoms", "category_labels"),
                            )
                        }
                    )
                else:
                    new_series.append(item)
            elif variant == "ErrorBar":
                has_xy_none = _list_has_none(body.get("x")) or _list_has_none(
                    body.get("y")
                )
                has_err_none = _list_has_none(body.get("xerr")) or _list_has_none(
                    body.get("yerr")
                )
                if has_err_none:
                    deferred_readds.append((axes_id, "ErrorBar", body))
                elif has_xy_none:
                    new_series.append(
                        {
                            "ErrorBar": _filter_indices(
                                body, ("x", "y"), ("xerr", "yerr")
                            )
                        }
                    )
                else:
                    new_series.append(item)
            elif variant in ("Stem", "HexBin"):
                if _list_has_none(body.get("x")) or _list_has_none(body.get("y")):
                    new_series.append({variant: _filter_indices(body, ("x", "y"))})
                else:
                    new_series.append(item)
            elif variant in ("Quiver", "Barbs"):
                if (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("u"))
                    or _list_has_none(body.get("v"))
                ):
                    new_series.append(
                        {variant: _filter_indices(body, ("x", "y", "u", "v"))}
                    )
                else:
                    new_series.append(item)
            elif variant == "Histogram":
                if _list_has_none(body.get("values")):
                    cleaned = dict(body)
                    cleaned["values"] = [v for v in body["values"] if v is not None]
                    new_series.append({"Histogram": cleaned})
                else:
                    new_series.append(item)
            elif variant in ("BoxPlot", "ViolinPlot"):
                pos = body.get("positions")
                grps = body.get("groups")
                needs_clean = _list_has_none(pos) or (
                    isinstance(grps, list)
                    and any(
                        isinstance(g, dict) and _list_has_none(g.get("values"))
                        for g in grps
                    )
                )
                if needs_clean and isinstance(pos, list) and isinstance(grps, list):
                    keep_p: list[Any] = []
                    keep_g: list[Any] = []
                    for p_val, g_val in zip(pos, grps):
                        if p_val is None:
                            continue
                        if isinstance(g_val, dict) and isinstance(
                            g_val.get("values"), list
                        ):
                            g_clean = dict(g_val)
                            g_clean["values"] = [
                                v for v in g_val["values"] if v is not None
                            ]
                            keep_g.append(g_clean)
                        else:
                            keep_g.append(g_val)
                        keep_p.append(p_val)
                    cleaned = dict(body)
                    cleaned["positions"] = keep_p
                    cleaned["groups"] = keep_g
                    new_series.append({variant: cleaned})
                else:
                    new_series.append(item)
            elif variant == "Pie":
                if _list_has_none(body.get("values")) or _list_has_none(
                    body.get("explode")
                ):
                    new_series.append(
                        {
                            "Pie": _filter_indices(
                                body, ("values",), ("labels", "colors", "explode")
                            )
                        }
                    )
                else:
                    new_series.append(item)
            elif variant == "Image":
                if _list_has_none(body.get("data")):
                    deferred_readds.append((axes_id, "Image", body))
                else:
                    new_series.append(item)
            elif variant == "QuadMesh":
                if (
                    _list_has_none(body.get("z"))
                    or _list_has_none(body.get("x_edges"))
                    or _list_has_none(body.get("y_edges"))
                ):
                    deferred_readds.append((axes_id, "QuadMesh", body))
                else:
                    new_series.append(item)
            elif variant == "Contour":
                if (
                    _list_has_none(body.get("z"))
                    or _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("levels"))
                ):
                    deferred_readds.append((axes_id, "Contour", body))
                else:
                    new_series.append(item)
            elif variant == "Surface3D":
                if (
                    _list_has_none(body.get("z"))
                    or _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                ):
                    deferred_readds.append((axes_id, "Surface3D", body))
                else:
                    new_series.append(item)
            elif variant == "StreamPlot":
                if (
                    _list_has_none(body.get("u"))
                    or _list_has_none(body.get("v"))
                    or _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                ):
                    deferred_readds.append((axes_id, "StreamPlot", body))
                else:
                    new_series.append(item)
            elif variant in ("TriColor", "TriContour"):
                has_xyz_none = (
                    _list_has_none(body.get("x"))
                    or _list_has_none(body.get("y"))
                    or _list_has_none(body.get("z"))
                )
                has_lvl_none = _list_has_none(body.get("levels"))
                if has_xyz_none or has_lvl_none:
                    cleaned = dict(body)
                    if has_lvl_none and isinstance(body.get("levels"), list):
                        cleaned["levels"] = [v for v in body["levels"] if v is not None]
                    if has_xyz_none:
                        xs_v = body.get("x") or []
                        ys_v = body.get("y") or []
                        zs_v = body.get("z") or []
                        n_v = min(len(xs_v), len(ys_v), len(zs_v))
                        old_to_new: dict[int, int] = {}
                        nx, ny, nz = [], [], []
                        for idx in range(n_v):
                            if (
                                xs_v[idx] is not None
                                and ys_v[idx] is not None
                                and zs_v[idx] is not None
                            ):
                                old_to_new[idx] = len(nx)
                                nx.append(xs_v[idx])
                                ny.append(ys_v[idx])
                                nz.append(zs_v[idx])
                        cleaned["x"] = nx
                        cleaned["y"] = ny
                        cleaned["z"] = nz
                        tris = body.get("triangles")
                        if isinstance(tris, list):
                            cleaned["triangles"] = [
                                [old_to_new[t[0]], old_to_new[t[1]], old_to_new[t[2]]]
                                for t in tris
                                if len(t) == 3
                                and t[0] in old_to_new
                                and t[1] in old_to_new
                                and t[2] in old_to_new
                            ]
                    new_series.append({variant: cleaned})
                else:
                    new_series.append(item)
            else:
                new_series.append(item)
        return new_series

    def _walk_axes(ax_dict: Any) -> None:
        if not isinstance(ax_dict, dict):
            return
        aid = int(ax_dict.get("id", -1))
        if isinstance(ax_dict.get("series"), list) and aid >= 0:
            ax_dict["series"] = _sanitize_series_list(aid, ax_dict["series"])
        for twin_k in ("twin_x", "twin_y"):
            _walk_axes(ax_dict.get(twin_k))
        for list_k in ("extra_twins", "secondary_axes"):
            for child in ax_dict.get(list_k) or ():
                _walk_axes(child)
        for wrap_k in ("panels", "insets"):
            for wrapper in ax_dict.get(wrap_k) or ():
                if isinstance(wrapper, dict):
                    _walk_axes(wrapper.get("axes"))

    for ax_item in spec_doc.get("axes") or ():
        _walk_axes(ax_item)

    new_handle = FigureHandle.from_json(json.dumps(spec_doc))

    for aid, variant, body in deferred_readds:
        if variant == "Image":
            nrows, ncols = int(body["nrows"]), int(body["ncols"])
            interp = body.get("interpolation")
            interp_str = str(interp).lower() if isinstance(interp, str) else None
            new_handle.add_image(
                aid,
                _restore_nan_2d(body["data"], nrows, ncols),
                extent=body.get("extent"),
                colormap=body.get("colormap"),
                vmin=body.get("vmin"),
                vmax=body.get("vmax"),
                origin_lower=bool(body.get("origin_lower", False)),
                interpolation=interp_str,
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
                zorder=body.get("zorder"),
            )
        elif variant == "QuadMesh":
            nrows, ncols = int(body["nrows"]), int(body["ncols"])
            new_handle.add_quadmesh(
                aid,
                _restore_nan_1d(body["x_edges"]),
                _restore_nan_1d(body["y_edges"]),
                _restore_nan_2d(body["z"], nrows, ncols),
                colormap=body.get("colormap"),
                vmin=body.get("vmin"),
                vmax=body.get("vmax"),
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
                zorder=body.get("zorder"),
            )
        elif variant == "Contour":
            nrows, ncols = int(body["nrows"]), int(body["ncols"])
            lvls_raw = body.get("levels")
            lvls = (
                [float(v) for v in lvls_raw if v is not None]
                if isinstance(lvls_raw, list)
                else None
            )
            new_handle.add_contour(
                aid,
                _restore_nan_1d(body["x"]),
                _restore_nan_1d(body["y"]),
                _restore_nan_2d(body["z"], nrows, ncols),
                levels=lvls if lvls else None,
                filled=bool(body.get("filled", False)),
                colormap=body.get("colormap"),
                vmin=body.get("vmin"),
                vmax=body.get("vmax"),
                linewidth=float(body.get("linewidth", 1.0)),
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
                zorder=body.get("zorder"),
                extend=body.get("extend"),
            )
        elif variant == "Surface3D":
            nrows, ncols = int(body["nrows"]), int(body["ncols"])
            new_handle.add_surface3d(
                aid,
                _restore_nan_1d(body["x"]),
                _restore_nan_1d(body["y"]),
                _restore_nan_2d(body["z"], nrows, ncols),
                colormap=body.get("colormap"),
                vmin=body.get("vmin"),
                vmax=body.get("vmax"),
                wireframe=bool(body.get("wireframe", False)),
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
            )
        elif variant == "StreamPlot":
            nrows, ncols = int(body["nrows"]), int(body["ncols"])
            col_hex = (
                _rgba_dict_to_hex(body["color"])
                if isinstance(body.get("color"), dict)
                else None
            )
            new_handle.add_streamplot(
                aid,
                _restore_nan_1d(body["x"]),
                _restore_nan_1d(body["y"]),
                _restore_nan_2d(body["u"], nrows, ncols),
                _restore_nan_2d(body["v"], nrows, ncols),
                density=float(body.get("density", 1.0)),
                color=col_hex,
                colormap=body.get("colormap"),
                linewidth=float(body.get("linewidth", 1.0)),
                arrow_size=float(body.get("arrow_size", 1.0)),
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
                zorder=body.get("zorder"),
            )
        elif variant == "ErrorBar":
            col_hex = (
                _rgba_dict_to_hex(body["color"])
                if isinstance(body.get("color"), dict)
                else None
            )
            mk_raw = body.get("marker")
            mk_spec = _SERDE_MARKER_TO_SPEC.get(str(mk_raw), None) if mk_raw else None
            xerr_raw = body.get("xerr")
            yerr_raw = body.get("yerr")
            new_handle.add_errorbar(
                aid,
                _restore_nan_1d(body["x"]),
                _restore_nan_1d(body["y"]),
                xerr=_restore_nan_1d(xerr_raw) if isinstance(xerr_raw, list) else None,
                yerr=_restore_nan_1d(yerr_raw) if isinstance(yerr_raw, list) else None,
                color=col_hex,
                linewidth=float(body.get("linewidth", 1.0)),
                capsize=float(body.get("capsize", 3.0)),
                marker=mk_spec,
                markersize=float(body.get("markersize", 4.0)),
                alpha=float(body.get("alpha", 1.0)),
                label=body.get("label"),
                zorder=body.get("zorder"),
            )

    return new_handle


_INTERACTIVE_MODE: bool = False
_CURRENT_FIGURE: Figure | None = None

_VALID_EXTEND = frozenset({"neither", "min", "max", "both"})

JOURNAL_SIZES: dict[str, float] = {
    "nat1": 3.5039,
    "nat2": 7.2047,
    "aaas1": 2.1654,
    "aaas2": 4.7244,
    "agu1": 3.7402,
    "agu2": 7.4803,
    "agu3": 3.7402,
    "agu4": 7.4803,
    "ams1": 3.2,
    "ams2": 4.5,
    "ams3": 5.5,
    "ams4": 6.5,
    "pnas1": 3.4252,
    "pnas2": 4.4882,
    "pnas3": 7.0079,
    "jas1": 3.2,
    "jas2": 5.5,
    "jgr1": 3.7402,
    "jgr2": 7.4803,
}


def _coerce_unit_in(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        return float(
            units(value, numeric="in", dest="in", fontsize=float(rc["font.size"]))
        )
    return float(value)


def _coerce_spacing_pt(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if len(value) == 0:
            return None
        if len(value) == 1:
            value = value[0]
        else:
            pts = [
                float(
                    units(v, numeric="em", dest="pt", fontsize=float(rc["font.size"]))
                )
                for v in value
            ]
            return float(sum(pts) / len(pts))
    elif isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        if value.size == 1:
            value = value.item()
        else:
            pts = [
                float(
                    units(v, numeric="em", dest="pt", fontsize=float(rc["font.size"]))
                )
                for v in value.ravel()
            ]
            return float(sum(pts) / len(pts))
    return float(units(value, numeric="em", dest="pt", fontsize=float(rc["font.size"])))


def _coerce_label_list(value: Any) -> list[str] | None:
    if value is None:
        return None
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


def _opt_bool(val: Any) -> bool | None:
    if val is None:
        return None
    return bool(val)


def _coerce_color_arg(color: Any) -> str | None:
    if color is None:
        return None
    if isinstance(color, str):
        return color
    return to_hex(color, keep_alpha=True)


def _parse_share_arg(val: Any) -> tuple[Any, int | None]:
    """Return `(share_mode_for_rust, share_level_u8_or_None)` from bool, int 0..4, or str."""
    if val is None:
        return None, None
    if isinstance(val, bool):
        return val, (3 if val else 0)
    if isinstance(val, (int, np.integer)):
        lvl = int(val)
        if lvl < 0 or lvl > 4:
            raise ValueError(f"share level integer must be in 0..=4, got {lvl}")
        mode = "none" if lvl < 2 else "auto"
        return mode, lvl
    if isinstance(val, str):
        key = val.strip().lower()
        str_levels: dict[str, tuple[str, int | None]] = {
            "none": ("none", 0),
            "false": ("none", 0),
            "0": ("none", 0),
            "labels": ("none", 1),
            "label": ("none", 1),
            "labs": ("none", 1),
            "1": ("none", 1),
            "limits": ("auto", 2),
            "limit": ("auto", 2),
            "lims": ("auto", 2),
            "2": ("auto", 2),
            "auto": ("auto", 3),
            "true": ("auto", 3),
            "3": ("auto", 3),
            "all": ("all", 3),
            "4": ("auto", 4),
            "panels": ("auto", 4),
            "row": ("row", None),
            "rows": ("row", None),
            "col": ("col", None),
            "cols": ("col", None),
        }
        if key in str_levels:
            return str_levels[key]
        raise ValueError(f"Unknown share mode {val!r}")
    raise TypeError(f"share must be bool, int (0..4), or str, got {type(val).__name__}")


def _is_ax_index_key(key: Any) -> bool:
    if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
        return True
    if isinstance(key, tuple) and len(key) > 0:
        return all(
            isinstance(k, (int, np.integer)) and not isinstance(k, bool) for k in key
        )
    return False


def _is_per_axes_dict(val: Any) -> bool:
    return (
        isinstance(val, dict) and len(val) > 0 and all(_is_ax_index_key(k) for k in val)
    )


def _parse_geo_side_flags(
    labels: Any = None,
    lonlabels: Any = None,
    latlabels: Any = None,
    *,
    init: tuple[bool, bool, bool, bool] = (False, False, False, False),
) -> tuple[bool, bool, bool, bool]:
    """Parse UltraPlot geo `(labels, lonlabels, latlabels)` into `(top, bottom, left, right)` booleans."""
    top_on, bot_on, left_on, right_on = init

    def _apply_side_str(
        tok: str, default_sides: tuple[str, ...]
    ) -> tuple[bool | None, bool | None, bool | None, bool | None]:
        t = tok.strip().lower()
        if t in ("", "none", "false", "off", "neither"):
            return (
                False if "t" in default_sides else None,
                False if "b" in default_sides else None,
                False if "l" in default_sides else None,
                False if "r" in default_sides else None,
            )
        if t in ("both", "all"):
            return (
                True if "t" in default_sides else None,
                True if "b" in default_sides else None,
                True if "l" in default_sides else None,
                True if "r" in default_sides else None,
            )
        if t in ("true", "on"):
            return (
                None,
                True if "b" in default_sides else None,
                True if "l" in default_sides else None,
                None,
            )
        word_map = {"top": "t", "bottom": "b", "left": "l", "right": "r"}
        chars = word_map.get(t, t)
        has_t = "t" in chars
        has_b = "b" in chars
        has_l = "l" in chars
        has_r = "r" in chars
        return (
            True if has_t else (False if "t" in default_sides else None),
            True if has_b else (False if "b" in default_sides else None),
            True if has_l else (False if "l" in default_sides else None),
            True if has_r else (False if "r" in default_sides else None),
        )

    if labels is not None:
        if isinstance(labels, bool):
            if labels:
                bot_on = True
                left_on = True
            else:
                top_on = bot_on = left_on = right_on = False
        elif isinstance(labels, str):
            st, sb, sl, sr = _apply_side_str(labels, ("t", "b", "l", "r"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif isinstance(labels, (tuple, list)) and len(labels) == 4:
            left_on, right_on, bot_on, top_on = (bool(v) for v in labels)
        elif bool(labels):
            bot_on = True
            left_on = True
        else:
            top_on = bot_on = left_on = right_on = False

    if lonlabels is not None:
        if isinstance(lonlabels, bool):
            if lonlabels:
                bot_on = True
            else:
                top_on = bot_on = False
        elif isinstance(lonlabels, str):
            st, sb, sl, sr = _apply_side_str(lonlabels, ("t", "b"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif bool(lonlabels):
            bot_on = True
        else:
            top_on = bot_on = False

    if latlabels is not None:
        if isinstance(latlabels, bool):
            if latlabels:
                left_on = True
            else:
                left_on = right_on = False
        elif isinstance(latlabels, str):
            st, sb, sl, sr = _apply_side_str(latlabels, ("l", "r"))
            if st is not None:
                top_on = st
            if sb is not None:
                bot_on = sb
            if sl is not None:
                left_on = sl
            if sr is not None:
                right_on = sr
        elif bool(latlabels):
            left_on = True
        else:
            left_on = right_on = False

    return top_on, bot_on, left_on, right_on


def _format_axes_list(axes_list: Sequence[Axes], kwargs: dict[str, Any]) -> None:
    if not axes_list or not kwargs:
        return
    shared_kw: dict[str, Any] = {}
    per_axes_kw: list[dict[str, Any]] = [{} for _ in axes_list]
    n_axes = len(axes_list)

    for k, v in kwargs.items():
        if _is_per_axes_dict(v):
            flat_ints: list[int] = []
            for raw_key in v.keys():
                if isinstance(raw_key, tuple):
                    flat_ints.extend(int(x) for x in raw_key)
                else:
                    flat_ints.append(int(raw_key))
            zero_based = 0 in flat_ints
            for raw_key, item_val in v.items():
                indices = (
                    [int(x) for x in raw_key]
                    if isinstance(raw_key, tuple)
                    else [int(raw_key)]
                )
                for idx in indices:
                    if zero_based or idx < 0:
                        ax_i = idx if idx >= 0 else n_axes + idx
                    else:
                        ax_i = idx - 1
                    if not (0 <= ax_i < n_axes):
                        raise IndexError(
                            f"per-axes format index {idx} out of range for {n_axes} axes"
                        )
                    per_axes_kw[ax_i][k] = item_val
        else:
            shared_kw[k] = v

    for ax, p_kw in zip(axes_list, per_axes_kw):
        if shared_kw or p_kw:
            merged = {**shared_kw, **p_kw} if p_kw else dict(shared_kw)
            meta = getattr(ax, "_format_meta", None)
            if isinstance(meta, dict):
                if "labels" in merged and merged["labels"] is not None:
                    meta["_raw_geo_labels"] = merged["labels"]
                if "lonlabels" in merged and merged["lonlabels"] is not None:
                    meta["_raw_geo_lonlabels"] = merged["lonlabels"]
                if "latlabels" in merged and merged["latlabels"] is not None:
                    meta["_raw_geo_latlabels"] = merged["latlabels"]
                if "ocean" in merged and merged["ocean"] is not None:
                    meta["_geo_ocean_enabled"] = bool(merged["ocean"])
                if "land" in merged and merged["land"] is not None:
                    meta["_geo_land_enabled"] = bool(merged["land"])
                # In UltraPlot, `oceancolor` / `landcolor` only style the fill when
                # `ocean=True` / `land=True` is also enabled.
                if (
                    "oceancolor" in merged
                    and merged.get("ocean") is None
                    and not meta.get("_geo_ocean_enabled", False)
                ):
                    merged.pop("oceancolor", None)
                if (
                    "landcolor" in merged
                    and merged.get("land") is None
                    and not meta.get("_geo_land_enabled", False)
                ):
                    merged.pop("landcolor", None)
            ax.format(**merged)


_BACKEND_ALIASES: dict[str, str] = {
    "auto": "auto",
    "wgpu-fast": "wgpu-fast",
    "wgpu_fast": "wgpu-fast",
    "fast": "wgpu-fast",
    "gpu-fast": "wgpu-fast",
    "gpu_fast": "wgpu-fast",
    "wgpu-quality": "wgpu-quality",
    "wgpu_quality": "wgpu-quality",
    "quality": "wgpu-quality",
    "gpu": "wgpu-quality",
    "wgpu": "wgpu-quality",
    "cpu": "cpu",
    "cpu-raster": "cpu",
    "cpu_raster": "cpu",
    "tiny-skia": "cpu",
    "tiny_skia": "cpu",
    "skia": "cpu",
    "resvg": "cpu",
    "svg": "svg",
    "pdf": "pdf",
    "html": "html",
    "typst": "typst",
    "typ": "typst",
    "latex": "typst",
}

_CURRENT_BACKEND: str = "auto"
if rc.is_explicit("backend"):
    _rc_backend = rc.get("backend")
    if isinstance(_rc_backend, str) and _rc_backend.strip():
        _CURRENT_BACKEND = _rc_backend.strip()

_NOTEBOOK_FORMATS: frozenset[str] = frozenset({"auto", "png", "svg", "html", "pdf"})
_CURRENT_NOTEBOOK_FORMAT: str = "auto"

_SHOW_MODES: frozenset[str] = frozenset({"auto", "inline", "gpui"})
_CURRENT_SHOW_MODE: str = "auto"


def set_show_mode(mode: str) -> str:
    """Set how ``fig.show()`` displays figures (``"auto"``, ``"inline"``, or ``"gpui"``)."""
    global _CURRENT_SHOW_MODE
    if not isinstance(mode, str):
        raise TypeError(f"show mode must be a str, got {type(mode).__name__}")
    key = mode.strip().lower()
    if key in ("window", "desktop", "native"):
        key = "gpui"
    if key not in _SHOW_MODES:
        raise ValueError(
            f"Unknown show mode {mode!r}; expected one of {sorted(_SHOW_MODES)}"
        )
    _CURRENT_SHOW_MODE = key
    return _CURRENT_SHOW_MODE


def get_show_mode() -> str:
    """Return the active ``fig.show()`` mode (``"auto"``, ``"inline"``, or ``"gpui"``)."""
    return _CURRENT_SHOW_MODE


def set_notebook_format(fmt: str) -> str:
    """Set the default inline display format for Zed REPL / Jupytext / Jupyter notebooks.

    Supported formats: ``"auto"``, ``"png"``, ``"svg"``, ``"html"``.
    """
    global _CURRENT_NOTEBOOK_FORMAT
    if not isinstance(fmt, str):
        raise TypeError(f"notebook format must be a str, got {type(fmt).__name__}")
    key = fmt.strip().lower()
    if key not in _NOTEBOOK_FORMATS:
        raise ValueError(
            f"Unknown notebook format {fmt!r}; expected one of {sorted(_NOTEBOOK_FORMATS)}"
        )
    _CURRENT_NOTEBOOK_FORMAT = key
    return _CURRENT_NOTEBOOK_FORMAT


def get_notebook_format() -> str:
    """Return the active inline display format for Zed REPL / Jupytext / Jupyter notebooks."""
    return _CURRENT_NOTEBOOK_FORMAT


def _is_interactive_terminal() -> bool:
    """Return True when running inside an interactive Python terminal / REPL."""
    return bool(getattr(sys, "ps1", None)) or bool(sys.flags.interactive)


def _is_zmq_notebook_kernel() -> bool:
    """Return True when running inside a Jupyter / Zed REPL ZMQ kernel."""
    ip = None
    ip_mod = sys.modules.get("IPython")
    if ip_mod is not None:
        try:
            get_ipython = getattr(ip_mod, "get_ipython", None)
            if callable(get_ipython):
                ip = get_ipython()
        except Exception:
            ip = None
    if ip is None:
        builtin_get_ip = (
            __builtins__.get("get_ipython")
            if isinstance(__builtins__, dict)
            else getattr(__builtins__, "get_ipython", None)
        )
        if callable(builtin_get_ip):
            try:
                ip = builtin_get_ip()
            except Exception:
                ip = None
    if ip is None:
        return False
    return "ZMQ" in type(ip).__name__


def _normalize_backend(name: str) -> str:
    if not isinstance(name, str):
        raise TypeError(f"backend name must be a str, got {type(name).__name__}")
    key = name.strip().lower()
    if key not in _BACKEND_ALIASES:
        from .rosti import rosti_error as _rosti_error

        raise ValueError(
            _rosti_error(
                "backend",
                f"Unknown backend {name!r}; expected one of {available_backends()}",
                value=name,
                candidates=available_backends(),
            )
        )
    return _BACKEND_ALIASES[key]


def set_backend(name: BackendName | str) -> str:
    """Set the global default Plotato rendering backend."""
    global _CURRENT_BACKEND
    _CURRENT_BACKEND = _normalize_backend(name)
    try:
        from . import backends as _backends_mod

        mapped = (
            "wgpu"
            if _CURRENT_BACKEND in ("auto", "wgpu-fast", "wgpu-quality")
            else _CURRENT_BACKEND
        )
        if mapped in _backends_mod._REGISTRY:
            _backends_mod._ACTIVE_BACKEND = mapped
            rc["backend"] = mapped
    except Exception:
        pass
    return _CURRENT_BACKEND


def get_backend() -> str:
    """Return the currently active global Plotato rendering backend."""
    return _CURRENT_BACKEND


def _norm_index(idx: int, length: int) -> int:
    i = int(idx)
    if i < 0:
        i += length
    if i < 0 or i >= length:
        raise IndexError(f"index {idx} out of bounds for axis with size {length}")
    return i


def _slice_indices(spec: Any, length: int) -> list[int]:
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        return [_norm_index(int(spec), length)]
    if isinstance(spec, slice):
        return list(range(*spec.indices(length)))
    if isinstance(spec, np.ndarray):
        if spec.dtype == bool:
            if spec.ndim != 1 or len(spec) != length:
                raise IndexError(f"boolean index length {len(spec)} != size {length}")
            return [i for i, flag in enumerate(spec) if bool(flag)]
        return [_norm_index(int(i), length) for i in spec.ravel()]
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        items = list(spec)
        if items and all(isinstance(x, (bool, np.bool_)) for x in items):
            if len(items) != length:
                raise IndexError(f"boolean index length {len(items)} != size {length}")
            return [i for i, flag in enumerate(items) if bool(flag)]
        return [_norm_index(int(i), length) for i in items]
    raise TypeError(f"invalid grid index type: {type(spec).__name__}")


def _parse_span_range(spec: Any, length: int) -> tuple[int, int]:
    if spec is None:
        return 0, length - 1
    if isinstance(spec, (int, np.integer)):
        idx = _norm_index(int(spec), length)
        return idx, idx
    if isinstance(spec, slice):
        idxs = list(range(*spec.indices(length)))
        if not idxs:
            raise ValueError("empty span slice")
        return idxs[0], idxs[-1]
    if isinstance(spec, Sequence) and len(spec) == 2:
        a = _norm_index(int(spec[0]), length)
        b = _norm_index(int(spec[1]), length)
        return (min(a, b), max(a, b))
    raise TypeError(f"invalid span range specification: {spec!r}")


def _norm_1based_index(idx: int, length: int) -> int:
    """Normalize an UltraPlot 1-based row/column index (`1..=length` or `-length..-1`) to 0-based."""
    i = int(idx)
    if i == 0:
        raise IndexError(
            f"1-based grid index cannot be 0 (expected 1..={length} or -{length}..-1)"
        )
    zero_based = (i - 1) if i > 0 else (length + i)
    if zero_based < 0 or zero_based >= length:
        raise IndexError(
            f"1-based grid index {idx} out of bounds for axis with size {length}"
        )
    return zero_based


def _parse_1based_span_range(spec: Any, length: int) -> tuple[int, int]:
    """Parse an UltraPlot 1-based `row=`/`rows=`/`col=`/`cols=` span into 0-based inclusive `(lo, hi)`."""
    if spec is None:
        return 0, length - 1
    if isinstance(spec, (int, np.integer)) and not isinstance(spec, bool):
        idx = _norm_1based_index(int(spec), length)
        return idx, idx
    if isinstance(spec, slice):
        start = 0 if spec.start is None else _norm_1based_index(int(spec.start), length)
        stop = (
            length - 1
            if spec.stop is None
            else _norm_1based_index(int(spec.stop), length)
        )
        return (min(start, stop), max(start, stop))
    if isinstance(spec, Sequence) and not isinstance(spec, (str, bytes)):
        if len(spec) == 1:
            idx = _norm_1based_index(int(spec[0]), length)
            return idx, idx
        if len(spec) == 2:
            a = _norm_1based_index(int(spec[0]), length)
            b = _norm_1based_index(int(spec[1]), length)
            return (min(a, b), max(a, b))
    raise TypeError(f"invalid 1-based span range specification: {spec!r}")


class _ColorbarOutlineProxy:
    """Lightweight Matplotlib-compatible colorbar outline proxy."""

    def set_linewidth(self, lw: float) -> None:
        self._linewidth = float(lw)

    def set_edgecolor(self, color: Any) -> None:
        self._edgecolor = color

    def set_visible(self, v: bool) -> None:
        self._visible = bool(v)


class _ColorbarAxesProxy:
    """Proxy for `cb.ax` routing colorbar tick/label mutations to the backing Rust colorbar."""

    def __init__(self, cb: _ColorbarProxy, host_ax: Any) -> None:
        self._cb = cb
        self._host_ax = host_ax

    def tick_params(
        self, axis: str = "both", which: str = "major", **kwargs: Any
    ) -> _ColorbarAxesProxy:
        which_norm = str(which).strip().lower()
        labelsize = kwargs.get("labelsize")
        if labelsize is not None:
            self._cb._update(tick_label_size=_coerce_fontsize_pt(labelsize))
        length = kwargs.get("length")
        if which_norm in ("minor", "both") and length is not None:
            if float(length) == 0.0:
                self._cb.minorticks_off()
            elif float(length) > 0.0:
                self._cb.minorticks_on()
        return self

    def set_yticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_xticks(
        self,
        ticks: Sequence[float],
        labels: Sequence[Any] | None = None,
        **kwargs: Any,
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticks(ticks, labels=labels, **kwargs)
        return self

    def set_yticklabels(
        self, labels: Sequence[Any], **kwargs: Any
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def set_xticklabels(
        self, labels: Sequence[Any], **kwargs: Any
    ) -> _ColorbarAxesProxy:
        self._cb.set_ticklabels(labels, **kwargs)
        return self

    def minorticks_off(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_off()
        return self

    def minorticks_on(self) -> _ColorbarAxesProxy:
        self._cb.minorticks_on()
        return self

    def set_ylabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def set_xlabel(self, label: str, **kwargs: Any) -> None:
        self._cb.set_label(label, **kwargs)

    def format(self, **kwargs: Any) -> _ColorbarAxesProxy:
        lbl = kwargs.get("label", kwargs.get("ylabel", kwargs.get("xlabel")))
        ticks = kwargs.get("ticks", kwargs.get("yticks", kwargs.get("xticks")))
        ticklabels = kwargs.get(
            "ticklabels",
            kwargs.get("yticklabels", kwargs.get("xticklabels")),
        )
        labelsize = kwargs.get("labelsize")
        ticklabelsize = kwargs.get("ticklabelsize")
        minor = kwargs.get("minorticks", kwargs.get("tickminor", kwargs.get("minor")))
        self._cb._update(
            label=str(lbl) if lbl is not None else None,
            ticks=[float(v) for v in ticks] if ticks is not None else None,
            ticklabels=[str(s) for s in ticklabels] if ticklabels is not None else None,
            label_size=_coerce_fontsize_pt(labelsize)
            if labelsize is not None
            else None,
            tick_label_size=_coerce_fontsize_pt(ticklabelsize)
            if ticklabelsize is not None
            else None,
            minor_ticks=bool(minor) if minor is not None else None,
        )
        return self

    def __getattr__(self, name: str) -> Any:
        if self._host_ax is not None:
            return getattr(self._host_ax, name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )


class _ColorbarProxy:
    """Functional Matplotlib/UltraPlot colorbar handle backed by stable Rust colorbar IDs."""

    def __init__(
        self,
        fig: Figure,
        cb_id: int | None,
        *,
        slot_ref: dict[str, Any] | None = None,
        host_ax: Any = None,
        fallback: Any = None,
    ) -> None:
        self._fig = fig
        self._cb_id: int | None = cb_id
        self._slot_ref: dict[str, Any] | None = slot_ref
        self._fallback = fallback if fallback is not None else fig
        self.ax = _ColorbarAxesProxy(self, host_ax)
        self.outline = _ColorbarOutlineProxy()

    def _bind_id(self, cb_id: int | None) -> None:
        self._cb_id = cb_id
        self._slot_ref = None

    def _update(
        self,
        *,
        label: str | None = None,
        ticks: Sequence[float] | None = None,
        ticklabels: Sequence[str] | None = None,
        label_size: float | None = None,
        tick_label_size: float | None = None,
        minor_ticks: bool | None = None,
    ) -> None:
        if self._cb_id is not None:
            self._fig._handle.update_colorbar_by_id(
                self._cb_id,
                label=label,
                ticks=list(ticks) if ticks is not None else None,
                ticklabels=list(ticklabels) if ticklabels is not None else None,
                label_size=label_size,
                tick_label_size=tick_label_size,
                minor_ticks=minor_ticks,
            )
            return
        if self._slot_ref is not None:
            kw = self._slot_ref.setdefault("kw", {})
            if label is not None:
                kw["label"] = label
            if ticks is not None:
                kw["ticks"] = list(ticks)
            if ticklabels is not None:
                kw["formatter"] = {"kind": "fixed", "labels": list(ticklabels)}
            if label_size is not None:
                kw["label_size"] = label_size
            if tick_label_size is not None:
                kw["tick_label_size"] = tick_label_size
            if minor_ticks is not None:
                kw["minor_ticks"] = minor_ticks

    def set_label(
        self,
        label: str,
        *,
        fontsize: float | str | None = None,
        size: float | str | None = None,
        **kw: Any,
    ) -> None:
        ls = (
            fontsize
            if fontsize is not None
            else (size if size is not None else kw.get("labelsize"))
        )
        ls_pt = _coerce_fontsize_pt(ls) if ls is not None else None
        self._update(label=str(label), label_size=ls_pt)

    def set_ticks(
        self,
        vals: Sequence[float],
        *,
        labels: Sequence[Any] | None = None,
        **kw: Any,
    ) -> None:
        tick_list = [float(v) for v in vals]
        str_labels = [str(s) for s in labels] if labels is not None else None
        self._update(ticks=tick_list, ticklabels=str_labels)

    def set_ticklabels(self, labels: Sequence[Any], **kw: Any) -> None:
        str_labels = [str(s) for s in labels]
        ts = kw.get("fontsize", kw.get("size"))
        ts_pt = _coerce_fontsize_pt(ts) if ts is not None else None
        self._update(ticklabels=str_labels, tick_label_size=ts_pt)

    def minorticks_off(self) -> None:
        self._update(minor_ticks=False)

    def minorticks_on(self) -> None:
        self._update(minor_ticks=True)

    def update_normal(self, m: Any) -> None:
        return None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._fallback, name)


def embed_html_runtime_js() -> str:
    """Return the shared JS runtime defining `window.__plotatoInitEmbed(embedId)`.

    Include this script once per HTML page when rendering multiple figures with
    `fig.to_embed_html(include_js=False)`.
    """
    return _rust_embed_html_runtime_js()


def embed_html_script_tag() -> str:
    """Return a `<script>...</script>` tag wrapping `embed_html_runtime_js()`."""
    return f"<script>\n{embed_html_runtime_js()}\n</script>"


class Proj:
    """Projection specification helper accepted by `subplots(proj=...)` and `fig.subplot(..., proj=...)`."""

    def __init__(self, name: str | Proj, **kwargs: Any) -> None:
        if isinstance(name, Proj):
            self.name = name.name
            merged = dict(name.kwargs)
            merged.update(kwargs)
            self.kwargs = merged
        else:
            if not isinstance(name, str):
                raise TypeError(f"Proj name must be a str, got {type(name).__name__}")
            self.name = name
            self.kwargs = dict(kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, **self.kwargs}

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Proj):
            return NotImplemented
        return self.name == other.name and self.kwargs == other.kwargs

    def __repr__(self) -> str:
        kw_str = ", ".join(f"{k}={v!r}" for k, v in self.kwargs.items())
        if kw_str:
            return f"Proj({self.name!r}, {kw_str})"
        return f"Proj({self.name!r})"


class AxesGrid:
    """1D, 2D, and mosaic indexable container of `Axes` with broadcast `.format(...)` support."""

    def __init__(
        self,
        axes: Sequence[Axes],
        nrows: int,
        ncols: int,
        cells: Sequence[tuple[int, int, int, int]] | None = None,
        figure: Figure | None = None,
    ) -> None:
        self._axes = list(axes)
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._cells = [tuple(c) for c in cells] if cells is not None else None
        self._figure = (
            figure
            if figure is not None
            else (getattr(self._axes[0], "_figure", None) if self._axes else None)
        )
        self._is_mosaic = self._cells is not None
        if self._cells is not None:
            if len(self._axes) != len(self._cells):
                raise ValueError(
                    f"expected {len(self._cells)} mosaic axes, got {len(self._axes)}"
                )
            cell_map: list[list[Axes | None]] = [
                [None for _ in range(self._ncols)] for _ in range(self._nrows)
            ]
            for ax, (r, c, rs, cs) in zip(self._axes, self._cells):
                for rr in range(r, r + rs):
                    for cc in range(c, c + cs):
                        cell_map[rr][cc] = ax
            self._cell_map: list[list[Axes | None]] = cell_map
            self._grid: list[list[Axes]] = []
        else:
            if len(self._axes) != self._nrows * self._ncols:
                raise ValueError(
                    f"expected {self._nrows * self._ncols} axes, got {len(self._axes)}"
                )
            self._cell_map = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
            self._grid = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]

    @property
    def shape(self) -> tuple[int, int]:
        return (self._nrows, self._ncols)

    @property
    def flat(self) -> list[Axes]:
        return list(self._axes)

    @property
    def figure(self) -> Figure | None:
        return self._figure

    @property
    def gridspec(self) -> Any:
        if self._figure is not None:
            return self._figure.gridspec
        from .gridspec import GridSpec

        return GridSpec(self._nrows, self._ncols)

    def insert(self, idx: int, ax: Axes) -> None:
        """Insert an `Axes` into this grid at `idx`."""
        self._axes.insert(int(idx), ax)
        if self._figure is None and getattr(ax, "_figure", None) is not None:
            self._figure = ax._figure
        if self._is_mosaic:
            return
        if len(self._axes) == self._nrows * self._ncols:
            self._cell_map = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
            self._grid = [
                self._axes[r * self._ncols : (r + 1) * self._ncols]
                for r in range(self._nrows)
            ]
        elif self._nrows == 1:
            self._ncols = len(self._axes)
            self._cell_map = [list(self._axes)]
            self._grid = [list(self._axes)]
        elif self._ncols == 1:
            self._nrows = len(self._axes)
            self._cell_map = [[a] for a in self._axes]
            self._grid = [[a] for a in self._axes]
        else:
            self._grid = []
            self._is_mosaic = True

    def __len__(self) -> int:
        return len(self._axes)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, AxesGrid):
            return self._axes == other._axes
        if isinstance(other, list):
            return self._axes == other
        return NotImplemented

    def __iter__(self) -> Iterator[Axes]:
        return iter(self._axes)

    def __repr__(self) -> str:
        if self._is_mosaic:
            return f"AxesGrid(mosaic=({self._nrows}, {self._ncols}), axes={len(self._axes)})"
        return f"AxesGrid(shape=({self._nrows}, {self._ncols}))"

    @overload
    def __getitem__(
        self,
        key: int
        | np.integer[Any]
        | tuple[int | np.integer[Any], int | np.integer[Any]],
    ) -> Axes: ...

    @overload
    def __getitem__(
        self,
        key: slice
        | Sequence[int | np.integer[Any]]
        | np.ndarray[Any, Any]
        | tuple[
            int
            | np.integer[Any]
            | slice
            | Sequence[int | np.integer[Any]]
            | np.ndarray[Any, Any],
            slice | Sequence[int | np.integer[Any]] | np.ndarray[Any, Any],
        ]
        | tuple[
            slice | Sequence[int | np.integer[Any]] | np.ndarray[Any, Any],
            int
            | np.integer[Any]
            | slice
            | Sequence[int | np.integer[Any]]
            | np.ndarray[Any, Any],
        ],
    ) -> AxesGrid: ...

    def __getitem__(self, key: Any) -> Axes | AxesGrid:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError("AxesGrid expects at most 2 indices (row, col)")
            r_key, c_key = key
            if isinstance(r_key, (int, np.integer)) and isinstance(
                c_key, (int, np.integer)
            ):
                r = _norm_index(int(r_key), self._nrows)
                c = _norm_index(int(c_key), self._ncols)
                ax = self._cell_map[r][c]
                if ax is None:
                    raise IndexError(f"mosaic cell ({r}, {c}) is empty")
                return ax
            if self._is_mosaic:
                rows = _slice_indices(r_key, self._nrows)
                cols = _slice_indices(c_key, self._ncols)
                seen: set[int] = set()
                sub: list[Axes] = []
                for r in rows:
                    for c in cols:
                        ax = self._cell_map[r][c]
                        if ax is not None and ax._id not in seen:
                            seen.add(ax._id)
                            sub.append(ax)
                return AxesGrid(sub, 1, len(sub), figure=self._figure)
            rows = _slice_indices(r_key, self._nrows)
            cols = _slice_indices(c_key, self._ncols)
            sub = [self._grid[r][c] for r in rows for c in cols]
            return AxesGrid(sub, len(rows), len(cols), figure=self._figure)

        if isinstance(key, (int, np.integer)) and not isinstance(key, bool):
            idx = _norm_index(int(key), len(self._axes))
            return self._axes[idx]

        if isinstance(key, slice):
            sub = self._axes[key]
            if not self._is_mosaic and self._ncols == 1 and self._nrows > 1:
                return AxesGrid(sub, len(sub), 1, figure=self._figure)
            return AxesGrid(sub, 1, len(sub), figure=self._figure)

        if isinstance(key, (Sequence, np.ndarray)) and not isinstance(
            key, (str, bytes, tuple)
        ):
            idxs = _slice_indices(key, len(self._axes))
            sub = [self._axes[i] for i in idxs]
            if not self._is_mosaic and self._ncols == 1 and self._nrows > 1:
                return AxesGrid(sub, len(sub), 1, figure=self._figure)
            return AxesGrid(sub, 1, len(sub), figure=self._figure)

        raise TypeError(
            f"AxesGrid indices must be integers, slices, sequences, or 2-tuples, not {type(key).__name__}"
        )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(
                f"{type(self).__name__!r} object has no attribute {name!r}"
            )
        if not self._axes:
            raise AttributeError(
                f"{type(self).__name__!r} has no axes for attribute {name!r}"
            )
        sample = getattr(self._axes[0], name)
        if not callable(sample):
            return [getattr(ax, name) for ax in self._axes]

        def _broadcast(*args: Any, **kwargs: Any) -> Any:
            results = [getattr(ax, name)(*args, **kwargs) for ax in self._axes]
            if all(r is ax for r, ax in zip(results, self._axes)):
                return self
            if all(isinstance(r, Axes) for r in results):
                return AxesGrid(
                    results,
                    self._nrows,
                    self._ncols,
                    cells=self._cells,
                    figure=self._figure,
                )
            return results

        _broadcast.__name__ = name
        _broadcast.__qualname__ = f"{type(self).__name__}.{name}"
        return _broadcast

    def format(self, **kwargs: Unpack[FigureFormatKwargs]) -> AxesGrid:
        """Broadcast ``ax.format(**kwargs)`` across every axes in this grid.

        Parameters
        ----------
        **kwargs : FigureFormatKwargs
            Any ``Axes.format`` option (``title``, ``xlabel``, ``xlim``, ``grid``, ``coast``, …)
            or figure-level option (``suptitle``, ``abc``, ``abcloc``, ``leftlabels``,
            ``toplabels``, ``wspace``, ``hspace``, ``theme``). Dict values apply per-axes
            overrides by 1-based subplot index (or 0-based when ``0`` is present).

        Returns
        -------
        AxesGrid
            This grid for method chaining.

        Example
        -------
        >>> fig, axs = plt.subplots(1, 2)
        >>> axs.format(xlabel="x", ylim=(0, 1), abc="a.")
        """
        kw = dict(kwargs)
        fig_keys = (
            "suptitle",
            "figtitle",
            "suptitlesize",
            "suptitleweight",
            "suptitlepad",
            "suptitlecolor",
            "abc",
            "abcloc",
            "abc_loc",
            "abcborder",
            "abcbbox",
            "abcsize",
            "abcweight",
            "abccolor",
            "abcpad",
            "leftlabels",
            "rightlabels",
            "toplabels",
            "bottomlabels",
            "collabels",
            "rowlabels",
            "toplabelweight",
            "leftlabelweight",
            "rightlabelweight",
            "bottomlabelweight",
            "toplabelsize",
            "leftlabelsize",
            "rightlabelsize",
            "bottomlabelsize",
            "wspace",
            "hspace",
            "space",
            "left",
            "right",
            "top",
            "bottom",
            "outerpad",
            "innerpad",
            "panelpad",
            "includepanels",
            "align_row_titles",
            "theme",
            "dpi",
            "size_in",
            "figsize",
            "text_mode",
            "typst_preamble",
        )
        fig_kw: dict[str, Any] = {}
        for fk in fig_keys:
            if fk in kw:
                fig_kw[fk] = kw.pop(fk)

        if fig_kw:
            if self._figure is not None:
                self._figure.format(**fig_kw)
            elif self._axes:
                handle = self._axes[0]._handle
                if fig_kw.get("suptitle") is not None:
                    handle.set_suptitle(str(fig_kw["suptitle"]))
                if fig_kw.get("text_mode") is not None:
                    handle.set_text_mode(str(fig_kw["text_mode"]))
                if fig_kw.get("typst_preamble") is not None:
                    handle.set_typst_preamble(str(fig_kw["typst_preamble"]))
                abc = fig_kw.get("abc")
                abcloc = fig_kw.get("abcloc", fig_kw.get("abc_loc"))
                if abc is not None:
                    loc = str(abcloc) if abcloc is not None else str(rc["abcloc"])
                    if abc is False:
                        handle.set_abc(None, loc)
                    elif abc is True:
                        handle.set_abc("a", loc)
                    else:
                        handle.set_abc(str(abc), loc)
                if any(
                    fig_kw.get(k) is not None
                    for k in ("leftlabels", "rightlabels", "toplabels", "bottomlabels")
                ):
                    handle.set_grid_super_labels(
                        left=_coerce_label_list(fig_kw.get("leftlabels")),
                        right=_coerce_label_list(fig_kw.get("rightlabels")),
                        top=_coerce_label_list(fig_kw.get("toplabels")),
                        bottom=_coerce_label_list(fig_kw.get("bottomlabels")),
                    )

        if kw:
            _format_axes_list(self._axes, kw)
        return self

    def twinx(self) -> AxesGrid:
        """Broadcast `ax.twinx()` across all axes in this grid."""
        return AxesGrid(
            [ax.twinx() for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def twiny(self) -> AxesGrid:
        """Broadcast `ax.twiny()` across all axes in this grid."""
        return AxesGrid(
            [ax.twiny() for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    alty = twinx
    altx = twiny

    def dualx(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast `ax.dualx(...)` across all axes in this grid."""
        return AxesGrid(
            [ax.dualx(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def dualy(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast `ax.dualy(...)` across all axes in this grid."""
        return AxesGrid(
            [ax.dualy(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    def panel(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast `ax.panel(...)` across all axes in this grid."""
        return AxesGrid(
            [ax.panel(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    panel_axes = panel

    def inset(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Broadcast `ax.inset(...)` across all axes in this grid."""
        return AxesGrid(
            [ax.inset(*args, **kwargs) for ax in self._axes],
            self._nrows,
            self._ncols,
            cells=self._cells,
            figure=self._figure,
        )

    inset_axes = inset

    def share_labels(self, *args: Any, axis: str = "both", **kwargs: Any) -> AxesGrid:
        """No-op compatibility helper (Plotato's layout engine shares labels automatically)."""
        if str(axis).strip().lower() not in ("x", "y", "both"):
            raise ValueError(f"axis must be 'x', 'y', or 'both', got {axis!r}")
        return self


SubplotGrid = AxesGrid


class _FigureRenderer:
    """Lightweight renderer proxy for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure


_LIVE_MUTATING_PREFIXES: tuple[str, ...] = (
    "add_",
    "set_",
    "format_",
    "configure_",
    "clear_",
    "remove_",
    "update_",
    "create_",
    "apply_",
    "register_",
    "inherit_",
)


class _LiveSyncHandle:
    """Zero-overhead transparent proxy over `FigureHandle` active only while a live window is open."""

    __slots__ = ("_raw", "_fig_ref")

    def __init__(self, raw_handle: FigureHandle, figure: Figure) -> None:
        if isinstance(raw_handle, _LiveSyncHandle):
            raw_handle = raw_handle._raw
        self._raw: FigureHandle = raw_handle
        self._fig_ref = weakref.ref(figure)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._raw, name)
        if not name.startswith(_LIVE_MUTATING_PREFIXES) or not callable(attr):
            return attr
        fig_ref = self._fig_ref

        def _sync_call(*args: Any, **kwargs: Any) -> Any:
            result = attr(*args, **kwargs)
            fig = fig_ref()
            if fig is not None:
                fig._notify_live_viewer()
            return result

        return _sync_call


class _FigureCanvas:
    """Lightweight canvas proxy (`fig.canvas`) for Matplotlib/UltraPlot compatibility."""

    def __init__(self, figure: Figure) -> None:
        self.figure = figure
        self._renderer = _FigureRenderer(figure)

    def draw(self) -> None:
        self.figure._flush_guide_queue()
        self.figure._handle.layout_json()
        self.figure._notify_live_viewer()

    def draw_idle(self) -> None:
        self.draw()

    def get_renderer(self) -> _FigureRenderer:
        return self._renderer


class Figure:
    """High-level Plotato figure wrapping `FigureHandle`."""

    def __init__(
        self,
        handle: FigureHandle,
        nrows: int = 1,
        ncols: int = 1,
        axes_list: list[Axes] | None = None,
        backend: str | None = None,
        cells: Sequence[tuple[int, int, int, int]] | None = None,
        text_mode: str | None = None,
        typst_preamble: str | None = None,
    ) -> None:
        global _CURRENT_FIGURE
        self._handle = handle
        self._nrows = int(nrows)
        self._ncols = int(ncols)
        self._backend: str | None = (
            _normalize_backend(backend) if backend is not None else None
        )
        self._text_mode_explicit: bool = False
        self._typst_preamble_explicit: bool = False
        self._figure_defaults: dict[str, Any] = {}
        if text_mode is not None:
            self.set_text_mode(text_mode)
        if typst_preamble is not None:
            self.set_typst_preamble(typst_preamble)
        if axes_list is not None:
            self._axes = list(axes_list)
        else:
            self._axes = [Axes(self, handle, ax_id) for ax_id in handle.axes_ids()]
        if cells is not None:
            self._grid = AxesGrid(
                self._axes, self._nrows, self._ncols, cells=cells, figure=self
            )
        elif len(self._axes) == self._nrows * self._ncols:
            self._grid = AxesGrid(self._axes, self._nrows, self._ncols, figure=self)
        else:
            self._grid = None
        self._external_slots: dict[int, Any] = {}
        self._datashade_axes: dict[int, Any] = {}
        self._live_axes_wrappers: weakref.WeakSet[Any] = weakref.WeakSet(self._axes)
        self._guide_queue: dict[tuple[str, tuple[Any, ...], str], dict[str, Any]] = {}
        self._pending_1d_colorbars: dict[
            tuple[tuple[Any, ...], str], dict[str, Any]
        ] = {}
        self._layout_options: dict[str, Any] = {}
        self._is_fresh_figure: bool = False
        self._refnum: int = 1
        self._refwidth_target: float | None = None
        self._refheight_target: float | None = None
        self._refaspect_target: float = 1.0
        self._refaspect_explicit: bool = False
        self._dpi: float = float(rc["dpi"])
        self.stale: bool = False
        self._last_legend_entries: list[dict[str, Any]] | None = None
        self._live_viewer: LiveViewerSession | None = None
        self._syncing_live_viewer: bool = False
        self._canvas = _FigureCanvas(self)
        _CURRENT_FIGURE = self

    @property
    def dpi(self) -> float:
        """Figure resolution in dots per inch (Matplotlib compatibility)."""
        return float(self._dpi)

    @dpi.setter
    def dpi(self, value: float) -> None:
        self._dpi = float(value)
        self._handle.set_dpi(self._dpi)

    @property
    def text_mode(self) -> str:
        """Active text interpretation mode (``"mathtext"``, ``"typst"``, or ``"plain"``)."""
        return str(self._handle.get_text_mode())

    @text_mode.setter
    def text_mode(self, mode: str) -> None:
        self.set_text_mode(mode)

    def set_text_mode(self, mode: str) -> Figure:
        """Set text interpretation mode (``"mathtext"``, ``"typst"``, or ``"plain"``)."""
        if not isinstance(mode, str):
            raise ValueError(
                f"Invalid text_mode {mode!r}; expected 'mathtext', 'typst', or 'plain'"
            )
        self._handle.set_text_mode(mode)
        self._text_mode_explicit = True
        self._figure_defaults["text_mode"] = self._handle.get_text_mode()
        return self

    @property
    def typst_preamble(self) -> str | None:
        """Optional Typst preamble emitted after ``#set page(...)`` and ``#set text(...)``."""
        return self._handle.get_typst_preamble()

    @typst_preamble.setter
    def typst_preamble(self, preamble: str | None) -> None:
        self.set_typst_preamble(preamble)

    def set_typst_preamble(self, preamble: str | None) -> Figure:
        """Set or clear the Typst preamble injected into Typst exports."""
        if preamble is not None and not isinstance(preamble, str):
            raise ValueError(
                f"Invalid typst_preamble {preamble!r}; expected str or None"
            )
        self._handle.set_typst_preamble(preamble)
        self._typst_preamble_explicit = True
        cur_pre = self._handle.get_typst_preamble()
        if cur_pre is None:
            self._figure_defaults.pop("typst_preamble", None)
        else:
            self._figure_defaults["typst_preamble"] = cur_pre
        return self

    @property
    def dpi_scale_trans(self) -> _Affine2D:
        """Inches-to-pixels scale transform for Matplotlib/Seaborn compatibility."""
        return _Affine2D().scale(float(self._dpi))

    def __repr__(self) -> str:
        return f"Figure(grid=({self._nrows}, {self._ncols}), axes={len(self._axes)})"

    def __or__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", self, other)
        return NotImplemented

    def __ror__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("h", other, self)
        return NotImplemented

    def __truediv__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", self, other)
        return NotImplemented

    def __rtruediv__(self, other: Any) -> Figure:
        from .compose import ComposeGroup, Spacer, _compose_pair

        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_pair("v", other, self)
        return NotImplemented

    @property
    def axes(self) -> list[Axes]:
        return list(self._axes)

    @property
    def subplotgrid(self) -> AxesGrid:
        """Return the figure's `AxesGrid` (`SubplotGrid`)."""
        if self._grid is not None:
            return self._grid
        return AxesGrid(self._axes, 1, len(self._axes), figure=self)

    @property
    def canvas(self) -> _FigureCanvas:
        """Return the lightweight canvas proxy for Matplotlib/UltraPlot compatibility."""
        return self._canvas

    def auto_layout(self) -> Figure:
        """Flush queued guides and solve figure layout, preserving explicit `refwidth` and `refaspect`."""
        self._flush_guide_queue()
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
            ref_id = self._axes[self._refnum - 1]._id
            target_w = float(self._refwidth_target)
            target_h = (
                float(self._refheight_target)
                if self._refheight_target is not None and self._refheight_target > 0.0
                else (target_w / max(float(self._refaspect_target), 1e-6))
            )

            def _measure() -> tuple[float, float, float, float] | None:
                layout = json.loads(self._handle.layout_json())
                fw = float(layout.get("figure_width_pt", 0.0)) / 72.0
                fh = float(layout.get("figure_height_pt", 0.0)) / 72.0
                for ax_item in layout.get("axes", ()):
                    if ax_item.get("axes_id") == ref_id:
                        pb = ax_item.get("plot_box")
                        if isinstance(pb, dict) and fw > 0.0 and fh > 0.0:
                            return (
                                fw,
                                fh,
                                float(pb.get("width", 0.0)) / 72.0,
                                float(pb.get("height", 0.0)) / 72.0,
                            )
                return None

            m0 = _measure()
            if m0 is not None:
                fw0, fh0, rw0, rh0 = m0
                need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
                need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
                if need_w or need_h:
                    # Independently solve figure width (for refwidth) and figure height
                    # (for refheight = refwidth / refaspect) so attached panels never
                    # squash rows vertically when adjusting width.
                    fw1 = max(0.5, fw0 * (target_w / rw0)) if need_w else fw0
                    fh1 = max(0.5, fh0 * (target_h / rh0)) if need_h else fh0
                    self._handle.set_size_in(fw1, fh1)
                    prev_fw, prev_fh, prev_rw, prev_rh = fw0, fh0, rw0, rh0
                    for _ in range(12):
                        m1 = _measure()
                        if m1 is None:
                            break
                        cur_fw, cur_fh, rw1, rh1 = m1
                        w_ok = abs(target_w - rw1) <= 1e-4 * target_w
                        h_ok = abs(target_h - rh1) <= 1e-4 * target_h
                        if w_ok and h_ok:
                            break
                        if w_ok:
                            next_fw = cur_fw
                        else:
                            dw = rw1 - prev_rw
                            if abs(dw) > 1e-7 and abs(cur_fw - prev_fw) > 1e-7:
                                next_fw = cur_fw + (target_w - rw1) * (
                                    (cur_fw - prev_fw) / dw
                                )
                            else:
                                next_fw = cur_fw + (target_w - rw1)
                        if h_ok:
                            next_fh = cur_fh
                        else:
                            dh = rh1 - prev_rh
                            if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                                next_fh = cur_fh + (target_h - rh1) * (
                                    (cur_fh - prev_fh) / dh
                                )
                            else:
                                next_fh = cur_fh + (target_h - rh1)
                        next_fw = max(0.5, min(200.0, next_fw))
                        next_fh = max(0.5, min(200.0, next_fh))
                        prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
                        self._handle.set_size_in(next_fw, next_fh)
        self._handle.layout_json()
        return self

    def subplots_adjust(self, *args: Any, **kwargs: Any) -> Figure:
        """No-op compatibility method (Plotato's layout solver handles spacing automatically)."""
        return self

    @property
    def handle(self) -> FigureHandle:
        if isinstance(self._handle, _LiveSyncHandle):
            return self._handle._raw
        return self._handle

    @property
    def gridspec(self) -> Any:
        """Return a `GridSpec` representing this figure's grid geometry and spacing."""
        from .gridspec import GridSpec

        grid = json.loads(self._handle.to_json()).get("grid", {})
        wr = grid.get("width_ratios")
        hr = grid.get("height_ratios")
        w_ratios = wr if isinstance(wr, list) and len(wr) == self._ncols else None
        h_ratios = hr if isinstance(hr, list) and len(hr) == self._nrows else None
        return GridSpec(
            self._nrows,
            self._ncols,
            width_ratios=w_ratios,
            height_ratios=h_ratios,
            wspace=f"{grid['wspace_pt']}pt"
            if grid.get("wspace_pt") is not None
            else None,
            hspace=f"{grid['hspace_pt']}pt"
            if grid.get("hspace_pt") is not None
            else None,
            left=f"{grid['left_pad_pt']}pt"
            if grid.get("left_pad_pt") is not None
            else None,
            right=f"{grid['right_pad_pt']}pt"
            if grid.get("right_pad_pt") is not None
            else None,
            top=f"{grid['top_pad_pt']}pt"
            if grid.get("top_pad_pt") is not None
            else None,
            bottom=f"{grid['bottom_pad_pt']}pt"
            if grid.get("bottom_pad_pt") is not None
            else None,
        )

    def get_axis_sharing(self) -> tuple[int, int]:
        """Return `(sharex, sharey)` sharing levels (0..4)."""
        grid = json.loads(self._handle.to_json()).get("grid", {})
        mode_map = {"None": 0, "Auto": 3, "All": 3, "Row": 3, "Col": 3}
        sx_lvl = grid.get("share_x_level")
        sy_lvl = grid.get("share_y_level")
        sx = (
            int(sx_lvl)
            if sx_lvl is not None
            else mode_map.get(str(grid.get("share_x", "Auto")), 3)
        )
        sy = (
            int(sy_lvl)
            if sy_lvl is not None
            else mode_map.get(str(grid.get("share_y", "Auto")), 3)
        )
        return (sx, sy)

    def set_axis_sharing(
        self,
        level: bool | int | str,
        which: str = "both",
    ) -> Figure:
        """Set axis sharing level (`0..4`, `bool`, or str) for `'both'`, `'x'`, or `'y'`."""
        w = str(which).strip().lower()
        if w not in ("both", "x", "y"):
            raise ValueError(f"which must be 'both', 'x', or 'y', got {which!r}")
        mode, lvl = _parse_share_arg(level)
        if lvl is None:
            lvl = 3
        self._handle.set_share_levels(
            lvl if w in ("both", "x") else None,
            lvl if w in ("both", "y") else None,
        )
        if mode is not None and str(mode).lower() in (
            "none",
            "auto",
            "all",
            "row",
            "col",
        ):
            self._handle.set_share_modes(
                share_x=str(mode).lower() if w in ("both", "x") else None,
                share_y=str(mode).lower() if w in ("both", "y") else None,
            )
        return self

    def _bind_handle_all_axes(self, target_handle: Any) -> None:
        self._handle = target_handle
        seen: set[int] = set()

        def _rebind_ax(ax_obj: Any) -> None:
            if ax_obj is None or id(ax_obj) in seen:
                return
            seen.add(id(ax_obj))
            if hasattr(ax_obj, "_handle"):
                ax_obj._handle = target_handle
            pdict = getattr(ax_obj, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        _rebind_ax(pax)
            insets = getattr(ax_obj, "_insets", None)
            if isinstance(insets, list):
                for iax in insets:
                    _rebind_ax(iax)

        for a in self._axes:
            _rebind_ax(a)
        if self._grid is not None:
            for a in self._grid._axes:
                _rebind_ax(a)

    def _rebind_handle(self, new_handle: FigureHandle) -> None:
        if hasattr(self._handle, "next_colorbar_id") and hasattr(
            new_handle, "set_next_colorbar_id"
        ):
            try:
                new_handle.set_next_colorbar_id(int(self._handle.next_colorbar_id()))
            except Exception:
                pass
        target: Any = new_handle
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(new_handle, _LiveSyncHandle)
        ):
            target = _LiveSyncHandle(new_handle, self)
        self._bind_handle_all_axes(target)

    def _attach_live_sync(self) -> None:
        """Wrap the underlying `FigureHandle` with `_LiveSyncHandle` across this figure and all axes."""
        raw = self._handle
        proxy: Any = (
            raw if isinstance(raw, _LiveSyncHandle) else _LiveSyncHandle(raw, self)
        )
        self._bind_handle_all_axes(proxy)

    def _detach_live_sync(self) -> None:
        """Unwrap `_LiveSyncHandle` back to the raw `FigureHandle` once the live viewer closes."""
        self._live_viewer = None
        if isinstance(self._handle, _LiveSyncHandle):
            self._bind_handle_all_axes(self._handle._raw)

    def _serialize_live_spec(self) -> str:
        self._flush_guide_queue()
        spec_json = self._handle.to_json()
        if self._external_slots:
            from .external import inject_external_overlays_into_json

            spec_json = inject_external_overlays_into_json(
                spec_json, self._external_slots
            )
        return spec_json

    def _notify_live_viewer(self) -> None:
        """Push the current figure spec to the open live viewer window (no-op if none)."""
        if self._syncing_live_viewer:
            return
        viewer = self._live_viewer
        if viewer is None:
            return
        if not viewer.is_alive():
            self._detach_live_sync()
            return
        self._syncing_live_viewer = True
        try:
            spec_json = self._serialize_live_spec()
            if not viewer.update(spec_json):
                self._detach_live_sync()
        finally:
            self._syncing_live_viewer = False

    def refresh(self) -> Figure:
        """Explicitly push the latest figure specification to an open live viewer window.

        Returns
        -------
        Figure
            This figure for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> fig.show(block=False)
        >>> ax.plot([0, 1], [0, 1])
        >>> fig.refresh()
        """
        self._notify_live_viewer()
        return self

    def close(self) -> None:
        """Close any open live viewer window associated with this figure and release it."""
        global _CURRENT_FIGURE
        viewer = self._live_viewer
        self._detach_live_sync()
        if viewer is not None:
            viewer.close()
        if _CURRENT_FIGURE is self:
            _CURRENT_FIGURE = None

    def _axes_id_exists(self, aid: int) -> bool:
        try:
            self._handle.inset_descendant_ids(aid)
            return True
        except ValueError:
            return False

    def delaxes(self, ax: Axes) -> None:
        """Remove `ax` cleanly from the figure, its grid, and the underlying Rust `FigureSpec`."""
        if isinstance(ax, Axes) and getattr(ax, "_figure", None) is not self:
            raise ValueError(
                "Cannot remove an Axes that does not belong to this Figure"
            )
        ax_id = ax._id if isinstance(ax, Axes) else int(ax)
        self._axes = [a for a in self._axes if a._id != ax_id]
        self._handle.remove_axes(ax_id)

        candidate_ids: set[int] = {ax_id}
        candidate_ids.update(self._datashade_axes.keys())
        candidate_ids.update(self._external_slots.keys())
        for _, tkey, _ in self._guide_queue:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))
        for tkey, _ in self._pending_1d_colorbars:
            if tkey[0] == "axes":
                candidate_ids.add(int(tkey[1]))

        visited_axes: list[Axes] = []
        seen_objs: set[int] = set()
        walk_stack: list[Axes] = list(self._axes)
        walk_stack.extend(self._datashade_axes.values())
        walk_stack.extend(self._live_axes_wrappers)
        if isinstance(ax, Axes):
            walk_stack.append(ax)
        while walk_stack:
            cur = walk_stack.pop()
            if id(cur) in seen_objs:
                continue
            seen_objs.add(id(cur))
            visited_axes.append(cur)
            candidate_ids.add(cur._id)
            walk_stack.extend(getattr(cur, "_insets", ()))
            walk_stack.extend(ins for ins, _ in getattr(cur, "_data_insets", ()))
            for plist in getattr(cur, "_panel_dict", {}).values():
                walk_stack.extend(plist)

        deleted_ids = {
            aid
            for aid in candidate_ids
            if aid == ax_id or not self._axes_id_exists(aid)
        }
        for cur in visited_axes:
            if cur._id in deleted_ids:
                self._live_axes_wrappers.discard(cur)
                cur._datashade_layers.clear()
                cur._insets.clear()
                cur._data_insets.clear()
                for plist in cur._panel_dict.values():
                    plist.clear()
            else:
                if cur._insets:
                    cur._insets = [
                        ins for ins in cur._insets if ins._id not in deleted_ids
                    ]
                if cur._data_insets:
                    cur._data_insets = [
                        (ins, box)
                        for ins, box in cur._data_insets
                        if ins._id not in deleted_ids
                    ]
                for side_k, plist in cur._panel_dict.items():
                    if plist:
                        cur._panel_dict[side_k] = [
                            p for p in plist if p._id not in deleted_ids
                        ]
        for ds_aid in deleted_ids:
            sub_ds_ax = self._datashade_axes.pop(ds_aid, None)
            if sub_ds_ax is not None and hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
            self._external_slots.pop(ds_aid, None)

        for qkey in list(self._guide_queue.keys()):
            _, tkey, _ = qkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._guide_queue.pop(qkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)
        for pkey in list(self._pending_1d_colorbars.keys()):
            tkey, _ = pkey
            if tkey[0] == "axes" and tkey[1] in deleted_ids:
                slot = self._pending_1d_colorbars.pop(pkey, None)
                if slot is not None:
                    for p in slot.get("proxies", ()):
                        p._bind_id(None)

        self._handle.prune_datashade_colormaps(
            keep_colormaps=self._collect_live_datashade_colormaps()
        )

        if self._grid is not None:
            old_axes = self._grid._axes
            keep_mask = [a._id != ax_id for a in old_axes]
            self._grid._axes = [a for a, keep in zip(old_axes, keep_mask) if keep]
            if self._grid._cells is not None and len(self._grid._cells) == len(
                old_axes
            ):
                self._grid._cells = [
                    c for c, keep in zip(self._grid._cells, keep_mask) if keep
                ]
            if not self._grid._axes:
                self._grid = None
            else:
                for r in range(len(self._grid._cell_map)):
                    for c in range(len(self._grid._cell_map[r])):
                        cell_ax = self._grid._cell_map[r][c]
                        if cell_ax is not None and cell_ax._id == ax_id:
                            self._grid._cell_map[r][c] = None
                if len(self._grid._axes) != self._grid._nrows * self._grid._ncols:
                    self._grid._grid = []
                    self._grid._is_mosaic = True

    def subplot(self, *args: Any, **kwargs: Any) -> Axes:
        """Retrieve or create a 1-based subplot `Axes` (`fig.subplot(1)` / `fig.subplot(2, proj=...)`)."""
        if not args and "index" in kwargs:
            args = (kwargs.pop("index"),)
        elif not args:
            args = (1,)
        return self.add_subplot(*args, **kwargs)

    def subplots(self, *args: Any, **kwargs: Any) -> AxesGrid:
        """Return `self.subplotgrid` if already populated with no grid args, or create subplots on this figure."""
        has_grid_args = bool(args) or any(
            k in kwargs
            for k in (
                "nrows",
                "ncols",
                "mosaic",
                "array",
                "wratios",
                "hratios",
                "width_ratios",
                "height_ratios",
                "proj",
                "projection",
            )
        )
        if not has_grid_args and self._axes:
            self._is_fresh_figure = False
            if kwargs:
                self.format(**kwargs)
            return self.subplotgrid

        sp_kw: dict[str, Any] = dict(self._figure_defaults)
        sp_kw.update(kwargs)
        spec_doc = json.loads(self._handle.to_json())
        if "dpi" not in sp_kw and "dpi" in spec_doc:
            sp_kw["dpi"] = spec_doc["dpi"]
        if "backend" not in sp_kw and self._backend is not None:
            sp_kw["backend"] = self._backend
        if (
            "size_in" not in sp_kw
            and "figsize" not in sp_kw
            and "figwidth" not in sp_kw
            and "figheight" not in sp_kw
            and "refwidth" not in sp_kw
            and "refheight" not in sp_kw
            and "axwidth" not in sp_kw
            and "axheight" not in sp_kw
            and "journal" not in sp_kw
            and spec_doc.get("size_in")
        ):
            sp_kw["size_in"] = tuple(spec_doc["size_in"])
        if (
            "suptitle" not in sp_kw
            and "figtitle" not in sp_kw
            and spec_doc.get("suptitle")
        ):
            sp_kw["suptitle"] = spec_doc["suptitle"]
        if "text_mode" not in kwargs:
            if self._text_mode_explicit:
                sp_kw["text_mode"] = self._handle.get_text_mode()
            else:
                sp_kw.pop("text_mode", None)
        clear_preamble_after = False
        if "typst_preamble" not in kwargs:
            if self._typst_preamble_explicit:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre is None:
                    sp_kw.pop("typst_preamble", None)
                    clear_preamble_after = True
                else:
                    sp_kw["typst_preamble"] = cur_pre
            else:
                cur_pre = self._handle.get_typst_preamble()
                if cur_pre:
                    sp_kw["typst_preamble"] = cur_pre
                else:
                    sp_kw.pop("typst_preamble", None)

        new_fig, _ = subplots(*args, **sp_kw)
        if clear_preamble_after:
            new_fig.set_typst_preamble(None)
        # Clear any live arrow tracking belonging to the old replaced grid so stale
        # records can never overwrite series/patches on the replacement axes.
        for old_a in getattr(self, "_axes", ()) or ():
            if hasattr(old_a, "_fancy_arrows"):
                old_a._fancy_arrows.clear()
            if hasattr(old_a, "_custom_arrows"):
                old_a._custom_arrows.clear()
        for old_a in getattr(self, "_fancy_arrow_axes", None) or ():
            if hasattr(old_a, "_fancy_arrows"):
                old_a._fancy_arrows.clear()
        self._fancy_arrow_axes = []
        for old_a in getattr(self, "_custom_arrow_axes", None) or ():
            if hasattr(old_a, "_custom_arrows"):
                old_a._custom_arrows.clear()
        self._custom_arrow_axes = []
        if hasattr(self, "_custom_arrow_axes"):
            self._custom_arrow_axes = []
        self._handle = new_fig._handle
        self._nrows = new_fig._nrows
        self._ncols = new_fig._ncols
        self._axes = new_fig._axes
        self._grid = new_fig._grid
        self._text_mode_explicit = new_fig._text_mode_explicit
        self._typst_preamble_explicit = new_fig._typst_preamble_explicit
        self._layout_options = dict(new_fig._layout_options)
        self._refnum = new_fig._refnum
        self._refwidth_target = new_fig._refwidth_target
        self._refheight_target = new_fig._refheight_target
        self._refaspect_target = new_fig._refaspect_target
        self._refaspect_explicit = new_fig._refaspect_explicit
        self._is_fresh_figure = False
        self._guide_queue.clear()
        self._pending_1d_colorbars.clear()
        for sub_ds_ax in self._datashade_axes.values():
            if hasattr(sub_ds_ax, "_datashade_layers"):
                sub_ds_ax._datashade_layers.clear()
        self._datashade_axes.clear()
        self._live_axes_wrappers = weakref.WeakSet(self._axes)
        for a in self._axes:
            a._figure = self
        if self._grid is not None:
            self._grid._figure = self
        if self._live_viewer is not None and self._live_viewer.is_alive():
            self._attach_live_sync()
            self._notify_live_viewer()

        return self.subplotgrid

    add_subplots = subplots

    def show(
        self,
        title: str | None = None,
        window: bool | None = None,
        block: bool | None = None,
    ) -> Figure:
        """Display the figure either inline (Zed REPL / Jupyter ZMQ kernel) or in a native `gpui` window.

        Parameters
        ----------
        title : str, optional
            Window title when opening a native `gpui 0.3` desktop window.
        window : bool, optional
            - ``True``: always open an interactive native `gpui 0.3` desktop window.
            - ``False``: display inline via ``IPython.display.display(self)``.
            - ``None`` (default): follows ``get_show_mode()`` (set via ``%plotato gpui`` /
              ``%plotato inline``); in ``"auto"`` mode, displays inline inside a Jupyter /
              Zed REPL ZMQ kernel and opens a native `gpui` window in regular scripts.
        block : bool, optional
            When opening a `gpui` window, ``False`` spawns a live-updating detached viewer
            subprocess so interactive terminals, ``plt.ion()`` sessions, and Zed REPL /
            Jupyter kernels remain non-blocking and automatically reflect subsequent
            mutations (default ``False`` inside ZMQ kernels, interactive terminals, or when
            ``plt.ion()`` is enabled; ``True`` in non-interactive standalone scripts).

        Returns
        -------
        Figure
            This figure for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0, 1, 2], [0, 1, 4]); fig.show()
        """
        in_zmq = _is_zmq_notebook_kernel()
        mode = get_show_mode()
        want_window = (
            True
            if window is True
            else False
            if window is False
            else (True if mode == "gpui" else False if mode == "inline" else not in_zmq)
        )

        if not want_window:
            try:
                from IPython.display import display

                display(self)
                return self
            except ImportError:
                if window is False or mode == "inline":
                    return self

        should_block = (
            (not (in_zmq or _is_interactive_terminal() or isinteractive()))
            if block is None
            else bool(block)
        )
        from . import viewer as _viewer_mod

        self._syncing_live_viewer = True
        try:
            spec_json = self._serialize_live_spec()
        finally:
            self._syncing_live_viewer = False

        if should_block:
            proc = _viewer_mod.launch_detached_window(
                spec_json, title=title, detached=False
            )
            try:
                proc.wait()
            except KeyboardInterrupt:
                proc.terminate()
                try:
                    proc.wait(timeout=2.0)
                except Exception:
                    proc.kill()
                raise
        else:
            if (
                self._live_viewer is not None
                and self._live_viewer.is_alive()
                and self._live_viewer.update(spec_json)
            ):
                self._attach_live_sync()
                return self
            if (
                _viewer_mod.launch_detached_window
                is not _viewer_mod._ORIG_LAUNCH_DETACHED_WINDOW
                and _viewer_mod.launch_live_window
                is _viewer_mod._ORIG_LAUNCH_LIVE_WINDOW
            ):
                _viewer_mod.launch_detached_window(
                    spec_json, title=title, detached=True
                )
            else:
                self._live_viewer = _viewer_mod.launch_live_window(
                    spec_json, title=title, detached=True
                )
                self._attach_live_sync()
        return self

    def suptitle(
        self,
        title: str | None,
        *,
        va: str | None = None,
        verticalalignment: str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        fontsize: Any = None,
        size: Any = None,
        weight: Any = None,
        fontweight: Any = None,
        color: Any = None,
        x: float | None = None,
        y: float | None = None,
        pad: Any = None,
        **kwargs: Any,
    ) -> Figure:
        """Set or clear the figure suptitle."""
        self._handle.set_suptitle(None if title is None else str(title))
        st_ov: dict[str, Any] = {}
        eff_fs = fontsize if fontsize is not None else size
        if eff_fs is not None:
            fs_pt = _axes_mod._coerce_fontsize_pt(eff_fs)
            if fs_pt is not None:
                st_ov["suptitle_size"] = fs_pt
        eff_wt = fontweight if fontweight is not None else weight
        if eff_wt is not None:
            st_ov["suptitle_weight"] = str(eff_wt)
        if pad is not None:
            st_ov["suptitle_pad"] = float(
                units(pad, numeric="pt", dest="pt", fontsize=float(rc["font.size"]))
            )
        if st_ov:
            self._handle.set_theme_override(st_ov)
        return self

    def _get_border_axes(
        self,
        *,
        same_type: bool = False,
        force_recalculate: bool = False,
    ) -> dict[str, list[Axes]]:
        """Return axes lying on the outer `'left'`, `'right'`, `'top'`, and `'bottom'` borders."""
        border_axes: dict[str, list[Axes]] = {
            "left": [],
            "right": [],
            "top": [],
            "bottom": [],
        }
        if not self._axes:
            return border_axes

        cell_by_id = self._cell_map_by_id()
        nrows = max(1, int(self._nrows))
        ncols = max(1, int(self._ncols))
        grid: list[list[Axes | None]] = [
            [None for _ in range(ncols)] for _ in range(nrows)
        ]
        grid_type: list[list[str | None]] = [
            [None for _ in range(ncols)] for _ in range(nrows)
        ]
        ax_type: dict[int, str] = {}

        for ax in self._axes:
            r, c, rs, cs = cell_by_id.get(ax._id, (0, 0, 1, 1))
            proj_type = ax.projection
            ax_type[ax._id] = proj_type
            is_vis = ax.get_visible() if hasattr(ax, "get_visible") else True
            for rr in range(r, min(nrows, r + rs)):
                for cc in range(c, min(ncols, c + cs)):
                    if is_vis:
                        grid[rr][cc] = ax
                    grid_type[rr][cc] = proj_type

        dirs = {
            "left": (0, -1),
            "right": (0, 1),
            "top": (-1, 0),
            "bottom": (1, 0),
        }

        def _is_border(ax: Axes, dr: int, dc: int) -> bool:
            r, c, rs, cs = cell_by_id.get(ax._id, (0, 0, 1, 1))
            my_type = ax_type[ax._id]
            for rr in range(r, r + rs):
                for cc in range(c, c + cs):
                    nr, nc = rr + dr, cc + dc
                    while True:
                        if not (0 <= nr < nrows and 0 <= nc < ncols):
                            return True
                        other = grid[nr][nc]
                        if other is ax:
                            nr += dr
                            nc += dc
                            continue
                        if other is None:
                            nr += dr
                            nc += dc
                            continue
                        if not same_type and grid_type[nr][nc] != my_type:
                            return True
                        o_r, o_c, o_rs, o_cs = cell_by_id.get(other._id, (0, 0, 1, 1))
                        if dr == 0:
                            if not (r == o_r and rs == o_rs):
                                return True
                        else:
                            if not (c == o_c and cs == o_cs):
                                return True
                        break
            return False

        for ax in self._axes:
            for side, (dr, dc) in dirs.items():
                if _is_border(ax, dr, dc) and ax not in border_axes[side]:
                    border_axes[side].append(ax)
        return border_axes

    def format(
        self,
        *,
        axs: Any = None,
        suptitle: str | None = None,
        figtitle: str | None = None,
        suptitlesize: Any = None,
        suptitleweight: Any = None,
        suptitlepad: Any = None,
        suptitlecolor: Any = None,
        abc: bool | int | str | None = None,
        abcloc: str | None = None,
        abc_loc: str | None = None,
        abcborder: Any = None,
        abcbbox: Any = None,
        abcsize: Any = None,
        abcweight: Any = None,
        abccolor: Any = None,
        abcpad: Any = None,
        align_row_titles: bool | None = None,
        theme: str | None = None,
        dpi: float | None = None,
        size_in: tuple[Any, Any] | None = None,
        figsize: tuple[Any, Any] | None = None,
        leftlabels: Any = None,
        rightlabels: Any = None,
        toplabels: Any = None,
        bottomlabels: Any = None,
        collabels: Any = None,
        rowlabels: Any = None,
        toplabelweight: Any = None,
        leftlabelweight: Any = None,
        rightlabelweight: Any = None,
        bottomlabelweight: Any = None,
        toplabelsize: Any = None,
        leftlabelsize: Any = None,
        rightlabelsize: Any = None,
        bottomlabelsize: Any = None,
        wspace: Any = None,
        hspace: Any = None,
        space: Any = None,
        left: Any = None,
        right: Any = None,
        top: Any = None,
        bottom: Any = None,
        outerpad: Any = None,
        innerpad: Any = None,
        panelpad: Any = None,
        includepanels: Any = None,
        text_mode: str | None = None,
        typst_preamble: str | None = None,
        **axes_kwargs: Unpack[_FigureAxesBroadcastKwargs],
    ) -> Figure:
        """Configure figure-level styling and broadcast axes-level options to subplots.

        Parameters
        ----------
        suptitle : str, optional
            Centered figure super-title.
        abc : bool or str, optional
            Enable subplot labels (e.g. ``True``, ``"a."``, ``"(a)"``, ``"A)"``).
        abcloc : str, optional
            Anchor corner for subplot labels (``"ul"``, ``"ur"``, ``"l"``, …).
        axs : Axes, SubplotGrid, int, or sequence, optional
            Subset of axes to receive broadcast ``**axes_kwargs`` (default: all axes).
        theme : str, optional
            Apply a named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
        **axes_kwargs : AxesFormatKwargs
            Any ``Axes.format(...)`` keyword arguments broadcast to targeted subplots.

        Returns
        -------
        Figure
            This figure for chaining.

        Example
        -------
        >>> fig, axs = plt.subplots(1, 2)
        >>> fig.format(suptitle="Results", abc="a.", xlabel="Time (s)", grid=True)
        """
        eff_suptitle = suptitle if suptitle is not None else figtitle
        if eff_suptitle is not None:
            self._handle.set_suptitle(str(eff_suptitle))
        eff_abcloc = abcloc if abcloc is not None else abc_loc
        if abc is not None:
            if abc is False or (isinstance(abc, (int, np.integer)) and int(abc) == 0):
                self._handle.set_abc(None, None)
            elif abc is True or (isinstance(abc, (int, np.integer)) and int(abc) == 1):
                self._handle.set_abc(
                    "a",
                    str(eff_abcloc)
                    if eff_abcloc is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                )
            else:
                self._handle.set_abc(
                    str(abc),
                    str(eff_abcloc)
                    if eff_abcloc is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                )
        elif eff_abcloc is not None:
            existing_abc = json.loads(self._handle.to_json()).get("abc")
            if isinstance(existing_abc, dict) and existing_abc.get("style"):
                self._handle.set_abc(str(existing_abc["style"]), str(eff_abcloc))

        for _abc_k, _abc_v in (
            ("abcborder", abcborder),
            ("abcbbox", abcbbox),
            ("abcsize", abcsize),
            ("abcweight", abcweight),
            ("abccolor", abccolor),
            ("abcpad", abcpad),
        ):
            if _abc_v is not None and _abc_k not in axes_kwargs:
                axes_kwargs[_abc_k] = _abc_v

        theme_ov: dict[str, Any] = {}
        if suptitlesize is not None:
            st_fs = _axes_mod._coerce_fontsize_pt(suptitlesize)
            if st_fs is not None:
                theme_ov["suptitle_size"] = st_fs
        if suptitleweight is not None:
            theme_ov["suptitle_weight"] = str(suptitleweight)
        if suptitlepad is not None:
            theme_ov["suptitle_pad"] = float(
                units(
                    suptitlepad,
                    numeric="pt",
                    dest="pt",
                    fontsize=float(rc["font.size"]),
                )
            )
        if abcsize is not None:
            abc_fs = _axes_mod._coerce_fontsize_pt(abcsize)
            if abc_fs is not None:
                theme_ov["abc_size"] = abc_fs
        if abcweight is not None:
            theme_ov["abc_weight"] = str(abcweight)
        if abccolor is not None:
            abc_col = _coerce_color_arg(abccolor)
            if abc_col is not None:
                theme_ov["abc_color"] = abc_col
        if axs is None:
            if axes_kwargs.get("titleweight") is not None:
                theme_ov["title_weight"] = str(axes_kwargs["titleweight"])
            if axes_kwargs.get("titlecolor") is not None:
                t_col = _coerce_color_arg(axes_kwargs["titlecolor"])
                if t_col is not None:
                    theme_ov["title_color"] = t_col
            if axes_kwargs.get("titlesize") is not None:
                t_fs = _axes_mod._coerce_fontsize_pt(axes_kwargs["titlesize"])
                if t_fs is not None:
                    theme_ov["title_size"] = t_fs
            if axes_kwargs.get("labelpad") is not None:
                theme_ov["label_pad"] = float(
                    units(
                        axes_kwargs["labelpad"],
                        numeric="pt",
                        dest="pt",
                        fontsize=float(rc["font.size"]),
                    )
                )
            if axes_kwargs.get("gridlinestyle") is not None:
                theme_ov["grid_linestyle"] = str(axes_kwargs["gridlinestyle"])
        if theme_ov:
            self._handle.set_theme_override(theme_ov)

        if align_row_titles is not None:
            self._handle.set_align_row_titles(bool(align_row_titles))
        if theme is not None:
            self._handle.set_theme(theme)
        if text_mode is not None:
            self.set_text_mode(text_mode)
        if typst_preamble is not None:
            self.set_typst_preamble(typst_preamble)
        if dpi is not None:
            self._handle.set_dpi(float(dpi))
        sz = size_in if size_in is not None else figsize
        if sz is not None:
            w_in = _coerce_unit_in(sz[0])
            h_in = _coerce_unit_in(sz[1])
            assert w_in is not None and h_in is not None
            self._handle.set_size_in(w_in, h_in)
            self._refwidth_target = None
            self._refheight_target = None

        eff_leftlabels = leftlabels if leftlabels is not None else rowlabels
        eff_toplabels = toplabels if toplabels is not None else collabels
        if any(
            v is not None
            for v in (eff_leftlabels, rightlabels, eff_toplabels, bottomlabels)
        ):
            self._handle.set_grid_super_labels(
                left=_coerce_label_list(eff_leftlabels),
                right=_coerce_label_list(rightlabels),
                top=_coerce_label_list(eff_toplabels),
                bottom=_coerce_label_list(bottomlabels),
            )

        if includepanels is not None:
            self._layout_options["includepanels"] = bool(includepanels)
        if outerpad is not None:
            self._layout_options["outerpad"] = outerpad
        if innerpad is not None:
            self._layout_options["innerpad"] = innerpad
        if panelpad is not None:
            self._layout_options["panelpad"] = panelpad

        eff_wspace = (
            wspace if wspace is not None else (space if space is not None else innerpad)
        )
        eff_hspace = (
            hspace if hspace is not None else (space if space is not None else innerpad)
        )
        ws_pt = _coerce_spacing_pt(eff_wspace)
        hs_pt = _coerce_spacing_pt(eff_hspace)
        op_pt = _coerce_spacing_pt(outerpad)
        ip_pt = _coerce_spacing_pt(innerpad)
        pp_pt = _coerce_spacing_pt(panelpad)
        l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
        r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
        t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
        b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
        if any(
            v is not None
            for v in (ws_pt, hs_pt, l_pt, r_pt, t_pt, b_pt, op_pt, ip_pt, pp_pt)
        ):
            self._handle.set_grid_spacing(
                wspace_pt=ws_pt,
                hspace_pt=hs_pt,
                left_pad_pt=l_pt,
                right_pad_pt=r_pt,
                top_pad_pt=t_pt,
                bottom_pad_pt=b_pt,
                outer_pad_pt=op_pt,
                inner_pad_pt=ip_pt,
                panel_pad_pt=pp_pt,
            )

        if axes_kwargs:
            if axs is None:
                target_axes = self._axes
            elif isinstance(axs, Axes):
                target_axes = [axs]
            elif isinstance(axs, AxesGrid):
                target_axes = axs.flat
            elif isinstance(axs, (int, np.integer)) and not isinstance(axs, bool):
                target_axes = [self._axes[_norm_index(int(axs), len(self._axes))]]
            elif isinstance(axs, Sequence) and not isinstance(axs, (str, bytes)):
                items = list(axs)
                if items and all(
                    isinstance(a, (int, np.integer)) and not isinstance(a, bool)
                    for a in items
                ):
                    target_axes = [
                        self._axes[_norm_index(int(a), len(self._axes))] for a in items
                    ]
                else:
                    target_axes = items
            else:
                raise TypeError(
                    f"axs must be Axes, AxesGrid, int, or sequence of Axes, got {type(axs).__name__}"
                )
            _format_axes_list(target_axes, axes_kwargs)
        return self

    def _cell_map_by_id(self) -> dict[int, tuple[int, int, int, int]]:
        cell_by_id: dict[int, tuple[int, int, int, int]] = {}
        if self._grid is not None and self._grid._cells is not None:
            for a, cell in zip(self._axes, self._grid._cells):
                cell_by_id[a._id] = cell
        elif len(self._axes) == self._nrows * self._ncols:
            for idx, a in enumerate(self._axes):
                cell_by_id[a._id] = (idx // self._ncols, idx % self._ncols, 1, 1)
        else:
            parsed = json.loads(self._handle.to_json())
            for ax_spec in parsed.get("axes", []):
                c = ax_spec.get("cell", {})
                cell_by_id[int(ax_spec["id"])] = (
                    int(c.get("row", 0)),
                    int(c.get("col", 0)),
                    int(c.get("rowspan", 1)),
                    int(c.get("colspan", 1)),
                )
        return cell_by_id

    def _resolve_guide_target(
        self,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        one_based: bool = False,
    ) -> tuple[str, int | None, int | None, int | None, int | None, int | None]:
        if ax is not None:
            if isinstance(ax, AxesGrid):
                ax_items: list[Any] = ax.flat
            elif isinstance(ax, (Sequence, np.ndarray)) and not isinstance(
                ax, (str, bytes)
            ):
                ax_items = list(ax)
            else:
                ax_id = ax._id if isinstance(ax, Axes) else int(ax)
                return ("axes", ax_id, None, None, None, None)

            if len(ax_items) == 0:
                raise ValueError("ax sequence must not be empty")
            if len(ax_items) == 1:
                first = ax_items[0]
                ax_id = first._id if isinstance(first, Axes) else int(first)
                return ("axes", ax_id, None, None, None, None)

            cell_by_id = self._cell_map_by_id()
            r0 = self._nrows - 1
            r1 = 0
            c0 = self._ncols - 1
            c1 = 0
            for item in ax_items:
                aid = item._id if isinstance(item, Axes) else int(item)
                if aid not in cell_by_id:
                    raise ValueError(
                        f"cannot infer grid span for unknown axes id {aid}"
                    )
                r, c, rs, cs = cell_by_id[aid]
                r0 = min(r0, r)
                r1 = max(r1, r + rs - 1)
                c0 = min(c0, c)
                c1 = max(c1, c + cs - 1)
            return ("span", None, r0, r1, c0, c1)
        if span is not None:
            if isinstance(span, Axes):
                return ("axes", span._id, None, None, None, None)
            if isinstance(span, Sequence) and not isinstance(span, (str, bytes)):
                if len(span) == 4:
                    r0 = _norm_index(int(span[0]), self._nrows)
                    r1 = _norm_index(int(span[1]), self._nrows)
                    c0 = _norm_index(int(span[2]), self._ncols)
                    c1 = _norm_index(int(span[3]), self._ncols)
                    return (
                        "span",
                        None,
                        min(r0, r1),
                        max(r0, r1),
                        min(c0, c1),
                        max(c0, c1),
                    )
                if len(span) == 2:
                    r0, r1 = _parse_span_range(span[0], self._nrows)
                    c0, c1 = _parse_span_range(span[1], self._ncols)
                    return ("span", None, r0, r1, c0, c1)
            raise ValueError(f"invalid span specification: {span!r}")
        if any(v is not None for v in (row, col, rows, cols)):
            span_parser = _parse_1based_span_range if one_based else _parse_span_range
            r0, r1 = span_parser(rows if rows is not None else row, self._nrows)
            c0, c1 = span_parser(cols if cols is not None else col, self._ncols)
            return ("span", None, r0, r1, c0, c1)
        return ("figure", None, None, None, None, None)

    def _emit_legend_from_kw(
        self,
        target_key: tuple[Any, ...],
        leg_kw: dict[str, Any],
    ) -> None:
        target_kind, axes_id, r0, r1, c0, c1 = target_key
        emit_kw = dict(leg_kw)
        raw_entries = emit_kw.get("entries")
        if raw_entries is None:
            auto_ids = emit_kw.get("auto_entries_from_axes_ids")
            if auto_ids is not None:
                cand_ids = [int(i) for i in auto_ids]
            elif target_kind == "axes" and axes_id is not None:
                cand_ids = [int(axes_id)]
            elif target_kind == "span" and None not in (r0, r1, c0, c1):
                cell_by_id = self._cell_map_by_id()
                cand_ids = [
                    a._id
                    for a in self._axes
                    if (
                        r0 <= cell_by_id.get(a._id, (0, 0, 1, 1))[0] <= r1
                        and c0 <= cell_by_id.get(a._id, (0, 0, 1, 1))[1] <= c1
                    )
                ]
            else:
                cand_ids = [a._id for a in self._axes]
            if cand_ids and self._auto_legend_needs_python_collection(cand_ids):
                collected = self._collect_auto_entries_for_axes_ids(cand_ids)
                if collected:
                    emit_kw["entries"] = collected
                    raw_entries = collected
                    emit_kw.pop("auto_entries_from_axes_ids", None)

        if raw_entries is not None:
            if (
                getattr(raw_entries, "_auto_center", False)
                and emit_kw.get("center") is None
            ):
                emit_kw["center"] = True
            multi_ncols = getattr(raw_entries, "_multi_row_ncols", None)
            if multi_ncols is not None and emit_kw.get("ncols") is None:
                emit_kw["ncols"] = int(multi_ncols)
            merged_entries = list(raw_entries)
            emit_kw["entries"] = merged_entries
            self._last_legend_entries = merged_entries
            if target_kind == "axes" and axes_id is not None:
                for ax_obj in self._axes:
                    if ax_obj._id == axes_id:
                        ax_obj._last_legend_entries = merged_entries
                        break

        # UltraPlot outer horizontal legend wrapping: avoid wide single-row overflow
        # or trailing empty columns under `order="F"` when `ncols` is omitted.
        norm_loc = _normalize_guide_loc(emit_kw.get("loc"), "ur")
        if norm_loc in ("t", "b") and emit_kw.get("ncols") is None:
            n_ent = len(emit_kw["entries"]) if emit_kw.get("entries") is not None else 0
            if emit_kw.get("center") is True and n_ent >= 4:
                emit_kw["ncols"] = 3
            elif n_ent > 6:
                emit_kw["ncols"] = 3 if n_ent <= 9 else 4

        self._handle.add_legend(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            **emit_kw,
        )

    def _emit_colorbar_from_kw(
        self,
        target_key: tuple[Any, ...],
        cb_kw: dict[str, Any],
    ) -> int | None:
        target_kind, axes_id, r0, r1, c0, c1 = target_key
        self._handle.add_colorbar(
            target_kind=target_kind,
            axes_id=axes_id,
            row_start=r0,
            row_end=r1,
            col_start=c0,
            col_end=c1,
            **cb_kw,
        )
        return self._handle.last_colorbar_id()

    def _merge_legend_slot(
        self,
        slot: dict[str, Any],
        leg_kw: dict[str, Any],
        auto_axes_id: int | None,
    ) -> None:
        new_entries = leg_kw.get("entries")
        if new_entries is not None:
            slot["entries"].extend(new_entries)
        elif leg_kw.get("auto_entries_from_axes_ids") is not None:
            slot["include_auto"] = True
            for aid in leg_kw["auto_entries_from_axes_ids"]:
                if aid not in slot["auto_axes_ids"]:
                    slot["auto_axes_ids"].append(aid)
        else:
            slot["include_auto"] = True
            if auto_axes_id is not None and auto_axes_id not in slot["auto_axes_ids"]:
                slot["auto_axes_ids"].append(auto_axes_id)

        merged_kw = slot["kw"]
        for k, v in leg_kw.items():
            if k in ("entries", "auto_entries_from_axes_ids"):
                continue
            if v is not None or k not in merged_kw:
                if v is not None:
                    merged_kw[k] = v
                elif k not in merged_kw:
                    merged_kw[k] = v

    def _auto_legend_needs_python_collection(self, axes_ids: Sequence[int]) -> bool:
        """Return True when target axes contain labeled panel/contour/pcolormesh series missed by Rust auto-collect."""
        try:
            return bool(
                self._handle.axes_has_labeled_mappable_or_panel(
                    [int(aid) for aid in axes_ids]
                )
            )
        except Exception:
            return False

    def _collect_auto_entries_for_axes_ids(
        self,
        axes_ids: Sequence[int],
    ) -> list[dict[str, Any]]:
        collected: list[dict[str, Any]] = []
        id_set = set(int(i) for i in axes_ids)
        try:
            spec_doc = json.loads(self._handle.to_json())
        except Exception:
            return collected
        custom_cmaps = (
            spec_doc.get("custom_colormaps") if isinstance(spec_doc, dict) else None
        )

        def _scan_ax(ax_dict: dict[str, Any], force_collect: bool = False) -> None:
            aid = int(ax_dict.get("id", -1))
            active = force_collect or (aid in id_set)
            if active:
                for ser in ax_dict.get("series", ()):
                    ent = _series_variant_to_entry(ser, custom_cmaps=custom_cmaps)
                    if ent is not None and ent.get("label"):
                        collected.append(ent)
            for twin_k in ("twin_x", "twin_y"):
                if isinstance(ax_dict.get(twin_k), dict):
                    _scan_ax(ax_dict[twin_k], force_collect=active)
            # Follow UltraPlot `ax._iter_axes()` order: insets precede panels.
            for ins in ax_dict.get("insets", ()):
                if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                    _scan_ax(ins["axes"], force_collect=active)
            for p in ax_dict.get("panels", ()):
                if isinstance(p, dict) and isinstance(p.get("axes"), dict):
                    _scan_ax(p["axes"], force_collect=active)

        for ax_d in spec_doc.get("axes", ()):
            _scan_ax(ax_d, force_collect=False)
        return collected

    def _flush_legend_slot(
        self,
        target_key: tuple[Any, ...],
        slot: dict[str, Any],
    ) -> None:
        kw = dict(slot["kw"])
        entries = list(slot["entries"])
        auto_ids = list(slot["auto_axes_ids"])
        if entries:
            if slot["include_auto"]:
                target_ids = (
                    auto_ids
                    if auto_ids
                    else (
                        [target_key[1]]
                        if target_key[0] == "axes" and target_key[1] is not None
                        else [a._id for a in self._axes]
                    )
                )
                auto_entries = self._collect_auto_entries_for_axes_ids(target_ids)
                entries = auto_entries + entries
            kw["entries"] = entries
        elif auto_ids and target_key[0] != "axes":
            kw["auto_entries_from_axes_ids"] = auto_ids
        callbacks = slot.get("on_flush")
        emitted_idx = (
            len(json.loads(self._handle.to_json()).get("guides", []))
            if callbacks
            else None
        )
        self._emit_legend_from_kw(target_key, kw)
        if callbacks and emitted_idx is not None:
            after_len = len(json.loads(self._handle.to_json()).get("guides", []))
            if after_len > emitted_idx:
                for cb in callbacks:
                    cb(emitted_idx)

    def _handle_legend_queue(
        self,
        target_key: tuple[Any, ...],
        norm_loc: str,
        *,
        queue: bool,
        leg_kw: dict[str, Any],
        auto_axes_id: int | None = None,
    ) -> None:
        qkey = ("legend", target_key, norm_loc)
        if queue:
            slot = self._guide_queue.get(qkey)
            if slot is None:
                slot = {
                    "entries": [],
                    "include_auto": False,
                    "auto_axes_ids": [],
                    "kw": {},
                }
                self._guide_queue[qkey] = slot
            self._merge_legend_slot(slot, leg_kw, auto_axes_id)
            return

        slot = self._guide_queue.pop(qkey, None)
        if slot is not None:
            self._merge_legend_slot(slot, leg_kw, auto_axes_id)
            self._flush_legend_slot(target_key, slot)
        else:
            self._emit_legend_from_kw(target_key, leg_kw)

    def _merge_colorbar_slot(
        self,
        slot: dict[str, Any],
        cb_kw: dict[str, Any],
        *,
        explicit_cmap: bool,
        explicit_vmin: bool,
        explicit_vmax: bool,
    ) -> None:
        cur = slot["kw"]
        if not cur:
            slot["kw"] = dict(cb_kw)
            slot["explicit_vmin"] = explicit_vmin
            slot["explicit_vmax"] = explicit_vmax
            return
        if not explicit_vmin and not slot.get("explicit_vmin"):
            cur["vmin"] = min(float(cur["vmin"]), float(cb_kw["vmin"]))
        elif explicit_vmin:
            cur["vmin"] = float(cb_kw["vmin"])
            slot["explicit_vmin"] = True
        if not explicit_vmax and not slot.get("explicit_vmax"):
            cur["vmax"] = max(float(cur["vmax"]), float(cb_kw["vmax"]))
        elif explicit_vmax:
            cur["vmax"] = float(cb_kw["vmax"])
            slot["explicit_vmax"] = True
        if explicit_cmap and cb_kw.get("colormap") is not None:
            cur["colormap"] = cb_kw["colormap"]
        for k, v in cb_kw.items():
            if k in ("vmin", "vmax", "colormap"):
                continue
            if v is not None:
                cur[k] = v

    def _find_axes_obj(self, axes_id: int) -> Axes | None:
        for ax in self._axes:
            if ax._id == axes_id:
                return ax
            pdict = getattr(ax, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        if pax._id == axes_id:
                            return pax
        return None

    def _extract_1d_series_for_colorbar(
        self,
        axes_id: int,
    ) -> list[tuple[str, str | None]]:
        """Return `[(hex_color, label_or_None), ...]` for 1D artist series on `axes_id`."""
        try:
            return list(self._handle.axes_1d_series_colors_labels(int(axes_id)))
        except Exception:
            return []

    def _register_discrete_colors_cmap(self, colors: Sequence[str]) -> str:
        """Register a crisp 256-entry step LUT colormap for discrete artist colors and return its name."""
        rgba8: list[tuple[int, int, int, int]] = []
        for c in colors:
            r, g, b, a = parse_color_rgba(c)
            rgba8.append(
                (
                    int(round(max(0.0, min(1.0, r)) * 255.0)),
                    int(round(max(0.0, min(1.0, g)) * 255.0)),
                    int(round(max(0.0, min(1.0, b)) * 255.0)),
                    int(round(max(0.0, min(1.0, a)) * 255.0)),
                )
            )
        if not rgba8:
            return resolve_cmap_name(rc["cmap"]) or "Fire"
        n = len(rgba8)
        lut = [rgba8[min(n - 1, (i * n) // 256)] for i in range(256)]
        sig = "_".join(f"{r:02x}{g:02x}{b:02x}" for r, g, b, _ in rgba8[:12])
        name = f"__discrete_artists_{n}_{abs(hash(tuple(rgba8))) % 1000000}_{sig[:32]}"
        self._handle.register_colormap(name, lut)
        return name

    def _handle_colorbar_queue(
        self,
        target_key: tuple[Any, ...],
        norm_loc: str,
        *,
        queue: bool,
        cb_kw: dict[str, Any],
        explicit_cmap: bool,
        explicit_vmin: bool,
        explicit_vmax: bool,
    ) -> tuple[int | None, dict[str, Any] | None]:
        # On-the-fly 1D artist colorbars (e.g. `ax.plot(..., colorbar='b')` or `ax.colorbar(hs, ...)`)
        # have no explicit cmap and no 2D mappable on the target axes. Defer & merge repeated calls
        # on the same `(target_key, norm_loc)` so we build a single discrete colorbar from the real
        # 1D series colors and labels at flush time.
        target_kind, axes_id = target_key[0], target_key[1]
        pkey = (target_key, norm_loc)
        if not explicit_cmap and target_kind == "axes" and axes_id is not None:
            ax_obj = self._find_axes_obj(int(axes_id))
            if ax_obj is not None and getattr(ax_obj, "_last_mappable", None) is None:
                series_1d = self._extract_1d_series_for_colorbar(int(axes_id))
                if series_1d:
                    slot = self._pending_1d_colorbars.get(pkey)
                    if slot is None:
                        slot = {
                            "kw": dict(cb_kw),
                            "explicit_vmin": explicit_vmin,
                            "explicit_vmax": explicit_vmax,
                            "explicit_norm": cb_kw.get("norm") is not None,
                        }
                        self._pending_1d_colorbars[pkey] = slot
                    else:
                        cur = slot["kw"]
                        for k, v in cb_kw.items():
                            if k in ("colormap", "vmin", "vmax"):
                                continue
                            if v is not None:
                                cur[k] = v
                        if explicit_vmin:
                            cur["vmin"] = cb_kw["vmin"]
                            slot["explicit_vmin"] = True
                        if explicit_vmax:
                            cur["vmax"] = cb_kw["vmax"]
                            slot["explicit_vmax"] = True
                        if cb_kw.get("norm") is not None:
                            slot["explicit_norm"] = True
                    return (None, slot)

        # Pop and merge any pending 1D colorbar on the same slot so a subsequent 2D mappable
        # (or explicit cmap colorbar) replaces/merges it cleanly instead of emitting duplicates.
        pending_1d = self._pending_1d_colorbars.pop(pkey, None)
        carried_proxies: list[_ColorbarProxy] = []
        merged_cb_kw = dict(cb_kw)
        if pending_1d is not None:
            carried_proxies.extend(pending_1d.get("proxies", ()))
            for k, v in pending_1d["kw"].items():
                if k in (
                    "colormap",
                    "vmin",
                    "vmax",
                    "norm",
                    "extend",
                    "ticks",
                    "locator",
                    "formatter",
                ):
                    continue
                if merged_cb_kw.get(k) is None and v is not None:
                    merged_cb_kw[k] = v

        qkey = ("colorbar", target_key, norm_loc)
        if queue:
            slot = self._guide_queue.get(qkey)
            if slot is None:
                slot = {
                    "kw": {},
                    "explicit_vmin": False,
                    "explicit_vmax": False,
                    "proxies": [],
                }
                self._guide_queue[qkey] = slot
            if carried_proxies:
                slot.setdefault("proxies", []).extend(carried_proxies)
                for p in carried_proxies:
                    p._slot_ref = slot
            self._merge_colorbar_slot(
                slot,
                merged_cb_kw,
                explicit_cmap=explicit_cmap,
                explicit_vmin=explicit_vmin,
                explicit_vmax=explicit_vmax,
            )
            return (None, slot)

        slot = self._guide_queue.pop(qkey, None)
        if slot is not None:
            carried_proxies.extend(slot.get("proxies", ()))
            self._merge_colorbar_slot(
                slot,
                merged_cb_kw,
                explicit_cmap=explicit_cmap,
                explicit_vmin=explicit_vmin,
                explicit_vmax=explicit_vmax,
            )
            cb_id = self._emit_colorbar_from_kw(target_key, slot["kw"])
        else:
            cb_id = self._emit_colorbar_from_kw(target_key, merged_cb_kw)
        for p in carried_proxies:
            p._bind_id(cb_id)
        return (cb_id, None)

    def _make_colorbar_proxy(
        self,
        cb_id: int | None,
        slot_ref: dict[str, Any] | None,
        *,
        host_ax: Any = None,
        fallback: Any = None,
    ) -> _ColorbarProxy:
        proxy = _ColorbarProxy(
            self,
            cb_id,
            slot_ref=slot_ref,
            host_ax=host_ax,
            fallback=fallback if fallback is not None else self,
        )
        if cb_id is None and slot_ref is not None:
            slot_ref.setdefault("proxies", []).append(proxy)
        return proxy

    def _flush_1d_colorbar_slot(
        self,
        target_key: tuple[Any, ...],
        slot: dict[str, Any],
    ) -> None:
        cb_kw = dict(slot["kw"])
        axes_id = target_key[1]
        if axes_id is not None:
            series_1d = self._extract_1d_series_for_colorbar(int(axes_id))
            if series_1d:
                colors = [c for c, _ in series_1d]
                labels = [lbl for _, lbl in series_1d]
                n = len(colors)
                cb_kw["colormap"] = self._register_discrete_colors_cmap(colors)
                if not slot.get("explicit_norm") and cb_kw.get("norm") is None:
                    edges = [float(i) - 0.5 for i in range(n + 1)]
                    cb_kw["norm"] = {"kind": "boundary", "boundaries": edges}
                    if not slot.get("explicit_vmin"):
                        cb_kw["vmin"] = float(edges[0])
                    if not slot.get("explicit_vmax"):
                        cb_kw["vmax"] = float(edges[-1])
                if (
                    cb_kw.get("ticks") is None
                    and cb_kw.get("formatter") is None
                    and cb_kw.get("locator") is None
                ):
                    if all(lbl is not None for lbl in labels):
                        lbl_strs = [str(lbl) for lbl in labels]
                        cb_kw["ticks"] = [float(i) for i in range(n)]
                        cb_kw["formatter"] = {"kind": "fixed", "labels": lbl_strs}
                    else:
                        is_inset = (
                            str(cb_kw.get("side", "")).strip().lower()
                            in _INSET_COLORBAR_LOCS
                        )
                        if n <= 6:
                            cb_kw["ticks"] = [float(i) for i in range(n)]
                        elif is_inset:
                            step = max(2, int(round(n / 2.0)))
                            cb_kw["ticks"] = [float(i) for i in range(0, n, step)]
                        else:
                            step = 2 if n <= 12 else max(2, n // 5)
                            cb_kw["ticks"] = [float(i) for i in range(0, n, step)]
        cb_id = self._emit_colorbar_from_kw(target_key, cb_kw)
        for p in slot.get("proxies", ()):
            p._bind_id(cb_id)

    def _sync_spec_for_render(self) -> None:
        """Synchronize Python-side format metadata, ABC templates, and sharing masks into Rust `FigureSpec`."""
        if not self._axes:
            return

        # Fast path: apply cheap in-place Rust fixups and check whether any Python-side
        # metadata or complex layout rule actually requires a full JSON spec roundtrip.
        py_needs_json = bool(
            getattr(self, "_fancy_arrow_axes", None)
            or getattr(self, "_custom_arrow_axes", None)
        )
        has_suptitle = bool(self._handle.has_suptitle())
        for a in self._axes:
            if py_needs_json:
                break
            meta = getattr(a, "_format_meta", None)
            if isinstance(meta, dict):
                if not has_suptitle:
                    st = meta.get("suptitle", meta.get("figtitle"))
                    if st is not None and str(st):
                        py_needs_json = True
                        break
                if (
                    meta.get("xticklabelloc") is not None
                    or meta.get("yticklabelloc") is not None
                    or "_raw_geo_labels" in meta
                    or "_raw_geo_lonlabels" in meta
                    or "_raw_geo_latlabels" in meta
                ):
                    py_needs_json = True
                    break
            if getattr(a, "_custom_arrows", None) or getattr(a, "_fancy_arrows", None):
                py_needs_json = True
                break
            gl = getattr(a, "_gridlines_major", None)
            if gl is not None and (
                gl.right_labels
                or (
                    len(self._axes) > 1
                    and (gl.top_labels or gl.bottom_labels or gl.left_labels)
                )
            ):
                py_needs_json = True
                break

        is_mosaic = bool(self._grid is not None and self._grid._is_mosaic)
        rust_needs_json = bool(self._handle.apply_fast_render_sync(is_mosaic))
        if not py_needs_json and not rust_needs_json:
            return

        try:
            spec_doc = json.loads(self._handle.to_json())
        except Exception:
            return
        if not isinstance(spec_doc, dict):
            return
        axes_specs = spec_doc.get("axes")
        if not isinstance(axes_specs, list) or not axes_specs:
            return

        ax_by_id: dict[int, Axes] = {a._id: a for a in self._axes}
        dirty = False

        # 1. Propagate suptitle/figtitle set via `ax.format(..., suptitle=...)`
        if spec_doc.get("suptitle") is None:
            for a in self._axes:
                meta = getattr(a, "_format_meta", None)
                if isinstance(meta, dict):
                    st = meta.get("suptitle", meta.get("figtitle"))
                    if st is not None and str(st):
                        spec_doc["suptitle"] = str(st)
                        dirty = True
                        break

        # 2. Propagate per-axes `xticklabelloc` / `yticklabelloc` overrides without clobbering formatters
        for ax_spec in axes_specs:
            aid = int(ax_spec.get("id", -1))
            ax_obj = ax_by_id.get(aid)
            if ax_obj is None:
                continue
            meta = getattr(ax_obj, "_format_meta", None)
            if not isinstance(meta, dict):
                continue
            cfg = ax_spec.setdefault("config", {})
            xtl = meta.get("xticklabelloc")
            if xtl is not None and cfg.get("xtick_label_loc") is None:
                xtl_s = (
                    str(xtl).strip().lower()
                    if not isinstance(xtl, bool)
                    else ("bottom" if xtl else "neither")
                )
                xtl_map = {
                    "t": "Top",
                    "top": "Top",
                    "b": "Bottom",
                    "bottom": "Bottom",
                    "both": "Both",
                    "all": "Both",
                    "neither": "Neither",
                    "none": "Neither",
                    "off": "Neither",
                    "false": "Neither",
                    "": "Neither",
                }
                mapped_x = xtl_map.get(xtl_s)
                if mapped_x is not None:
                    cfg["xtick_label_loc"] = mapped_x
                    if mapped_x == "Top" and cfg.get("x_tick_loc") is None:
                        cfg["x_tick_loc"] = "Top"
                    dirty = True
            ytl = meta.get("yticklabelloc")
            if ytl is not None and cfg.get("ytick_label_loc") is None:
                ytl_s = (
                    str(ytl).strip().lower()
                    if not isinstance(ytl, bool)
                    else ("left" if ytl else "neither")
                )
                ytl_map = {
                    "l": "Left",
                    "left": "Left",
                    "r": "Right",
                    "right": "Right",
                    "both": "Both",
                    "all": "Both",
                    "neither": "Neither",
                    "none": "Neither",
                    "off": "Neither",
                    "false": "Neither",
                    "": "Neither",
                }
                mapped_y = ytl_map.get(ytl_s)
                if mapped_y is not None:
                    cfg["ytick_label_loc"] = mapped_y
                    if mapped_y == "Right" and cfg.get("y_tick_loc") is None:
                        cfg["y_tick_loc"] = "Right"
                    dirty = True

        # 3. ABC deduplication (per-axes `abc="a."` -> `"a.", "b."`) & mosaic array-order ABC
        abc_cfg = spec_doc.get("abc")
        if abc_cfg is None and len(axes_specs) > 1:
            for idx, ax_spec in enumerate(axes_specs):
                if idx == 0:
                    continue
                cfg = ax_spec.get("config") or {}
                ov = cfg.get("abc_override")
                if isinstance(ov, str) and ov.strip() in _ABC_START_TEMPLATES:
                    formatted = _format_abc_style(ov.strip(), idx)
                    if formatted != ov:
                        cfg["abc_override"] = formatted
                        dirty = True
        elif isinstance(abc_cfg, dict) and abc_cfg.get("style") and len(axes_specs) > 1:
            if self._grid is not None and self._grid._is_mosaic:
                # Rust orders figure-level ABC by `(row, col)`; UltraPlot orders mosaic ABC
                # by subplot array number (creation order in `axes_specs`).
                cells_rc = [
                    (
                        int((a.get("cell") or {}).get("row", 0)),
                        int((a.get("cell") or {}).get("col", 0)),
                        i,
                    )
                    for i, a in enumerate(axes_specs)
                ]
                sorted_order = [t[2] for t in sorted(cells_rc)]
                if sorted_order != list(range(len(axes_specs))):
                    style_str = str(abc_cfg["style"])
                    abc_loc_name = str(abc_cfg.get("loc", "UpperLeftOuter"))
                    loc_to_title_key = {
                        "UpperLeftInner": "ultitle",
                        "UpperCenterInner": "uctitle",
                        "UpperRightInner": "urtitle",
                        "LowerLeftInner": "lltitle",
                        "LowerCenterInner": "lctitle",
                        "LowerRightInner": "lrtitle",
                        "UpperLeftOuter": "ltitle",
                        "UpperRightOuter": "rtitle",
                    }
                    for idx, ax_spec in enumerate(axes_specs):
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("abc_override") is None:
                            formatted = _format_abc_style(style_str, idx)
                            # Rust's `is_abc_style_template` re-formats single-alnum templates
                            # ('a', 'A', '1') using row-major order, which would turn idx==0
                            # ("A.") into "B." when subplot 0 is not at (0, 0). Route idx==0
                            # through the matching title slot so it renders verbatim as "A.".
                            if (
                                idx == 0
                                and sorted_order[0] != 0
                                and formatted.strip() in _ABC_START_TEMPLATES
                            ):
                                title_key = loc_to_title_key.get(abc_loc_name)
                                if title_key is not None and cfg.get(title_key) is None:
                                    cfg["abc_override"] = ""
                                    cfg[title_key] = formatted
                                    dirty = True
                                else:
                                    cfg["abc_override"] = formatted
                                    dirty = True
                            else:
                                cfg["abc_override"] = formatted
                                dirty = True

        grid = spec_doc.setdefault("grid", {})
        raw_sx_lvl = grid.get("share_x_level")
        raw_sy_lvl = grid.get("share_y_level")
        sx_lvl = (
            int(raw_sx_lvl)
            if raw_sx_lvl is not None
            else (0 if str(grid.get("share_x", "Auto")) == "None" else 3)
        )
        sy_lvl = (
            int(raw_sy_lvl)
            if raw_sy_lvl is not None
            else (0 if str(grid.get("share_y", "Auto")) == "None" else 3)
        )
        border_axes = self._get_border_axes()
        top_ids = {a._id for a in border_axes.get("top", ())}
        bottom_ids = {a._id for a in border_axes.get("bottom", ())}
        left_ids = {a._id for a in border_axes.get("left", ())}
        right_ids = {a._id for a in border_axes.get("right", ())}
        cell_by_id = self._cell_map_by_id()
        spec_by_id = {int(a.get("id", -1)): a for a in axes_specs}

        # 3b. Geo projection polish:
        #   - Transparent land fill when `coast=True` without `land=True` (avoids solid black fill)
        #   - Auto-sync `ref_aspect` from zoomed rectilinear `lonlim`/`latlim`
        #   - Per-side `lonlabels`/`latlabels` propagation, `share="all"` interior culling,
        #     and right-panel latitude tick handoff (`test_geo_with_panels`).
        geo_rectilinear_names = {"PlateCarree", "Mercator"}
        ref_ax_idx = max(0, min(len(axes_specs) - 1, int(self._refnum) - 1))
        for idx, ax_spec in enumerate(axes_specs):
            proj_obj = ax_spec.get("projection")
            if not (
                isinstance(proj_obj, dict) and isinstance(proj_obj.get("Geo"), dict)
            ):
                continue
            geo = proj_obj["Geo"]
            aid = int(ax_spec.get("id", -1))
            ax_obj = ax_by_id.get(aid)

            # Coastlines without explicit land fill -> transparent land (outline only)
            if geo.get("show_coastlines") and geo.get("land_color") is None:
                geo["land_color"] = {"r": 0.0, "g": 0.0, "b": 0.0, "a": 0.0}
                dirty = True

            # Determine projection variant name
            gproj = geo.get("projection")
            gproj_name = (
                gproj
                if isinstance(gproj, str)
                else (next(iter(gproj.keys()), "") if isinstance(gproj, dict) else "")
            )
            is_rectilinear = gproj_name in geo_rectilinear_names

            # Sync grid ref_aspect from zoomed rectilinear lonlim/latlim when not user-fixed
            if (
                idx == ref_ax_idx
                and is_rectilinear
                and not self._refaspect_explicit
                and spec_doc.get("size_in") is None
            ):
                lonlim = geo.get("lonlim")
                latlim = geo.get("latlim")
                if (
                    isinstance(lonlim, (list, tuple))
                    and len(lonlim) == 2
                    and isinstance(latlim, (list, tuple))
                    and len(latlim) == 2
                ):
                    lon_span = abs(float(lonlim[1]) - float(lonlim[0]))
                    lat_span = abs(float(latlim[1]) - float(latlim[0]))
                    if lon_span > 1e-6 and lat_span > 1e-6:
                        geo_ar = max(0.25, min(4.0, lon_span / lat_span))
                        cell = ax_spec.get("cell") or {}
                        r0_c = int(cell.get("row", 0))
                        c0_c = int(cell.get("col", 0))
                        rs_c = int(cell.get("rowspan", 1))
                        cs_c = int(cell.get("colspan", 1))
                        wrs = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
                        hrs = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
                        wr_s = (
                            sum(
                                float(wrs[c])
                                for c in range(c0_c, min(len(wrs), c0_c + cs_c))
                            )
                            or 1.0
                        )
                        hr_s = (
                            sum(
                                float(hrs[r])
                                for r in range(r0_c, min(len(hrs), r0_c + rs_c))
                            )
                            or 1.0
                        )
                        target_ra = geo_ar * (hr_s / max(wr_s, 1e-12))
                        cur_ra = float(grid.get("ref_aspect", 1.0))
                        if abs(cur_ra - target_ra) > 1e-3:
                            grid["ref_aspect"] = target_ra
                            dirty = True

            # Per-side lonlabels / latlabels propagation & interior culling
            meta = getattr(ax_obj, "_format_meta", None) if ax_obj is not None else None
            has_raw_geo_lbls = isinstance(meta, dict) and any(
                k in meta
                for k in ("_raw_geo_labels", "_raw_geo_lonlabels", "_raw_geo_latlabels")
            )
            gl = (
                getattr(ax_obj, "gridlines_major", None) if ax_obj is not None else None
            )
            if has_raw_geo_lbls or gl is not None:
                if has_raw_geo_lbls and isinstance(meta, dict):
                    top_on, bot_on, left_on, right_on = _parse_geo_side_flags(
                        labels=meta.get("_raw_geo_labels"),
                        lonlabels=meta.get("_raw_geo_lonlabels"),
                        latlabels=meta.get("_raw_geo_latlabels"),
                    )
                else:
                    top_on = bool(getattr(gl, "top_labels", False))
                    bot_on = bool(getattr(gl, "bottom_labels", False))
                    left_on = bool(getattr(gl, "left_labels", False))
                    right_on = bool(getattr(gl, "right_labels", False))

                if len(axes_specs) > 1 and is_rectilinear:
                    if sx_lvl >= 3:
                        if top_on and aid not in top_ids:
                            top_on = False
                        if bot_on and aid not in bottom_ids:
                            bot_on = False
                    if sy_lvl >= 3:
                        if left_on and aid not in left_ids:
                            left_on = False
                        if right_on and aid not in right_ids:
                            right_on = False

                if gl is not None:
                    gl.top_labels = top_on
                    gl.bottom_labels = bot_on
                    gl.left_labels = left_on
                    gl.right_labels = right_on

                # Check if right-side lat labels should hand off to an attached right panel
                right_panels = [
                    p
                    for p in (ax_spec.get("panels") or [])
                    if isinstance(p, dict) and p.get("side") == "Right"
                ]
                if right_panels and right_on and not left_on:
                    rp = right_panels[-1]
                    rp_ax = rp.get("axes")
                    if isinstance(rp_ax, dict):
                        rp_cfg = rp_ax.setdefault("config", {})
                        if rp_cfg.get("y_tick_loc") != "Right":
                            rp_cfg["y_tick_loc"] = "Right"
                            dirty = True
                        if rp_cfg.get("y_formatter") is None:
                            rp_cfg["y_formatter"] = {
                                "Degree": {
                                    "dms": bool(geo.get("dms", False)),
                                    "is_lon": False,
                                }
                            }
                            dirty = True
                        # When a Cartesian panel attached to a GeoAxes has its own series data,
                        # unshare its y-axis in the render spec so it shows its own lat range
                        # and right-side latitude tick labels (matching UltraPlot).
                        if rp_ax.get("series") and rp.get("share", True):
                            rp["share"] = False
                            dirty = True
                        if (
                            len(axes_specs) > 1
                            and sx_lvl >= 3
                            and aid not in bottom_ids
                        ):
                            if rp_cfg.get("x_formatter") is None:
                                rp_cfg["x_formatter"] = "Null"
                                dirty = True
                    right_on = False

                if has_raw_geo_lbls or (
                    len(axes_specs) > 1
                    and is_rectilinear
                    and (sx_lvl >= 3 or sy_lvl >= 3)
                ):
                    want_lon = bool(top_on or bot_on)
                    want_lat = bool(left_on or right_on)
                    want_any = bool(want_lon or want_lat)
                    if geo.get("show_lon_labels") != want_lon:
                        geo["show_lon_labels"] = want_lon
                        dirty = True
                    if geo.get("show_lat_labels") != want_lat:
                        geo["show_lat_labels"] = want_lat
                        dirty = True
                    if geo.get("show_labels") != want_any:
                        geo["show_labels"] = want_any
                        dirty = True

        # 4. Top/right tick-label sharing masks & share=1..4 interior xlabel/ylabel suppression
        if len(axes_specs) > 1:
            # 4a. Top x-tick-label sharing: keep limits shared (level 2) & mask non-top axes
            top_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("x_tick_loc") == "Top"
            ]
            if sx_lvl >= 3 and len(top_tick_axes) == len(axes_specs):
                if grid.get("share_x_level") != 2:
                    grid["share_x_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in top_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("x_formatter") is None:
                            cfg["x_formatter"] = "Null"
                            dirty = True

            # 4b. Right y-tick-label sharing: keep limits shared (level 2) & mask non-right axes
            right_tick_axes = [
                a
                for a in axes_specs
                if (a.get("config") or {}).get("y_tick_loc") == "Right"
            ]
            if sy_lvl >= 3 and len(right_tick_axes) == len(axes_specs):
                if grid.get("share_y_level") != 2:
                    grid["share_y_level"] = 2
                    dirty = True
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in right_ids:
                        cfg = ax_spec.setdefault("config", {})
                        if cfg.get("y_formatter") is None:
                            cfg["y_formatter"] = "Null"
                            dirty = True

            # 4c. Interior xlabel / ylabel suppression for share >= 1 (levels 1..4)
            span_x = bool(grid.get("span_x", True))
            span_y = bool(grid.get("span_y", True))

            if sx_lvl >= 1:
                propagated_x_targets: set[int] = set()
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid in bottom_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    xl = cfg.get("xlabel")
                    if xl is not None and str(xl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_bid: int | None = None
                        best_row = -1
                        for bid in bottom_ids:
                            br, bc, brs, bcs = cell_by_id.get(bid, (0, 0, 1, 1))
                            if bc < c + cs and bc + bcs > c and br > best_row:
                                best_row = br
                                best_bid = bid
                        bspec = (
                            spec_by_id.get(best_bid) if best_bid is not None else None
                        )
                        b_xl = (
                            (bspec.get("config") or {}).get("xlabel")
                            if bspec is not None
                            else None
                        )
                        if b_xl is None or not str(b_xl).strip():
                            continue
                        if (
                            not span_x
                            and best_bid is not None
                            and best_bid not in propagated_x_targets
                        ):
                            propagated_x_targets.add(best_bid)
                            if bspec is not None:
                                bcfg = bspec.setdefault("config", {})
                                if bcfg.get("xlabel") != xl:
                                    bcfg["xlabel"] = xl
                                    dirty = True
                            bobj = ax_by_id.get(best_bid)
                            if bobj is not None:
                                bobj._format_meta["xlabel"] = str(xl)
                                bobj._xlabel_visible = True
                        cfg["xlabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._xlabel_visible = False
                        dirty = True

            if sy_lvl >= 1:
                propagated_y_targets: set[int] = set()
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid in left_ids:
                        continue
                    cfg = ax_spec.get("config") or {}
                    yl = cfg.get("ylabel")
                    if yl is not None and str(yl).strip():
                        r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        best_lid: int | None = None
                        best_col = 10**9
                        for lid in left_ids:
                            lr, lc, lrs, lcs = cell_by_id.get(lid, (0, 0, 1, 1))
                            if lr < r + rs and lr + lrs > r and lc < best_col:
                                best_col = lc
                                best_lid = lid
                        lspec = (
                            spec_by_id.get(best_lid) if best_lid is not None else None
                        )
                        l_yl = (
                            (lspec.get("config") or {}).get("ylabel")
                            if lspec is not None
                            else None
                        )
                        if l_yl is None or not str(l_yl).strip():
                            continue
                        if (
                            not span_y
                            and best_lid is not None
                            and best_lid not in propagated_y_targets
                        ):
                            propagated_y_targets.add(best_lid)
                            if lspec is not None:
                                lcfg = lspec.setdefault("config", {})
                                if lcfg.get("ylabel") != yl:
                                    lcfg["ylabel"] = yl
                                    dirty = True
                            lobj = ax_by_id.get(best_lid)
                            if lobj is not None:
                                lobj._format_meta["ylabel"] = str(yl)
                                lobj._ylabel_visible = True
                        cfg["ylabel"] = None
                        ax_obj = ax_by_id.get(aid)
                        if ax_obj is not None:
                            ax_obj._ylabel_visible = False
                        dirty = True

            # 4d. Mosaic heterogeneous-rowspan ylabel preservation:
            # Rust's `detect_span_labels` suppresses `ylabel` whenever ANY overlapping-row
            # axes exists to the left (even with a different rowspan, e.g. `[[2,1,4],[2,3,5]]`).
            # When `span_y=False` and `sy_lvl >= 1`, apply exact `(row, rowspan)` y-sharing
            # in Python and disable Rust's overlapping-row ylabel cull so border axes like
            # `A.` and `C.` keep their aligned ylabels.
            if (
                self._grid is not None
                and self._grid._is_mosaic
                and not span_y
                and sy_lvl >= 1
            ):
                needs_rowspan_y_preserve = False
                for ax_spec in axes_specs:
                    aid = int(ax_spec.get("id", -1))
                    if aid not in left_ids:
                        continue
                    yl = (ax_spec.get("config") or {}).get("ylabel")
                    if not (isinstance(yl, str) and yl.strip()):
                        continue
                    r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                    for other in axes_specs:
                        oid = int(other.get("id", -1))
                        if oid == aid:
                            continue
                        or_, oc, ors, ocs = cell_by_id.get(oid, (0, 0, 1, 1))
                        oyl = (other.get("config") or {}).get("ylabel")
                        if (
                            isinstance(oyl, str)
                            and oyl.strip()
                            and oc + ocs <= c
                            and or_ < r + rs
                            and or_ + ors > r
                            and not (or_ == r and ors == rs)
                        ):
                            needs_rowspan_y_preserve = True
                            break
                    if needs_rowspan_y_preserve:
                        break

                if needs_rowspan_y_preserve:
                    by_row_span: dict[
                        tuple[int, int], list[tuple[int, dict[str, Any]]]
                    ] = {}
                    for ax_spec in axes_specs:
                        if ax_spec.get("projection") != "Cartesian2D":
                            continue
                        aid = int(ax_spec.get("id", -1))
                        r, c, rs, _cs = cell_by_id.get(aid, (0, 0, 1, 1))
                        by_row_span.setdefault((r, rs), []).append((c, ax_spec))
                    for group in by_row_span.values():
                        if len(group) < 2:
                            continue
                        group.sort(key=lambda t: t[0])
                        shared_ylim = None
                        for _c, g_ax in group:
                            glim = (g_ax.get("config") or {}).get("ylim")
                            if glim is not None:
                                shared_ylim = glim
                                break
                        for g_idx, (_c, g_ax) in enumerate(group):
                            gcfg = g_ax.setdefault("config", {})
                            if (
                                sy_lvl >= 2
                                and shared_ylim is not None
                                and gcfg.get("ylim") is None
                            ):
                                gcfg["ylim"] = shared_ylim
                                dirty = True
                            if g_idx > 0:
                                if gcfg.get("ylabel") is not None:
                                    gcfg["ylabel"] = None
                                    dirty = True
                                if sy_lvl >= 3 and gcfg.get("y_formatter") is None:
                                    gcfg["y_formatter"] = "Null"
                                    dirty = True
                    grid["share_y_level"] = 0
                    grid["share_y"] = "None"
                    sy_lvl = 0
                    dirty = True

        # 5. Unshared Left/Bottom panel clearance for host `ylabel` / `xlabel`
        # Rust's `compute_panel_gap_pt` reserves `ytick_space` / `xtick_space` for unshared
        # panels but omits `ylabel_space` / `xlabel_space`, causing host axis labels to collide
        # with unshared left/bottom panels (`test_panels_without_sharing_1`, `test_align_labels`).
        for ax_spec in axes_specs:
            panels = ax_spec.get("panels")
            if not isinstance(panels, list) or not panels:
                continue
            aid = int(ax_spec.get("id", -1))
            cfg = ax_spec.get("config") or {}
            has_ylabel = isinstance(cfg.get("ylabel"), str) and bool(
                cfg["ylabel"].strip()
            )
            keeps_ylabel = has_ylabel and (
                len(axes_specs) == 1 or sy_lvl == 0 or aid in left_ids
            )
            has_xlabel = isinstance(cfg.get("xlabel"), str) and bool(
                cfg["xlabel"].strip()
            )
            keeps_xlabel = has_xlabel and (
                len(axes_specs) == 1 or sx_lvl == 0 or aid in bottom_ids
            )
            for panel in panels:
                if not isinstance(panel, dict) or panel.get("share", True):
                    continue
                cur_pad = float(panel.get("pad_pt", 0.0))
                if cur_pad <= 0.0:
                    continue
                if (
                    panel.get("side") == "Left"
                    and keeps_ylabel
                    and cfg.get("y_tick_loc") != "Right"
                ):
                    min_gap = 38.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True
                elif (
                    panel.get("side") == "Bottom"
                    and keeps_xlabel
                    and cfg.get("x_tick_loc") != "Top"
                ):
                    min_gap = 34.0
                    if cur_pad < min_gap:
                        panel["pad_pt"] = min_gap
                        dirty = True

        # 6. Overhanging inset margin expansion (`test_auto_legend` inset at `(-0.2, 0.8, 0.5, 0.5)`)
        ref_w_pt = float(grid.get("ref_width_in", 2.7)) * 72.0
        ref_ar = max(1e-3, float(grid.get("ref_aspect", 1.0)))
        ref_h_pt = ref_w_pt / ref_ar
        wrs_g = grid.get("width_ratios") or [1.0] * max(1, self._ncols)
        hrs_g = grid.get("height_ratios") or [1.0] * max(1, self._nrows)
        req_left = float(
            grid.get("left_pad_pt")
            if grid.get("left_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_right = float(
            grid.get("right_pad_pt")
            if grid.get("right_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_top = float(
            grid.get("top_pad_pt")
            if grid.get("top_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        req_bottom = float(
            grid.get("bottom_pad_pt")
            if grid.get("bottom_pad_pt") is not None
            else grid.get("outer_pad_pt", 4.5)
        )
        orig_pads = (req_left, req_right, req_top, req_bottom)
        for ax_spec in axes_specs:
            insets = ax_spec.get("insets")
            if not isinstance(insets, list) or not insets:
                continue
            aid = int(ax_spec.get("id", -1))
            r, c, rs, cs = cell_by_id.get(aid, (0, 0, 1, 1))
            host_w_pt = ref_w_pt * (
                sum(float(wrs_g[cc]) for cc in range(c, min(len(wrs_g), c + cs))) or 1.0
            )
            host_h_pt = ref_h_pt * (
                sum(float(hrs_g[rr]) for rr in range(r, min(len(hrs_g), r + rs))) or 1.0
            )
            for ins in insets:
                bf = ins.get("bounds_frac") if isinstance(ins, dict) else None
                if not (isinstance(bf, (list, tuple)) and len(bf) == 4):
                    continue
                bx, by, bw, bh = (float(v) for v in bf)
                if bx < 0.0 and (aid in left_ids or len(axes_specs) == 1):
                    # Subtract ~18 pt already reserved by host's left ytick gutter, add ~24 pt for inset's own yticks
                    need_l = (-bx) * host_w_pt + 14.0
                    req_left = max(req_left, need_l)
                if bx + bw > 1.0 and (aid in right_ids or len(axes_specs) == 1):
                    need_r = (bx + bw - 1.0) * host_w_pt + 8.0
                    req_right = max(req_right, need_r)
                if by + bh > 1.0 and (aid in top_ids or len(axes_specs) == 1):
                    need_t = (by + bh - 1.0) * host_h_pt + 8.0
                    req_top = max(req_top, need_t)
                if by < 0.0 and (aid in bottom_ids or len(axes_specs) == 1):
                    need_b = (-by) * host_h_pt + 14.0
                    req_bottom = max(req_bottom, need_b)
        if (req_left, req_right, req_top, req_bottom) != orig_pads:
            if req_left > orig_pads[0]:
                grid["left_pad_pt"] = req_left
            if req_right > orig_pads[1]:
                grid["right_pad_pt"] = req_right
            if req_top > orig_pads[2]:
                grid["top_pad_pt"] = req_top
            if req_bottom > orig_pads[3]:
                grid["bottom_pad_pt"] = req_bottom
            dirty = True

        if dirty:
            self._handle.restore_from_json(json.dumps(spec_doc))

        # 7. Refresh custom styled arrows in place without rebuilding the native handle
        if getattr(self, "_custom_arrow_axes", None) or any(
            getattr(a, "_custom_arrows", None) for a in self._axes
        ):
            from .annotate_helpers import sync_custom_arrows_in_spec

            arrow_spec_doc = json.loads(self._handle.to_json())
            if sync_custom_arrows_in_spec(self, arrow_spec_doc):
                self._handle.restore_from_json(json.dumps(arrow_spec_doc))

        # 8. Refresh live FancyArrowPatch geometry in place (handles resize, late limits,
        # log/symlog scales, inverted axes, and exact arc-length shrinkA/shrinkB)
        if getattr(self, "_fancy_arrow_axes", None) or any(
            getattr(a, "_fancy_arrows", None) for a in self._axes
        ):
            from .patches import sync_fancy_arrows_in_spec

            fa_spec_doc = json.loads(self._handle.to_json())
            if sync_fancy_arrows_in_spec(self, fa_spec_doc):
                self._handle.restore_from_json(json.dumps(fa_spec_doc))

    def _collect_live_datashade_colormaps(self) -> list[str]:
        """Return `__datashade_*` colormap names referenced by queued guides and live datashade layer inputs."""
        keep: list[str] = []
        for (guide_kind, _target_key, _loc), slot in self._guide_queue.items():
            if guide_kind == "colorbar":
                cm = slot.get("kw", {}).get("colormap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        for slot in self._pending_1d_colorbars.values():
            cm = slot.get("kw", {}).get("colormap")
            if isinstance(cm, str) and cm.strip().lower().startswith("__datashade_"):
                keep.append(cm)
        for ax in self._datashade_axes.values():
            for layer in getattr(ax, "_datashade_layers", ()):
                cm = layer.get("cmap")
                if isinstance(cm, str) and cm.strip().lower().startswith(
                    "__datashade_"
                ):
                    keep.append(cm)
        return keep

    def _flush_guide_queue(self) -> None:
        if self._guide_queue:
            pending = list(self._guide_queue.items())
            for qkey, slot in pending:
                guide_kind, target_key, _ = qkey
                if guide_kind == "legend":
                    self._flush_legend_slot(target_key, slot)
                elif guide_kind == "colorbar":
                    cb_id = self._emit_colorbar_from_kw(target_key, slot["kw"])
                    for p in slot.get("proxies", ()):
                        p._bind_id(cb_id)
                self._guide_queue.pop(qkey, None)
        if self._pending_1d_colorbars:
            pending_1d = list(self._pending_1d_colorbars.items())
            for pkey, slot in pending_1d:
                target_key, _ = pkey
                self._flush_1d_colorbar_slot(target_key, slot)
                self._pending_1d_colorbars.pop(pkey, None)
        self._sync_spec_for_render()
        # For spanning mosaic reference subplots with explicit `refwidth`, solve figure
        # dimensions automatically so the spanning ref subplot preserves exact `refaspect`
        # (compensating for inter-row/inter-column spacing inside the spanned cell).
        if (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and self._grid is not None
            and self._grid._is_mosaic
            and 1 <= self._refnum <= len(self._axes)
        ):
            ref_ax = self._axes[self._refnum - 1]
            r, c, rs, cs = self._cell_map_by_id().get(ref_ax._id, (0, 0, 1, 1))
            if rs > 1 or cs > 1:
                self._solve_ref_target_size()

    def _solve_ref_target_size(self) -> None:
        """Iteratively solve figure `(w, h)` so the reference subplot hits `(_refwidth_target, _refheight_target)`."""
        if not (
            self._refwidth_target is not None
            and self._refwidth_target > 0.0
            and 1 <= self._refnum <= len(self._axes)
        ):
            return
        ref_id = self._axes[self._refnum - 1]._id
        target_w = float(self._refwidth_target)
        target_h = (
            float(self._refheight_target)
            if self._refheight_target is not None and self._refheight_target > 0.0
            else (target_w / max(float(self._refaspect_target), 1e-6))
        )

        def _measure() -> tuple[float, float, float, float] | None:
            layout = json.loads(self._handle.layout_json())
            fw = float(layout.get("figure_width_pt", 0.0)) / 72.0
            fh = float(layout.get("figure_height_pt", 0.0)) / 72.0
            for ax_item in layout.get("axes", ()):
                if ax_item.get("axes_id") == ref_id:
                    pb = ax_item.get("plot_box")
                    if isinstance(pb, dict) and fw > 0.0 and fh > 0.0:
                        return (
                            fw,
                            fh,
                            float(pb.get("width", 0.0)) / 72.0,
                            float(pb.get("height", 0.0)) / 72.0,
                        )
            return None

        m0 = _measure()
        if m0 is None:
            return
        fw0, fh0, rw0, rh0 = m0
        need_w = rw0 > 1e-6 and abs(target_w - rw0) > 1e-4 * target_w
        need_h = rh0 > 1e-6 and abs(target_h - rh0) > 1e-4 * target_h
        if not (need_w or need_h):
            return
        fw1 = max(0.5, fw0 * (target_w / rw0)) if need_w else fw0
        fh1 = max(0.5, fh0 * (target_h / rh0)) if need_h else fh0
        self._handle.set_size_in(fw1, fh1)
        prev_fw, prev_fh, prev_rw, prev_rh = fw0, fh0, rw0, rh0
        for _ in range(12):
            m1 = _measure()
            if m1 is None:
                break
            cur_fw, cur_fh, rw1, rh1 = m1
            w_ok = abs(target_w - rw1) <= 1e-4 * target_w
            h_ok = abs(target_h - rh1) <= 1e-4 * target_h
            if w_ok and h_ok:
                break
            if w_ok:
                next_fw = cur_fw
            else:
                dw = rw1 - prev_rw
                if abs(dw) > 1e-7 and abs(cur_fw - prev_fw) > 1e-7:
                    next_fw = cur_fw + (target_w - rw1) * ((cur_fw - prev_fw) / dw)
                else:
                    next_fw = cur_fw + (target_w - rw1)
            if h_ok:
                next_fh = cur_fh
            else:
                dh = rh1 - prev_rh
                if abs(dh) > 1e-7 and abs(cur_fh - prev_fh) > 1e-7:
                    next_fh = cur_fh + (target_h - rh1) * ((cur_fh - prev_fh) / dh)
                else:
                    next_fh = cur_fh + (target_h - rh1)
            next_fw = max(0.5, min(200.0, next_fw))
            next_fh = max(0.5, min(200.0, next_fh))
            prev_fw, prev_fh, prev_rw, prev_rh = cur_fw, cur_fh, rw1, rh1
            self._handle.set_size_in(next_fw, next_fh)

    def colorbar(
        self,
        mappable: Mappable | str | Any | None = None,
        cax: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        cmap: Any = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: Any = None,
        ticklabels: Sequence[str] | None = None,
        width: float | str | None = None,
        pad: float | str | None = None,
        extend: str | None = None,
        length: float | str | None = None,
        shrink: float | str | None = None,
        length_frac: float | None = None,
        draw_edges: bool | None = None,
        drawedges: bool | None = None,
        reverse: bool | None = None,
        tick_loc: str | None = None,
        tickloc: str | None = None,
        ticklen: float | str | None = None,
        tickdir: str | None = None,
        minorticks: bool | None = None,
        labelloc: str | None = None,
        labelsize: float | str | None = None,
        ticklabelsize: float | str | None = None,
        labelweight: str | None = None,
        labelrotation: float | None = None,
        extendsize: float | str | None = None,
        extendfrac: float | None = None,
        extendrect: bool | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        framealpha: float | None = None,
        discrete: bool | None = None,
        levels: Any = None,
        norm: Any = None,
        locator: Any = None,
        formatter: Any = None,
        format: Any = None,
        align: str | None = None,
        queue: bool = False,
        **extra_cb_kw: Any,
    ) -> Any:
        """Add a figure-level, spanning, or inset colorbar (auto-discrete for ``contourf``).

        Parameters
        ----------
        mappable : Mappable, str, or sequence, optional
            Color-mapped artist returned by ``imshow``/``pcolormesh``/``contourf``/``scatter``,
            or a colormap name.
        loc : str, default "r"
            Placement side (``"r"``, ``"l"``, ``"t"``, ``"b"``) or inset corner (``"ur"``, …).
        label : str, optional
            Colorbar axis label.
        span, row, col : int or tuple, optional
            Grid rows or columns that the outer colorbar spans.
        extend : {"neither", "min", "max", "both"}, optional
            Draw pointed out-of-range end caps.

        Returns
        -------
        Figure or Any
            This figure (or colorbar proxy when ``cax``/proxy attributes are accessed).

        Example
        -------
        >>> m = ax.pcolormesh(z, cmap="viridis")
        >>> fig.colorbar(m, loc="r", label="Temperature (K)")
        """
        if "orientation" in extra_cb_kw and side is None and loc == "r":
            ori = str(extra_cb_kw.pop("orientation")).strip().lower()
            if ori.startswith("h"):
                loc = "b"
        if extend is not None and str(extend).strip().lower() not in _VALID_EXTEND:
            raise ValueError(
                f"colorbar extend must be one of {sorted(_VALID_EXTEND)}, got {extend!r}"
            )
        artist_discrete_colors: list[str] | None = None
        artist_discrete_labels: list[str | None] | None = None
        if isinstance(mappable, str) or hasattr(mappable, "to_plotato_name"):
            if cmap is None:
                cmap = mappable
            mappable = None
        elif isinstance(mappable, (list, tuple)):
            if len(mappable) == 0:
                mappable = None
            elif all(
                isinstance(v, str)
                or (
                    isinstance(v, (tuple, list))
                    and len(v) in (3, 4)
                    and all(
                        isinstance(x, (int, float, np.number))
                        and not isinstance(x, bool)
                        for x in v
                    )
                )
                for v in mappable
            ):
                if cmap is None:
                    artist_discrete_colors = [
                        v if isinstance(v, str) else to_hex(v, keep_alpha=True)
                        for v in mappable
                    ]
                mappable = None
            else:
                first_m = next((v for v in mappable if isinstance(v, Mappable)), None)
                if first_m is not None:
                    mappable = first_m
                else:
                    cache: dict[str, Any] = {}
                    cols: list[str] = []
                    lbls: list[str | None] = []
                    for item in mappable:
                        ent = _handle_to_entry_dict(item, figure_spec_cache=cache)
                        c = ent.get("color")
                        if c is not None:
                            cols.append(str(c))
                            lbls.append(ent.get("label"))
                    if cols and cmap is None:
                        artist_discrete_colors = cols
                        artist_discrete_labels = lbls
                    mappable = None
        if mappable is not None and not isinstance(mappable, Mappable):
            if isinstance(mappable, _ArtistHandle):
                ent = _handle_to_entry_dict(mappable)
                if ent.get("color") is not None and cmap is None:
                    artist_discrete_colors = [str(ent["color"])]
                    artist_discrete_labels = [ent.get("label")]
                mappable = None
            else:
                # Matplotlib ScalarMappable (e.g., from Seaborn `sns.heatmap`)
                if cmap is None and hasattr(mappable, "get_cmap"):
                    try:
                        cmap = mappable.get_cmap()
                    except Exception:
                        pass
                if (vmin is None or vmax is None) and hasattr(mappable, "get_clim"):
                    try:
                        c0_v, c1_v = mappable.get_clim()
                        if vmin is None and c0_v is not None:
                            vmin = float(c0_v)
                        if vmax is None and c1_v is not None:
                            vmax = float(c1_v)
                    except Exception:
                        pass
                mappable = None
        if mappable is None and artist_discrete_colors is None:
            for a in self._axes:
                if a._last_mappable is not None:
                    mappable = a._last_mappable
                    break
        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=True,
        )
        cmap_obj: Colormap | None = None
        if artist_discrete_colors is not None:
            resolved_cmap = self._register_discrete_colors_cmap(artist_discrete_colors)
            n_art = len(artist_discrete_colors)
            if norm is None and levels is None:
                norm = {
                    "kind": "boundary",
                    "boundaries": [float(i) - 0.5 for i in range(n_art + 1)],
                }
                if vmin is None:
                    vmin = -0.5
                if vmax is None:
                    vmax = float(n_art) - 0.5
            if (
                ticks is None
                and ticklabels is None
                and formatter is None
                and format is None
                and artist_discrete_labels is not None
                and all(lbl is not None for lbl in artist_discrete_labels)
            ):
                ticks = [float(i) for i in range(n_art)]
                ticklabels = [str(lbl) for lbl in artist_discrete_labels]
        elif isinstance(cmap, Colormap):
            cmap_obj = cmap
        elif isinstance(cmap, (list, tuple)):
            cmap_obj = Colormap(cmap)
        elif isinstance(cmap, str):
            from .colors import _lookup_custom_cmap

            cmap_obj = _lookup_custom_cmap(cmap.strip())

        if artist_discrete_colors is not None:
            pass
        elif cmap_obj is not None:
            resolved_cmap = cmap_obj.to_plotato_name()
            if cmap_obj.is_custom_or_sliced() and resolved_cmap is not None:
                lut = [tuple(entry) for entry in cmap_obj.to_lut(256)]
                self._handle.register_colormap(resolved_cmap, lut)
        else:
            resolved_cmap = (
                resolve_cmap_name(cmap)
                if cmap is not None
                else (
                    mappable.colormap
                    if mappable is not None
                    else (resolve_cmap_name(rc["cmap"]) or "Fire")
                )
            )

        resolved_vmin = (
            float(vmin)
            if vmin is not None
            else (mappable.vmin if mappable is not None else 0.0)
        )
        resolved_vmax = (
            float(vmax)
            if vmax is not None
            else (mappable.vmax if mappable is not None else 1.0)
        )
        eff_side = side if side is not None else loc
        is_inset = str(eff_side).strip().lower() in _INSET_COLORBAR_LOCS
        eff_length = _coerce_colorbar_length(
            length if length is not None else shrink, is_inset=is_inset
        )
        eff_length_frac = (
            float(length_frac)
            if length_frac is not None
            else (eff_length if (not is_inset and eff_length is not None) else None)
        )
        eff_frame = frameon if frameon is not None else frame
        eff_draw_edges = draw_edges if draw_edges is not None else drawedges
        eff_tick_loc = tick_loc if tick_loc is not None else tickloc

        cb_norm: Any = (
            norm.to_plotato_spec()
            if (norm is not None and hasattr(norm, "to_plotato_spec"))
            else norm
        )
        if cb_norm is None:
            if levels is not None:
                if isinstance(levels, (int, np.integer)):
                    edges = np.linspace(
                        resolved_vmin, resolved_vmax, max(2, int(levels)) + 1
                    ).tolist()
                else:
                    edges = [
                        float(v)
                        for v in np.asarray(levels, dtype=np.float64).ravel()
                        if np.isfinite(v)
                    ]
                if len(edges) >= 2:
                    cb_norm = {"kind": "boundary", "boundaries": edges}
            elif discrete is True:
                edges = (
                    mappable.levels
                    if (
                        mappable is not None
                        and mappable.levels is not None
                        and len(mappable.levels) >= 2
                    )
                    else np.linspace(resolved_vmin, resolved_vmax, 11).tolist()
                )
                cb_norm = {"kind": "boundary", "boundaries": edges}
            elif (
                discrete is not False
                and mappable is not None
                and mappable.levels is not None
                and len(mappable.levels) >= 2
            ):
                cb_norm = {"kind": "boundary", "boundaries": mappable.levels}
            elif mappable is not None and mappable.norm is not None:
                cb_norm = (
                    mappable.norm.to_plotato_spec()
                    if hasattr(mappable.norm, "to_plotato_spec")
                    else mappable.norm
                )

        eff_ticks = ticks
        cb_locator: Any = None
        loc_obj: Any = None
        if locator is not None:
            if isinstance(locator, dict):
                cb_locator = locator
            elif isinstance(locator, str) and locator.strip().lower() in (
                "auto",
                "null",
                "none",
                "log",
            ):
                cb_locator = locator.strip().lower()
                from .tickers import Locator as _Locator

                loc_obj = _Locator(cb_locator)
            else:
                from .tickers import BaseLocator as _BaseLocator, Locator as _Locator

                loc_obj = (
                    locator
                    if (
                        isinstance(locator, _BaseLocator)
                        or hasattr(locator, "to_plotato_spec")
                    )
                    else _Locator(locator)
                )
                spec = (
                    loc_obj.to_plotato_spec()
                    if hasattr(loc_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_locator = spec
                elif eff_ticks is None and hasattr(loc_obj, "tick_values"):
                    eff_ticks = [
                        float(v)
                        for v in loc_obj.tick_values(resolved_vmin, resolved_vmax)
                    ]

        eff_formatter = formatter if formatter is not None else format
        cb_formatter: Any = None
        if eff_formatter is None and ticklabels is not None:
            cb_formatter = {"kind": "fixed", "labels": [str(s) for s in ticklabels]}
        elif eff_formatter is not None:
            if isinstance(eff_formatter, dict):
                cb_formatter = eff_formatter
            elif isinstance(eff_formatter, str) and eff_formatter.strip().lower() in (
                "auto",
                "null",
                "none",
                "simple",
                "sci",
                "scientific",
                "sigfig",
                "percent",
                "pct",
                "deg",
                "degree",
                "lon",
                "deglon",
                "lat",
                "deglat",
                "dms",
                "dmslon",
                "dmslat",
            ):
                cb_formatter = eff_formatter.strip().lower()
            else:
                from .tickers import (
                    AutoLocator as _AutoLocator,
                    BaseFormatter as _BaseFormatter,
                    Formatter as _Formatter,
                )

                fmt_obj = (
                    eff_formatter
                    if (
                        isinstance(eff_formatter, _BaseFormatter)
                        or hasattr(eff_formatter, "to_plotato_spec")
                    )
                    else _Formatter(eff_formatter)
                )
                spec = (
                    fmt_obj.to_plotato_spec()
                    if hasattr(fmt_obj, "to_plotato_spec")
                    else None
                )
                if spec is not None:
                    cb_formatter = spec
                else:
                    if eff_ticks is None:
                        fallback_loc = (
                            loc_obj
                            if (loc_obj is not None and hasattr(loc_obj, "tick_values"))
                            else _AutoLocator()
                        )
                        eff_ticks = [
                            float(v)
                            for v in fallback_loc.tick_values(
                                resolved_vmin, resolved_vmax
                            )
                        ]
                    if hasattr(fmt_obj, "format_ticks"):
                        labels = fmt_obj.format_ticks(eff_ticks)
                    else:
                        labels = [str(fmt_obj(v)) for v in eff_ticks]
                    cb_formatter = {"kind": "fixed", "labels": labels}

        cb_extra_kw: dict[str, Any] = {}
        if cb_locator is not None:
            cb_extra_kw["locator"] = cb_locator
        if cb_formatter is not None:
            cb_extra_kw["formatter"] = cb_formatter

        eff_extend = (
            extend
            if extend is not None
            else (getattr(mappable, "extend", None) if mappable is not None else None)
        )
        eff_label = (
            label
            if label is not None
            else (
                getattr(mappable, "cbar_label", None) if mappable is not None else None
            )
        )
        cb_kw: dict[str, Any] = {
            "side": eff_side,
            "colormap": resolved_cmap,
            "vmin": resolved_vmin,
            "vmax": resolved_vmax,
            "label": eff_label,
            "ticks": eff_ticks,
            "width_pt": _coerce_colorbar_width_pt(width),
            "pad_pt": _coerce_unit_pt(pad),
            "extend": str(eff_extend).strip().lower()
            if eff_extend is not None
            else None,
            "length": eff_length,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "framealpha": float(framealpha) if framealpha is not None else None,
            "norm": cb_norm,
            "length_frac": eff_length_frac,
            "draw_edges": bool(eff_draw_edges) if eff_draw_edges is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "tick_loc": str(eff_tick_loc) if eff_tick_loc is not None else None,
            "tick_len_pt": _coerce_unit_pt(ticklen),
            "tick_dir": str(tickdir) if tickdir is not None else None,
            "minor_ticks": bool(minorticks) if minorticks is not None else None,
            "label_loc": str(labelloc) if labelloc is not None else None,
            "label_size": _coerce_fontsize_pt(labelsize),
            "tick_label_size": _coerce_fontsize_pt(ticklabelsize),
            "label_weight": str(labelweight) if labelweight is not None else None,
            "label_rotation": float(labelrotation)
            if labelrotation is not None
            else None,
            "extend_size_pt": _coerce_unit_pt(extendsize)
            if extendsize is not None
            else (float(extendfrac) * 72.0 if extendfrac is not None else None),
            "extend_rect": bool(extendrect) if extendrect is not None else None,
            "align": str(align) if align is not None else None,
            **cb_extra_kw,
        }
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        cb_id, slot_ref = self._handle_colorbar_queue(
            target_key=target_key,
            norm_loc=_normalize_guide_loc(eff_side, "r"),
            queue=bool(queue),
            cb_kw=cb_kw,
            explicit_cmap=(cmap is not None),
            explicit_vmin=(vmin is not None),
            explicit_vmax=(vmax is not None),
        )
        cb_ax = (
            self._axes[axes_id]
            if (axes_id is not None and 0 <= axes_id < len(self._axes))
            else (self._axes[0] if self._axes else None)
        )
        proxy = self._make_colorbar_proxy(cb_id, slot_ref, host_ax=cb_ax, fallback=self)
        if isinstance(mappable, Mappable):
            mappable._bind_colorbar(
                proxy,
                explicit_cmap=(cmap is not None),
                explicit_vmin=(vmin is not None),
                explicit_vmax=(vmax is not None),
                explicit_norm=(norm is not None or levels is not None),
            )
        return proxy

    def legend(
        self,
        *args: Any,
        loc: LegendLoc | str = "b",
        handles: Sequence[Any] | None = None,
        labels: Sequence[Any] | None = None,
        span: Any = None,
        row: Any = None,
        col: Any = None,
        rows: Any = None,
        cols: Any = None,
        ax: Axes | int | Sequence[Axes | int] | AxesGrid | None = None,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frame: bool | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
        axes_ids: Sequence[int] | None = None,
        order: str | None = None,
        center: bool | None = None,
        alphabetize: bool | None = None,
        reverse: bool | None = None,
        facecolor: Any = None,
        edgecolor: Any = None,
        frame_alpha: float | None = None,
        framealpha: float | None = None,
        fancybox: bool | None = None,
        shadow: bool | None = None,
        align: str | None = None,
        columnspacing: float | str | None = None,
        pad: float | str | None = None,
        bbox_to_anchor: tuple[float, float]
        | tuple[float, float, float, float]
        | None = None,
        queue: bool = False,
        **extra_kwargs: Any,
    ) -> Figure:
        """Add a figure-level or spanning legend across one or more subplots.

        Parameters
        ----------
        handles : sequence, optional
            Explicit artist handles or ``LegendEntry`` objects (auto-collected if omitted).
        labels : sequence of str, optional
            Override legend labels matching ``handles``.
        loc : LegendLoc, default "b"
            Outer placement side (``"b"``, ``"t"``, ``"l"``, ``"r"``) or corner.
        ncols : int, optional
            Number of legend columns.
        title : str, optional
            Optional legend header text.

        Returns
        -------
        Figure
            This figure for chaining.

        Example
        -------
        >>> fig, axs = plt.subplots(1, 2)
        >>> axs[0].plot(x, y, label="Model"); fig.legend(loc="b", ncols=2)
        """
        if len(args) == 1:
            if isinstance(args[0], str):
                loc = args[0]
            elif isinstance(args[0], (_ArtistHandle, Mappable, Axes, LegendEntry)):
                handles = [args[0]]
            elif (
                isinstance(args[0], (list, tuple))
                and len(args[0]) > 0
                and not all(isinstance(v, str) for v in args[0])
            ):
                handles = args[0]
            else:
                labels = args[0]
        elif len(args) == 2:
            handles, labels = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(
                f"legend() expected at most 2 positional arguments, got {len(args)}"
            )

        target_kind, axes_id, r0, r1, c0, c1 = self._resolve_guide_target(
            span=span,
            row=row,
            col=col,
            rows=rows,
            cols=cols,
            ax=ax,
            one_based=False,
        )
        cols_val = ncols if ncols is not None else ncol
        eff_frame = frameon if frameon is not None else frame
        eff_alpha = frame_alpha if frame_alpha is not None else framealpha

        entries = _build_legend_entries(handles=handles, labels=labels)
        if entries is not None:
            self._last_legend_entries = entries

        eff_leg_fs = (
            float(fontsize)
            if fontsize is not None
            else float(rc.get("legend.fontsize", rc["font.size"]))
        )
        eff_colspacing: float | None = None
        if columnspacing is not None:
            eff_colspacing = float(
                units(columnspacing, numeric="em", dest="pt", fontsize=eff_leg_fs)
            )
        eff_pad = _coerce_spacing_pt(pad)
        eff_bbox_anchor: tuple[float, float] | None = None
        eff_bbox_anchor_size: tuple[float, float] | None = None
        if bbox_to_anchor is not None:
            if isinstance(bbox_to_anchor, (tuple, list, np.ndarray)):
                arr_ba = list(bbox_to_anchor)
                if len(arr_ba) == 2:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                elif len(arr_ba) == 4:
                    eff_bbox_anchor = (float(arr_ba[0]), float(arr_ba[1]))
                    eff_bbox_anchor_size = (float(arr_ba[2]), float(arr_ba[3]))
                else:
                    raise ValueError(
                        f"bbox_to_anchor must be a 2-tuple or 4-tuple, got length {len(arr_ba)}"
                    )
            else:
                raise TypeError(
                    f"bbox_to_anchor must be a 2-tuple or 4-tuple, got {type(bbox_to_anchor).__name__}"
                )

        leg_kw: dict[str, Any] = {
            "loc": loc,
            "title": title,
            "ncols": cols_val,
            "frameon": bool(eff_frame) if eff_frame is not None else None,
            "fontsize": float(fontsize) if fontsize is not None else None,
            "auto_entries_from_axes_ids": list(axes_ids)
            if axes_ids is not None
            else None,
            "entries": entries,
            "order": str(order) if order is not None else None,
            "center": bool(center) if center is not None else None,
            "alphabetize": bool(alphabetize) if alphabetize is not None else None,
            "reverse": bool(reverse) if reverse is not None else None,
            "facecolor": _coerce_color_arg(facecolor),
            "edgecolor": _coerce_color_arg(edgecolor),
            "frame_alpha": float(eff_alpha) if eff_alpha is not None else None,
            "fancybox": bool(fancybox) if fancybox is not None else None,
            "shadow": bool(shadow) if shadow is not None else None,
            "align": str(align) if align is not None else None,
            "columnspacing": eff_colspacing,
            "pad": eff_pad,
            "bbox_to_anchor": eff_bbox_anchor,
            "bbox_to_anchor_size": eff_bbox_anchor_size,
        }
        target_key = (target_kind, axes_id, r0, r1, c0, c1)
        self._handle_legend_queue(
            target_key=target_key,
            norm_loc=_normalize_guide_loc(loc, "b"),
            queue=bool(queue),
            leg_kw=leg_kw,
            auto_axes_id=axes_id,
        )
        return self

    def entrylegend(self, entries: Any, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning legend from explicit `LegendEntry` items."""
        from . import legends as _legends

        return _legends.entrylegend(self, entries, **kwargs)  # type: ignore[return-value]

    def catlegend(self, labels: Any, colors: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning categorical swatch legend."""
        from . import legends as _legends

        return _legends.catlegend(self, labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def numlegend(self, values: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning numeric-level legend."""
        from . import legends as _legends

        return _legends.numlegend(self, values, **kwargs)  # type: ignore[return-value]

    def sizelegend(self, sizes: Any = None, **kwargs: Any) -> Figure:
        """Add a figure-level or spanning marker-size legend."""
        from . import legends as _legends

        return _legends.sizelegend(self, sizes, **kwargs)  # type: ignore[return-value]

    def geolegend(
        self, entries_or_labels: Any, colors: Any = None, **kwargs: Any
    ) -> Figure:
        """Add a figure-level or spanning geographic / choropleth patch legend."""
        from . import legends as _legends

        return _legends.geolegend(self, entries_or_labels, colors=colors, **kwargs)  # type: ignore[return-value]

    def set_size_inches(self, w: Any, h: float | None = None) -> Figure:
        """Set figure size in inches (`set_size_inches(w, h)` or `set_size_inches((w, h))`)."""
        if h is None and isinstance(w, Sequence) and not isinstance(w, (str, bytes)):
            width_in, height_in = float(w[0]), float(w[1])
        elif h is not None:
            width_in, height_in = float(w), float(h)
        else:
            raise TypeError("set_size_inches() expects (w, h) or a 2-element sequence")
        self._handle.set_size_in(width_in, height_in)
        self._refwidth_target = None
        self._refheight_target = None
        return self

    def apply_journal(
        self,
        name: str,
        *,
        columns: float = 1.0,
        aspect: float | None = None,
    ) -> Figure:
        """Apply a curated publication journal layout preset to this figure in one call.

        Sets the exact physical width (from ``columns``), figure height (from
        ``aspect`` or grid ratio), print resolution (``300`` DPI), and journal
        typography/stroke theme (font family, label/tick/panel sizes, linewidths).

        Parameters
        ----------
        name : str
            Journal preset name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
            ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
        columns : float, default 1.0
            Column span (typically ``1``, ``1.5``, or ``2``).
        aspect : float, optional
            Explicit figure width-to-height ratio (``width / height``).

        Returns
        -------
        Figure
            This figure for chaining.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> fig.apply_journal("nature", columns=2)
        """
        _w_in, _h_in, eff_dpi = self._handle.apply_journal_preset(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
        self._dpi = float(eff_dpi)
        self._refwidth_target = None
        self._refheight_target = None
        self._notify_live_viewer()
        return self

    def clear(self) -> Figure:
        """Clear all axes contents, external overlays, guide queues, and suptitle on this figure."""
        for sub_ax in list(self._datashade_axes.values()):
            if self._axes_id_exists(sub_ax._id):
                sub_ax.cla()
            elif hasattr(sub_ax, "_datashade_layers"):
                sub_ax._datashade_layers.clear()
        for ax in self._axes:
            ax.cla()
        for attr, rec_attr in (
            ("_custom_arrow_axes", "_custom_arrows"),
            ("_fancy_arrow_axes", "_fancy_arrows"),
        ):
            tracked = getattr(self, attr, None)
            if isinstance(tracked, list):
                for a in tracked:
                    if hasattr(a, rec_attr):
                        getattr(a, rec_attr).clear()
                tracked.clear()
        self._external_slots.clear()
        self._guide_queue.clear()
        self._pending_1d_colorbars.clear()
        self._datashade_axes.clear()
        self._handle.prune_datashade_colormaps(keep_colormaps=[])
        self._handle.set_suptitle(None)
        return self

    def add_subplot(self, *args: Any, **kwargs: Any) -> Axes:
        """Retrieve or create a subplot `Axes` using `SubplotSpec`, `(nrows, ncols, index)`, or 3-digit shorthand."""
        from .gridspec import SubplotSpec

        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        map_projection = kwargs.pop("map_projection", None)
        kwargs.pop("basemap", None)
        extent = kwargs.pop("extent", None)
        if map_projection is not None and (
            proj is None or (isinstance(proj, str) and proj.strip().lower() == "geo")
        ):
            proj = map_projection

        fig_only_keys = ("abc", "abcloc", "abc_loc", "suptitle", "figtitle")
        fig_fmt_kw = {k: kwargs.pop(k) for k in fig_only_keys if k in kwargs}

        if len(args) == 1 and isinstance(args[0], SubplotSpec):
            ss = args[0]
            gs = ss.get_gridspec()

            def _get_or_span_grid_axes(root_ss: SubplotSpec) -> Axes:
                root_gs_inner = root_ss.get_gridspec()
                r0, r1, c0, c1 = root_ss.to_grid_span()
                rowspan = r1 - r0
                colspan = c1 - c0
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs_inner)
                if (
                    self._grid is not None
                    and 0 <= r0 < self._nrows
                    and r1 <= self._nrows
                    and 0 <= c0 < self._ncols
                    and c1 <= self._ncols
                ):
                    anchor = self._grid[r0, c0]
                    if rowspan > 1 or colspan > 1:
                        covered_others: list[Axes] = []
                        seen_ids: set[int] = {anchor._id}
                        for rr in range(r0, min(r1, self._nrows)):
                            for cc in range(c0, min(c1, self._ncols)):
                                cell_ax = self._grid._cell_map[rr][cc]
                                if cell_ax is not None and cell_ax._id not in seen_ids:
                                    seen_ids.add(cell_ax._id)
                                    covered_others.append(cell_ax)
                        for other_ax in covered_others:
                            self.delaxes(other_ax)
                        self._handle.set_axes_cell(anchor._id, r0, c0, rowspan, colspan)
                        if self._grid is not None:
                            for rr in range(r0, min(r1, self._nrows)):
                                for cc in range(c0, min(c1, self._ncols)):
                                    self._grid._cell_map[rr][cc] = anchor
                            if self._grid._cells is not None:
                                for i, a_item in enumerate(self._grid._axes):
                                    if a_item._id == anchor._id and i < len(
                                        self._grid._cells
                                    ):
                                        self._grid._cells[i] = (
                                            r0,
                                            c0,
                                            rowspan,
                                            colspan,
                                        )
                            self._grid._grid = []
                            self._grid._is_mosaic = True
                    return anchor
                return self._axes[0]

            parent_ss = getattr(gs, "_parent_subplotspec", None)
            if parent_ss is not None:
                topmost = ss.get_topmost_subplotspec()
                root_gs = topmost.get_gridspec()
                f_l, f_b, f_w, f_h = ss.resolve_nested_fraction()
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs)
                if (
                    self._grid is not None
                    and self._nrows == root_gs.nrows
                    and self._ncols == root_gs.ncols
                ):
                    host_ax = _get_or_span_grid_axes(topmost)
                    if (
                        not getattr(host_ax, "_nested_container_hidden", False)
                        and host_ax._current_series_count() == 0
                    ):
                        host_ax.format(spines="none", xticks=[], yticks=[], grid=False)
                        host_ax._nested_container_hidden = True
                    p_l, p_b, p_w, p_h = topmost.resolve_nested_fraction()
                    rel_l = (f_l - p_l) / p_w if p_w > 0.0 else 0.0
                    rel_b = (f_b - p_b) / p_h if p_h > 0.0 else 0.0
                    rel_w = f_w / p_w if p_w > 0.0 else 1.0
                    rel_h = f_h / p_h if p_h > 0.0 else 1.0
                    ax = host_ax.inset_axes(
                        [rel_l, rel_b, rel_w, rel_h], indicate_zoom=False
                    )
                else:
                    ax = self.add_axes([f_l, f_b, f_w, f_h])
                ax._subplotspec = ss
            else:
                ax = _get_or_span_grid_axes(ss)
                ax._subplotspec = ss
        else:
            if not args:
                nrows, ncols, index = 1, 1, 1
            elif len(args) == 1:
                pos = int(args[0])
                if 100 <= pos <= 999:
                    nrows = pos // 100
                    ncols = (pos // 10) % 10
                    index = pos % 10
                else:
                    nrows, ncols, index = self._nrows, self._ncols, pos
            elif len(args) == 3:
                nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
            else:
                raise TypeError(
                    f"add_subplot() expected 0, 1, or 3 positional args, got {len(args)}"
                )

            if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
                raise ValueError(
                    f"Invalid subplot specification ({nrows}, {ncols}, {index})"
                )

            if (not self._axes) or (
                self._is_fresh_figure and (nrows, ncols) != (self._nrows, self._ncols)
            ):
                self.subplots(nrows, ncols)
                ax = self._axes[index - 1]
            elif (
                nrows == self._nrows
                and ncols == self._ncols
                and index <= len(self._axes)
            ):
                self._is_fresh_figure = False
                ax = self._axes[index - 1]
            elif index == 1 and nrows == 1 and ncols == 1:
                self._is_fresh_figure = False
                ax = self._axes[0]
            else:
                r = (index - 1) // ncols
                c = (index - 1) % ncols
                bounds = [c / ncols, (nrows - 1 - r) / nrows, 1.0 / ncols, 1.0 / nrows]
                ax = self._axes[0].inset_axes(bounds, indicate_zoom=False)

        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if fig_fmt_kw:
            self.format(**fig_fmt_kw)
        if extent is not None and not isinstance(extent, str):
            try:
                if len(extent) == 4:
                    ax.format(
                        lonlim=(extent[0], extent[1]), latlim=(extent[2], extent[3])
                    )
            except Exception:
                pass
        if kwargs:
            ax.format(**kwargs)
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def add_axes(self, rect: Sequence[float], **kwargs: Any) -> Axes:
        """Create an inset/positioned `Axes` at `rect = [x, y, width, height]` in figure fraction."""
        if len(rect) != 4:
            raise ValueError(
                f"add_axes rect must have 4 elements [x, y, w, h], got {len(rect)}"
            )
        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        zoom = kwargs.pop("indicate_zoom", kwargs.pop("zoom", False))
        ax = self._axes[0].inset_axes(list(rect), indicate_zoom=bool(zoom))
        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if kwargs:
            ax.format(**kwargs)
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def tight_layout(self, *args: Any, **kwargs: Any) -> Figure:
        """No-op compatibility method (Plotato's layout solver is already deterministic and overlap-free)."""
        return self

    # ------------------------------------------------------------------
    # Serialization & Export
    # ------------------------------------------------------------------

    def _should_route_typst(self) -> bool:
        if self._handle.get_text_mode() == "typst":
            return True
        if not self._text_mode_explicit and bool(rc.get("text.usetypst", False)):
            return True
        return False

    @contextlib.contextmanager
    def _export_text_mode_context(self, backend: str | None = None) -> Iterator[str]:
        """Resolve the effective export backend and temporarily synchronize `text_mode` /
        `typst_preamble` for the duration of the export, restoring the original spec state
        even on error.

        - When routing to Typst (`eff_b == "typst"`), syncs late `rc["text.usetypst"]` and
          (if non-empty and the figure has no captured/explicit preamble) `rc["text.typst.preamble"]`.
        - When explicitly exporting a `text_mode="typst"` figure through a non-Typst native
          backend (`cpu`, `wgpu`, `svg`, `pdf`, `html`), temporarily aligns `text_mode` to
          `"plain"` so layout, boxes, curved arrows, and glyphs all match the literal string.
        """
        eff_b = self._effective_backend(backend)
        orig_mode: str | None = None
        orig_preamble: str | None = None
        changed_mode = False
        changed_preamble = False
        cur_mode = self._handle.get_text_mode()
        if eff_b == "typst":
            if not self._text_mode_explicit and bool(rc.get("text.usetypst", False)):
                if cur_mode != "typst":
                    orig_mode = cur_mode
                    self._handle.set_text_mode("typst")
                    changed_mode = True
                if not self._typst_preamble_explicit:
                    rc_pre = rc.get("text.typst.preamble", "")
                    rc_pre_clean = (
                        rc_pre if (isinstance(rc_pre, str) and rc_pre.strip()) else None
                    )
                    cur_pre = self._handle.get_typst_preamble()
                    if rc_pre_clean is not None and not cur_pre:
                        orig_preamble = cur_pre
                        self._handle.set_typst_preamble(rc_pre_clean)
                        changed_preamble = True
        elif cur_mode == "typst":
            orig_mode = cur_mode
            self._handle.set_text_mode("plain")
            changed_mode = True
        try:
            yield eff_b
        finally:
            if changed_mode and orig_mode is not None:
                self._handle.set_text_mode(orig_mode)
            if changed_preamble:
                self._handle.set_typst_preamble(orig_preamble)

    @staticmethod
    def _decode_png_bytes_to_rgba(png_bytes: bytes) -> np.ndarray:
        try:
            from PIL import Image

            with Image.open(io.BytesIO(png_bytes)) as img:
                return np.asarray(img.convert("RGBA"), dtype=np.uint8)
        except ImportError:
            from matplotlib import image as _mpimg

            arr = _mpimg.imread(io.BytesIO(png_bytes), format="png")
            if arr.dtype != np.uint8:
                arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
            if arr.ndim == 2:
                rgb = np.repeat(arr[:, :, None], 3, axis=2)
                alpha = np.full(arr.shape + (1,), 255, dtype=np.uint8)
                return np.concatenate([rgb, alpha], axis=2)
            if arr.shape[2] == 3:
                alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
                return np.concatenate([arr, alpha], axis=2)
            return np.ascontiguousarray(arr[:, :, :4], dtype=np.uint8)

    @staticmethod
    def _ensure_typst_cli() -> None:
        explicit_bin = os.environ.get("PLOTATO_TYPST_BIN", "").strip()
        found = shutil.which(explicit_bin) if explicit_bin else shutil.which("typst")
        if found is None:
            raise RuntimeError(
                "Typst CLI (`typst`) not found on PATH. Install Typst from "
                "https://typst.app or via `cargo install typst-cli`. "
                "Note: `fig.to_typst()` works without the `typst` CLI."
            )

    def _effective_backend(self, backend: str | None) -> str:
        if backend is not None:
            return _normalize_backend(backend)
        if self._backend is not None:
            return self._backend
        if self._should_route_typst():
            return "typst"
        return get_backend()

    def to_typst(self) -> str:
        """Render the figure to a self-contained Typst source string."""
        with self._export_text_mode_context(backend="typst"):
            self._flush_guide_queue()
            return self._handle.to_typst()

    def to_svg(self, backend: BackendName | str | None = None) -> str:
        """Render the figure to a vector SVG markup string.

        Parameters
        ----------
        backend : BackendName, optional
            Override the active rendering backend (e.g. ``"svg"`` or ``"typst"``).

        Returns
        -------
        str
            UTF-8 SVG document string.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> svg_text = fig.to_svg()
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            if eff_b == "typst":
                self._ensure_typst_cli()
                svg = self._handle.to_svg_with_backend(backend=eff_b)
            else:
                svg = self._handle.to_svg()
            if self._external_slots:
                from .external import composite_svg

                return composite_svg(
                    svg, self._external_slots, self._handle.layout_json()
                )
            return svg

    def to_pdf(
        self,
        backend: BackendName | str | None = None,
        compress: bool = True,
    ) -> bytes:
        """Render the figure to vector PDF bytes.

        Parameters
        ----------
        backend : BackendName, optional
            Override the active rendering backend (e.g. ``"pdf"`` or ``"typst"``).
        compress : bool, default True
            Whether to Flate-compress PDF content streams. Set ``False`` for faster
            PDF export at the cost of larger output file size.

        Returns
        -------
        bytes
            Raw PDF document bytes.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> pdf_bytes = fig.to_pdf()
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            if self._external_slots:
                from .external import encode_rgba_to_pdf

                pdf_dpi = 300.0
                return encode_rgba_to_pdf(
                    self.to_rgba(dpi=pdf_dpi, fast=False, backend=eff_b), dpi=pdf_dpi
                )
            if eff_b == "typst":
                self._ensure_typst_cli()
                return self._handle.to_pdf_with_backend(
                    backend=eff_b, compress=bool(compress)
                )
            return self._handle.to_pdf(compress=bool(compress))

    def to_rgba(
        self,
        dpi: float | None = None,
        fast: bool | None = None,
        backend: str | None = None,
    ) -> np.ndarray:
        """Render the figure directly to an `(H, W, 4)` `uint8` NumPy RGBA array (bypassing PNG encoding)."""
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            eff_fast = fast
            if eff_fast is None:
                if eff_b == "wgpu-quality":
                    eff_fast = False
                elif eff_b == "wgpu-fast":
                    eff_fast = True
            if eff_b == "typst":
                self._ensure_typst_cli()
                png_bytes = self._handle.to_png_with_backend(dpi=dpi, backend="typst")
                rgba = self._decode_png_bytes_to_rgba(png_bytes)
            elif eff_b == "cpu":
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend="cpu")
            else:
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast)
            if self._external_slots:
                from .external import composite_rgba

                eff_dpi = float(dpi) if dpi is not None else float(self._handle.dpi())
                return composite_rgba(
                    rgba,
                    self._external_slots,
                    self._handle.layout_json(),
                    dpi=eff_dpi,
                )
            return rgba

    def to_png(
        self, dpi: float | None = None, backend: BackendName | str | None = None
    ) -> bytes:
        """Render the figure to PNG bytes using the active or specified backend.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).
        backend : BackendName, optional
            Raster backend (``"wgpu"``, ``"cpu"``, ``"wgpu-quality"``, ``"wgpu-fast"``).

        Returns
        -------
        bytes
            PNG-encoded image bytes.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> png_bytes = fig.to_png(dpi=300)
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            if eff_b in ("svg", "pdf", "html"):
                eff_b = "wgpu-quality"
            if eff_b == "typst":
                self._ensure_typst_cli()
            if self._external_slots:
                from .external import encode_rgba_to_png

                fast_flag = eff_b == "wgpu-fast"
                return encode_rgba_to_png(
                    self.to_rgba(dpi=dpi, fast=fast_flag, backend=eff_b)
                )
            return self._handle.to_png_with_backend(dpi=dpi, backend=eff_b)

    def render(
        self, backend: BackendName | str | None = None, dpi: float | None = None
    ) -> bytes | str:
        """Render the figure using the specified or active global backend."""
        eff_b = self._effective_backend(backend)
        if eff_b == "svg":
            return self.to_svg()
        if eff_b == "pdf":
            return self.to_pdf()
        if eff_b == "html":
            return self.to_html()
        if eff_b == "typst":
            return self.to_typst()
        return self.to_png(dpi=dpi, backend=eff_b)

    def to_html(self) -> str:
        """Render the figure to a standalone interactive HTML document."""
        with self._export_text_mode_context(backend="html"):
            self._flush_guide_queue()
            html = self._handle.to_html()
            if self._external_slots:
                from .external import composite_html

                return composite_html(
                    html, self._external_slots, self._handle.layout_json()
                )
            return html

    def to_embed_html(
        self,
        include_js: bool = True,
        facecolor: str | None = None,
        linked_brush: bool = False,
    ) -> str:
        """Render the figure to a self-contained, collision-free embeddable HTML fragment.

        Designed for direct embedding into Quarto, MkDocs, Hugo, Jupyter, and blog posts
        without CSS/JS ID collisions across multiple figures on the same page.

        Parameters
        ----------
        include_js : bool, default True
            When ``True``, inline the interactive JS runtime inside the fragment.
            Set ``False`` on multi-figure pages and emit ``plotato.embed_html_script_tag()``
            once to share the runtime across all figures.
        facecolor : str or color, optional
            Override the HTML embed stage background color (use ``"none"`` or
            ``"transparent"`` for a transparent container background).
        linked_brush : bool, default False
            When ``True``, enable linked cross-panel brushing by default so box-select
            and freehand lasso selections in one subplot highlight matching point
            indices across all matching-length series in other subplots.

        Returns
        -------
        str
            Embeddable HTML ``<div>`` snippet with scoped CSS and interactive hover/zoom.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> html_fragment = fig.to_embed_html()
        """
        with self._export_text_mode_context(backend="html"):
            self._flush_guide_queue()
            eff_fc = _coerce_color_arg(facecolor) if facecolor is not None else None
            html = self._handle.to_embed_html(
                include_js=bool(include_js),
                facecolor=eff_fc,
                linked_brush=bool(linked_brush),
            )
            if self._external_slots:
                from .external import composite_html

                return composite_html(
                    html, self._external_slots, self._handle.layout_json()
                )
            return html

    def to_widget(
        self,
        *,
        width: int | float | str | None = None,
        height: int | float | str | None = None,
        dpi: float = 144,
        interactive: bool = True,
        linked_brush: bool = False,
    ) -> Any:
        """Wrap this figure in a bidirectional Jupyter `PlotatoWidget` (`anywidget`).

        Requires `anywidget` and `traitlets` (`pip install anywidget`). Supports
        live callbacks (`on_select`, `on_selection`, `on_zoom`, `on_click`,
        `on_camera_change`), in-place re-rendering via `widget.update(fig)`,
        and atomic incremental updates via `widget.patch_spec(patch)` /
        `widget.update_series(...)`.
        """
        from .widget import PlotatoWidget

        return PlotatoWidget(
            self,
            width=width,
            height=height,
            dpi=dpi,
            interactive=interactive,
            linked_brush=linked_brush,
        )

    @property
    def schema_version(self) -> int:
        """Return the ``FigureSpec`` JSON schema version for this figure."""
        return int(self._handle.schema_version)

    def to_json(self) -> str:
        """Serialize the figure specification to JSON."""
        self._flush_guide_queue()
        return self._handle.to_json()

    def apply_patch(
        self,
        patch: str | Sequence[Mapping[str, Any]],
    ) -> Figure:
        """Atomically apply an RFC 6902 JSON Patch in place to this figure.

        Every patch operation (``add``, ``remove``, ``replace``, ``move``, ``copy``,
        ``test``) is validated on a detached snapshot (including deferred guide
        flushing, ``FigureSpec`` schema/invariants, and live ``Axes`` ID
        preservation across main axes, twins, panels, and insets) before mutating
        the live figure or flushing queued guides. On any failure, the figure and
        its guide queue are left completely untouched and ``ValueError`` is raised.

        Parameters
        ----------
        patch : str or list of dict
            RFC 6902 JSON Patch array as a JSON string or Python sequence of op dicts.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if isinstance(patch, str):
            patch_json = patch
        elif isinstance(patch, Sequence) and not isinstance(patch, (bytes, bytearray)):
            patch_json = json.dumps(list(patch))
        else:
            raise TypeError(
                f"patch must be a JSON string or sequence of op dicts, got {type(patch).__name__}"
            )

        # Dry-run on a detached flushed snapshot before mutating _guide_queue or _handle.
        before_ids = set(self._handle.all_axes_ids())
        snapshot = self._snapshot_flushed_handle()
        snapshot.apply_patch(patch_json)

        after_ids = set(snapshot.all_axes_ids())
        if not before_ids.issubset(after_ids):
            missing_ids = sorted(before_ids - after_ids)
            raise ValueError(
                f"apply_patch cannot remove or renumber live Axes IDs {missing_ids}; "
                "use Figure.from_json() to construct a figure with a different axes topology"
            )

        # Dry-run passed: commit atomically to the live figure.
        self._flush_guide_queue()
        self._handle.apply_patch(patch_json)
        return self

    def update_series(
        self,
        axes_idx: int | Axes,
        series_idx: int,
        *,
        x: Any | None = None,
        y: Any | None = None,
        z: Any | None = None,
    ) -> Figure:
        """Update series data arrays in place in Rust with zero JSON round-trips.

        Designed for ultra-low-latency 60 FPS interactive slider and streaming
        callbacks. Validates ownership, finite numeric inputs, and matching array
        lengths atomically before mutating.

        Parameters
        ----------
        axes_idx : int or Axes
            Target subplot index (0-based flat index, explicit axes ID, or ``Axes`` instance
            belonging to this figure).
        series_idx : int
            0-based index of the series on the target axes.
        x, y, z : array-like, optional
            Replacement 1D (or 2D for image/surface ``z``) finite numeric arrays.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if isinstance(axes_idx, Axes):
            if getattr(axes_idx, "_figure", None) is not self:
                raise ValueError(
                    "Axes passed to Figure.update_series does not belong to this Figure"
                )
            resolved_ax_id = int(axes_idx._id)
        else:
            if isinstance(axes_idx, bool):
                raise TypeError("axes_idx must be an int or Axes, not bool")
            idx_int = int(axes_idx)
            if idx_int < 0:
                raise ValueError(f"axes_idx must be non-negative, got {idx_int}")
            if idx_int < len(self._axes):
                resolved_ax_id = int(self._axes[idx_int]._id)
            else:
                resolved_ax_id = idx_int
        if isinstance(series_idx, bool):
            raise TypeError("series_idx must be an int, not bool")
        s_idx = int(series_idx)
        if s_idx < 0:
            raise IndexError(f"series_idx must be non-negative, got {s_idx}")
        self._handle.patch_series_data(
            resolved_ax_id,
            s_idx,
            x=x,
            y=y,
            z=z,
        )
        return self

    def layout_json(self) -> str:
        """Solve and serialize the figure layout geometry to JSON."""
        self._flush_guide_queue()
        return self._handle.layout_json()

    def _snapshot_flushed_handle(self) -> FigureHandle:
        """Return a detached `FigureHandle` with deferred guides flushed WITHOUT mutating `self`."""
        all_axes: list[Axes] = []
        seen: set[int] = set()

        def _visit(ax_obj: Any) -> None:
            if ax_obj is None or id(ax_obj) in seen:
                return
            seen.add(id(ax_obj))
            all_axes.append(ax_obj)
            pdict = getattr(ax_obj, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    for pax in plist:
                        _visit(pax)
            for child_attr in (
                "_insets",
                "_panels",
                "_twins",
                "_twin_axes",
                "_extra_twins",
            ):
                children = getattr(ax_obj, child_attr, None)
                if isinstance(children, (list, tuple)):
                    for ch in children:
                        _visit(ch)

        for ax in self._axes:
            _visit(ax)
        for ax in getattr(self, "_fancy_arrow_axes", None) or ():
            _visit(ax)
        for ax in getattr(self, "_custom_arrow_axes", None) or ():
            _visit(ax)

        orig_handle = self._handle
        tmp_handle = orig_handle.clone_handle()
        orig_axes_handles = [(a, a._handle) for a in all_axes]
        orig_guide_queue = self._guide_queue
        orig_pending_1d = self._pending_1d_colorbars
        orig_last_legend = self._last_legend_entries
        orig_stale = self.stale
        orig_fancy = [
            (a, a._fancy_arrows) for a in all_axes if getattr(a, "_fancy_arrows", None)
        ]
        orig_custom = [
            (a, a._custom_arrows)
            for a in all_axes
            if getattr(a, "_custom_arrows", None)
        ]

        try:
            self._handle = tmp_handle
            for a in all_axes:
                a._handle = tmp_handle

            self._guide_queue = {
                k: {
                    **slot,
                    "kw": dict(slot.get("kw", {})),
                    "entries": list(slot.get("entries", ())),
                    "auto_axes_ids": list(slot.get("auto_axes_ids", ())),
                    "proxies": [],
                    "on_flush": [],
                }
                for k, slot in orig_guide_queue.items()
            }
            self._pending_1d_colorbars = {
                k: {**slot, "kw": dict(slot.get("kw", {})), "proxies": []}
                for k, slot in orig_pending_1d.items()
            }
            for a, recs in orig_fancy:
                a._fancy_arrows = [{**r, "owner_handle": tmp_handle} for r in recs]
            for a, recs in orig_custom:
                a._custom_arrows = [dict(r) for r in recs]

            self._flush_guide_queue()
            return self._handle
        finally:
            self._handle = orig_handle
            for a, h in orig_axes_handles:
                a._handle = h
            self._guide_queue = orig_guide_queue
            self._pending_1d_colorbars = orig_pending_1d
            self._last_legend_entries = orig_last_legend
            self.stale = orig_stale
            for a, recs in orig_fancy:
                a._fancy_arrows = recs
            for a, recs in orig_custom:
                a._custom_arrows = recs

    def check(
        self,
        *,
        journal: str | None = None,
        cvd: bool = True,
        cvd_severity: float = 1.0,
        min_font_pt: float | None = None,
        min_contrast: float = 3.0,
        min_cvd_delta_e: float = 12.0,
    ) -> Any:
        """Audit this figure with Plotato's pure-Rust publication & accessibility linter.

        Checks CVD palette separability, rainbow colormap risk, WCAG 2.1 text contrast,
        minimum font sizes, journal column width compliance, missing axis labels,
        overlapping tick labels, canvas clipping, panel/guide overlaps, and legend
        completeness. Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        journal : str, optional
            Target journal name (e.g. ``"nature"``, ``"science"``, ``"pnas"``,
            ``"cell"``, ``"ieee"``, ``"aps"``, ``"lancet"``, ``"nejm"``, ``"elsevier"``, ``"agu"``).
        cvd : bool, default True
            When True, checks series palettes under Protanopia, Deuteranopia, and
            Tritanopia and flags non-colorblind-safe rainbow colormaps.
        cvd_severity : float, default 1.0
            CVD simulation severity in ``[0.0, 1.0]``.
        min_font_pt : float, optional
            Minimum allowed font size in points (defaults to journal minimum or ``5.0`` pt).
        min_contrast : float, default 3.0
            Minimum WCAG 2.1 contrast ratio for text elements.
        min_cvd_delta_e : float, default 12.0
            Minimum CIEDE2000 ΔE*00 between distinct categorical series colors under CVD.

        Returns
        -------
        CheckReport
            Structured report with ``.ok``, ``.score`` (0–100), ``.findings``,
            ``.errors``, ``.warnings``, ``.to_dict()``, and ``.to_json()``.

        Example
        -------
        >>> fig, ax = plt.subplots()
        >>> ax.plot([0, 1], [0, 1], label="A"); ax.set_xlabel("X"); ax.set_ylabel("Y")
        >>> report = fig.check(journal="nature")
        """
        from .cvd import CheckReport

        if journal is not None and not isinstance(journal, str):
            raise TypeError(
                f"journal must be a str or None, got {type(journal).__name__}"
            )
        if isinstance(cvd, bool) is False:
            raise TypeError(f"cvd must be a bool, got {type(cvd).__name__}")
        if isinstance(cvd_severity, bool) or not isinstance(cvd_severity, (int, float)):
            raise TypeError(
                f"cvd_severity must be a float in [0.0, 1.0], got {cvd_severity!r}"
            )
        if min_font_pt is not None and (
            isinstance(min_font_pt, bool) or not isinstance(min_font_pt, (int, float))
        ):
            raise TypeError(f"min_font_pt must be a float, got {min_font_pt!r}")
        if isinstance(min_contrast, bool) or not isinstance(min_contrast, (int, float)):
            raise TypeError(f"min_contrast must be a float, got {min_contrast!r}")
        if isinstance(min_cvd_delta_e, bool) or not isinstance(
            min_cvd_delta_e, (int, float)
        ):
            raise TypeError(f"min_cvd_delta_e must be a float, got {min_cvd_delta_e!r}")

        snap = self._snapshot_flushed_handle()
        payload = snap.check_json(
            journal=journal,
            cvd=cvd,
            cvd_severity=float(cvd_severity),
            min_font_pt=float(min_font_pt) if min_font_pt is not None else None,
            min_contrast=float(min_contrast),
            min_cvd_delta_e=float(min_cvd_delta_e),
        )
        return CheckReport.from_json(payload)

    def simulate_cvd(
        self,
        kind: str = "deuteranopia",
        *,
        severity: float = 1.0,
        dpi: float = 150.0,
        save: str | os.PathLike[str] | None = None,
    ) -> bytes:
        """Render this figure under physiologically accurate CVD simulation as PNG bytes.

        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        kind : {"protanopia", "deuteranopia", "tritanopia", "achromatopsia"}, default "deuteranopia"
            CVD type (also accepts ``"protan"``, ``"deutan"``, ``"tritan"``, ``"grayscale"``).
        severity : float, default 1.0
            Deficiency severity in ``[0.0, 1.0]``.
        dpi : float, default 150.0
            Output raster resolution in dots per inch.
        save : str or PathLike, optional
            When given, writes the simulated PNG bytes to this file path.

        Returns
        -------
        bytes
            PNG-encoded simulated figure image.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1], color="#dc1e1e")
        >>> png = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=120)
        """
        from ._plotato import canonical_cvd_name_py

        if not isinstance(kind, str):
            raise TypeError(f"kind must be a str, got {type(kind).__name__}")
        canonical_cvd_name_py(kind)
        if isinstance(severity, bool) or not isinstance(severity, (int, float)):
            raise TypeError(f"severity must be a float, got {severity!r}")
        sev = float(severity)
        if not math.isfinite(sev) or sev < 0.0 or sev > 1.0:
            raise ValueError(
                f"severity must be finite and in [0.0, 1.0], got {severity!r}"
            )
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)):
            raise TypeError(f"dpi must be a float, got {dpi!r}")
        eff_dpi = float(dpi)
        if not math.isfinite(eff_dpi) or eff_dpi <= 0.0:
            raise ValueError(f"dpi must be finite and > 0.0, got {dpi!r}")

        snap = self._snapshot_flushed_handle()
        png_bytes = snap.to_cvd_png(kind=kind, severity=sev, dpi=eff_dpi)
        if save is not None:
            path = Path(os.fspath(save))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(png_bytes)
        return png_bytes

    def cvd_preview(
        self,
        *,
        severity: float = 1.0,
        dpi: float = 120.0,
    ) -> Figure:
        """Compose a 2x2 CVD comparison plate (Normal, Protanopia, Deuteranopia, Tritanopia).

        Renders this figure once in pure Rust, transforms pixels in-place for each
        dichromacy mode, and returns a new 2x2 :class:`Figure` ready for display or saving.
        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        severity : float, default 1.0
            Deficiency severity in ``[0.0, 1.0]``.
        dpi : float, default 120.0
            Raster resolution used for each comparison panel.

        Returns
        -------
        Figure
            A 2x2 comparison figure showing Normal Vision, Protanopia, Deuteranopia,
            and Tritanopia side by side.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> preview = fig.cvd_preview(dpi=100)
        """
        if isinstance(severity, bool) or not isinstance(severity, (int, float)):
            raise TypeError(f"severity must be a float, got {severity!r}")
        sev = float(severity)
        if not math.isfinite(sev) or sev < 0.0 or sev > 1.0:
            raise ValueError(
                f"severity must be finite and in [0.0, 1.0], got {severity!r}"
            )
        if isinstance(dpi, bool) or not isinstance(dpi, (int, float)):
            raise TypeError(f"dpi must be a float, got {dpi!r}")
        eff_dpi = float(dpi)
        if not math.isfinite(eff_dpi) or eff_dpi <= 0.0:
            raise ValueError(f"dpi must be finite and > 0.0, got {dpi!r}")

        snap = self._snapshot_flushed_handle()
        handle = snap.cvd_preview(severity=sev, dpi=eff_dpi)
        axes_list = [Axes(None, handle, idx, is_3d=False) for idx in range(4)]
        fig = Figure(handle, nrows=2, ncols=2, axes_list=axes_list)
        for ax in fig._axes:
            ax._figure = fig
        return fig

    @classmethod
    def from_json(cls, json_str: str) -> Figure:
        """Deserialize a `Figure` from a JSON `FigureSpec` string."""
        handle = FigureHandle.from_json(json_str)
        parsed = json.loads(json_str)
        grid = parsed.get("grid", {})
        nrows = int(grid.get("nrows", 1))
        ncols = int(grid.get("ncols", 1))
        axes_specs = parsed.get("axes", [])
        axes_list = []
        for ax_spec in axes_specs:
            ax_id = int(ax_spec["id"])
            proj = ax_spec.get("projection", "Cartesian2D")
            is_3d = isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)
            axes_list.append(Axes(None, handle, ax_id, is_3d=is_3d))
        fig = cls(handle, nrows=nrows, ncols=ncols, axes_list=axes_list)
        if "text_mode" in parsed:
            fig._text_mode_explicit = True
        if "typst_preamble" in parsed:
            fig._typst_preamble_explicit = True
        for ax in fig._axes:
            ax._figure = fig
        return fig

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        color: Any = None,
        c: Any = None,
        fontsize: float | str | None = None,
        font_size: float | str | None = None,
        size: float | str | None = None,
        ha: str | None = None,
        horizontalalignment: str | None = None,
        va: str | None = None,
        verticalalignment: str | None = None,
        weight: str | None = None,
        fontweight: str | None = None,
        fontstyle: str | None = None,
        style: str | None = None,
        linespacing: float | None = None,
        align: str | None = None,
        rotation: float | str | None = None,
        rotation_deg: float | None = None,
        alpha: float | None = None,
        border: bool | None = None,
        bordercolor: str | None = None,
        borderwidth: float | None = None,
        bbox: bool | dict[str, Any] | None = None,
        bboxcolor: str | None = None,
        bboxalpha: float | None = None,
        bboxpad: float | None = None,
        transform: Any = None,
        zorder: float | None = None,
        **extra_kwargs: Any,
    ) -> Any:
        """Add styled text at figure-fraction coordinates ``(x, y)`` in ``[0, 1] x [0, 1]``."""
        eff_col = _axes_mod._coerce_single_color(color if color is not None else c)
        if eff_col is not None and alpha is not None and float(alpha) < 0.999:
            from .colors import rgba_to_hex, to_rgba

            r, g, b, base_a = to_rgba(eff_col)
            eff_col = rgba_to_hex(
                (r, g, b, max(0.0, min(1.0, base_a * float(alpha)))),
                include_alpha=True,
            )
        eff_fs_raw = (
            font_size
            if font_size is not None
            else (fontsize if fontsize is not None else size)
        )
        eff_fs = _axes_mod._coerce_fontsize_pt(eff_fs_raw)
        eff_align = (
            align
            if align is not None
            else (ha if ha is not None else horizontalalignment)
        )
        eff_valign = va if va is not None else verticalalignment
        eff_weight = fontweight if fontweight is not None else weight
        style_kw = _axes_mod._resolve_text_style(
            rotation=rotation,
            rotation_deg=rotation_deg,
            fontstyle=fontstyle,
            style=style,
            border=border,
            bordercolor=bordercolor,
            borderwidth=borderwidth,
            bbox=bbox,
            bboxcolor=bboxcolor,
            bboxalpha=bboxalpha,
            bboxpad=bboxpad,
            fontsize=eff_fs,
        )
        fig_style_kw = {
            k: v
            for k, v in style_kw.items()
            if k not in ("bbox_radius_pt", "bbox_linewidth")
        }
        self._handle.add_figure_annotation(
            str(s),
            float(x),
            float(y),
            color=eff_col,
            font_size=eff_fs,
            align=eff_align,
            valign=eff_valign,
            font_weight=str(eff_weight) if eff_weight is not None else None,
            linespacing=float(linespacing) if linespacing is not None else None,
            **fig_style_kw,
        )
        txt_proxy = _axes_mod._TextProxy(
            str(s),
            position=(float(x), float(y)),
            fontfamily=extra_kwargs.get("fontfamily", extra_kwargs.get("family")),
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
        )
        if not hasattr(self, "texts"):
            self.texts: list[Any] = []
        self.texts.append(txt_proxy)
        return txt_proxy

    def save(
        self,
        path: str | os.PathLike[str] | Any,
        dpi: float | None = None,
        backend: BackendName | str | None = None,
        format: str | None = None,
        *,
        facecolor: Any = None,
        edgecolor: Any = None,
        transparent: bool | None = None,
        bbox_inches: Any = None,
        pad_inches: float | None = None,
        compress: bool = True,
        **extra_kwargs: Any,
    ) -> Path | None:
        """Save the figure to a file path or writable buffer (``BytesIO`` / ``StringIO``).

        Parameters
        ----------
        path : str, os.PathLike, or file-like
            Destination path (``.svg``, ``.pdf``, ``.png``, ``.html``, ``.typ``, ``.json``)
            or writable file-like object.
        dpi : float, optional
            Raster resolution in dots per inch for PNG output.
        backend : BackendName, optional
            Override rendering backend (``"wgpu"``, ``"cpu"``, ``"svg"``, ``"pdf"``, ``"typst"``, ``"html"``).
        format : str, optional
            Explicit output format when saving to a buffer or non-standard filename.
        facecolor : color or ``"auto"`` or ``"none"``, optional
            Temporary figure background color override for this export.
        transparent : bool, optional
            When ``True``, export with a transparent figure background.
        compress : bool, default True
            When exporting to ``.pdf``, whether to Flate-compress PDF content streams.

        Returns
        -------
        Path or None
            Resolved output ``Path`` when writing to disk, or ``None`` for buffers.

        Example
        -------
        >>> fig, ax = plt.subplots(); ax.plot([0, 1], [0, 1])
        >>> fig.save("figure.png", dpi=300)
        """
        is_file_like = (
            hasattr(path, "write")
            and callable(path.write)
            and not isinstance(path, (str, bytes, os.PathLike))
        )
        fmt = format.strip().lower().lstrip(".") if format is not None else None

        if is_file_like:
            if fmt is None:
                buf_name = getattr(path, "name", None)
                if isinstance(buf_name, (str, os.PathLike)):
                    suffix = Path(buf_name).suffix.lower().lstrip(".")
                    if suffix:
                        fmt = suffix
            if fmt is None:
                fmt = "svg" if isinstance(path, io.TextIOBase) else "png"
            out: Path | None = None
        else:
            out = Path(path)
            if fmt is None:
                fmt = out.suffix.lower().lstrip(".")

        # Apply optional per-export facecolor / transparent override and restore afterwards.
        override_fc: str | None = None
        has_fc_override = False
        if transparent is True:
            override_fc = "none"
            has_fc_override = True
        elif facecolor is not None:
            if not (isinstance(facecolor, str) and facecolor.strip().lower() == "auto"):
                coerced_fc = _axes_mod._coerce_single_color(facecolor)
                if coerced_fc is not None:
                    override_fc = str(coerced_fc)
                    has_fc_override = True

        is_tight_bbox = (
            isinstance(bbox_inches, str) and bbox_inches.strip().lower() == "tight"
        )
        orig_spec_json: str | None = None
        prev_fc_override: str | None = None
        if is_tight_bbox:
            self._flush_guide_queue()
            orig_spec_json = self._handle.to_json()
        if has_fc_override:
            prev_fc_override = self._handle.get_figure_facecolor_override()

        try:
            if is_tight_bbox:
                pad_pt = max(
                    0.0,
                    (0.1 if pad_inches is None else float(pad_inches)) * 72.0,
                )
                self._handle.set_grid_spacing(
                    left_pad_pt=pad_pt,
                    right_pad_pt=pad_pt,
                    top_pad_pt=pad_pt,
                    bottom_pad_pt=pad_pt,
                    outer_pad_pt=pad_pt,
                )
            if has_fc_override:
                self._handle.set_figure_facecolor_override(override_fc)
            if fmt == "svg":
                payload: str | bytes = self.to_svg(backend=backend)
            elif fmt == "pdf":
                payload = self.to_pdf(backend=backend, compress=compress)
            elif fmt == "png":
                payload = self.to_png(dpi=dpi, backend=backend)
            elif fmt in ("html", "htm"):
                payload = self.to_html()
            elif fmt in ("typ", "typst"):
                payload = self.to_typst()
            elif fmt == "json":
                payload = self.to_json()
            else:
                label = (
                    f"format {format!r}"
                    if format is not None
                    else f"extension {Path(path).suffix!r}"
                )
                raise ValueError(
                    f"Unsupported export {label}; expected .svg, .pdf, .png, .html, .typ, or .json"
                )
        finally:
            if orig_spec_json is not None:
                self._handle.restore_from_json(orig_spec_json)
            if has_fc_override:
                self._handle.set_figure_facecolor_override(prev_fc_override)

        if is_file_like:
            if isinstance(payload, str):
                try:
                    path.write(payload)
                except TypeError:
                    path.write(payload.encode("utf-8"))
            else:
                path.write(payload)
            return None

        assert out is not None
        if isinstance(payload, str):
            out.write_text(payload, encoding="utf-8")
        else:
            out.write_bytes(payload)
        return out

    savefig = save

    # Zed REPL / Jupytext / Jupyter / Marimo rich display protocol
    def _effective_repr_dpi(self, dpi: float | None = None) -> float:
        if dpi is not None:
            return float(dpi)
        if rc.is_explicit("dpi"):
            return float(rc["dpi"])
        return float(self._handle.dpi())

    def _render_repr_html_direct(self) -> str:
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and quarto_mod._should_use_quarto_html_once():
            return quarto_mod._render_figure_html_with_once_runtime(self)
        return self.to_embed_html()

    def _repr_png_(self) -> bytes | None:
        """Render a crisp GPU PNG for Zed REPL and PNG-first Jupyter frontends."""
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime("image/png"):
            return None
        return self.to_png(dpi=self._effective_repr_dpi())

    def _repr_svg_(self) -> str | None:
        """Render a vector SVG string for notebook frontends."""
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "image/svg+xml"
        ):
            return None
        return self.to_svg()

    def _repr_pdf_(self) -> bytes | None:
        """Render vector PDF bytes for Quarto / Jupyter LaTeX/PDF frontends."""
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "application/pdf"
        ):
            return None
        return self.to_pdf()

    def _repr_html_(self) -> str | None:
        """Render a self-contained, collision-free interactive HTML fragment for notebook frontends."""
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "text/html",
            is_3d_or_html_backend=(
                self._effective_backend(None) == "html"
                or any(ax._is_3d for ax in self._axes)
            ),
        ):
            return None
        return self._render_repr_html_direct()

    def _repr_mimebundle_(
        self,
        include: Sequence[str] | set[str] | str | None = None,
        exclude: Sequence[str] | set[str] | str | None = None,
        dpi: float | None = None,
    ) -> dict[str, Any] | tuple[dict[str, Any], dict[str, Any]]:
        """Return a MIME bundle (or `(bundle, metadata)` for retina) for Jupyter, Jupytext, Marimo, and Zed REPL."""
        include_set: set[str] | None = (
            {include}
            if isinstance(include, str)
            else (set(include) if include is not None else None)
        )
        exclude_set: set[str] = (
            {exclude}
            if isinstance(exclude, str)
            else (set(exclude) if exclude is not None else set())
        )

        def _allowed(mime: str) -> bool:
            if mime in exclude_set:
                return False
            if include_set is not None and mime not in include_set:
                return False
            return True

        raw_rc_fmt = rc.get("inlineformat", None)
        if raw_rc_fmt is not None:
            if not isinstance(raw_rc_fmt, str):
                raise TypeError(
                    f"rc['inlineformat'] must be a str, got {type(raw_rc_fmt).__name__}"
                )
            fmt = raw_rc_fmt.strip().lower()
            using_rc_fmt = True
        else:
            fmt = get_notebook_format()
            using_rc_fmt = False

        if fmt in ("retina", "png2x"):
            import struct

            bundle: dict[str, Any] = {}
            metadata: dict[str, Any] = {}
            if _allowed("image/png"):
                eff_dpi = self._effective_repr_dpi(dpi)
                png_bytes = self.to_png(dpi=2.0 * eff_dpi)
                if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
                    img_w, img_h = struct.unpack(">II", png_bytes[16:24])
                    w_px = max(1, img_w // 2)
                    h_px = max(1, img_h // 2)
                else:
                    layout = json.loads(self._handle.layout_json())
                    w_px = max(
                        1, round(float(layout["figure_width_pt"]) / 72.0 * eff_dpi)
                    )
                    h_px = max(
                        1, round(float(layout["figure_height_pt"]) / 72.0 * eff_dpi)
                    )
                bundle["image/png"] = png_bytes
                metadata["image/png"] = {"width": w_px, "height": h_px}
            if _allowed("text/plain"):
                bundle["text/plain"] = repr(self)
            return bundle, metadata

        quarto_mod = sys.modules.get("plotato.quarto")
        quarto_active = bool(quarto_mod is not None and quarto_mod.is_quarto_enabled())

        if using_rc_fmt:
            if fmt == "svg":
                candidates = ["image/svg+xml", "text/plain"]
            elif fmt == "png":
                candidates = ["image/png", "text/plain"]
            elif fmt == "pdf":
                candidates = (
                    ["application/pdf", "text/plain"]
                    if quarto_active
                    else ["application/pdf", "image/png", "text/plain"]
                )
            elif fmt in ("html", "wasm", "interactive"):
                if quarto_active:
                    candidates = [
                        "text/html",
                        "image/svg+xml",
                        "image/png",
                        "text/plain",
                    ]
                else:
                    candidates = ["text/html", "text/plain"]
            elif fmt == "auto":
                candidates = ["image/svg+xml", "image/png", "text/plain"]
                if (
                    self._effective_backend(None) == "html"
                    or any(ax._is_3d for ax in self._axes)
                    or (include_set is not None and "text/html" in include_set)
                ):
                    candidates.append("text/html")
            else:
                raise ValueError(
                    f"Unknown rc['inlineformat'] {raw_rc_fmt!r}; expected one of "
                    "'svg', 'png', 'pdf', 'retina', 'png2x', 'html', 'wasm', 'interactive', 'auto'"
                )
        else:
            if fmt == "png":
                candidates = ["image/png"]
            elif fmt == "svg":
                candidates = ["image/svg+xml", "image/png"]
            elif fmt == "pdf":
                candidates = (
                    ["application/pdf", "text/plain"]
                    if quarto_active
                    else ["application/pdf", "image/png"]
                )
            elif fmt == "html":
                if quarto_active:
                    candidates = [
                        "text/html",
                        "image/svg+xml",
                        "image/png",
                        "text/plain",
                    ]
                else:
                    candidates = ["text/html", "image/png"]
            else:
                candidates = ["image/svg+xml", "image/png", "text/plain"]
                if (
                    self._effective_backend(None) == "html"
                    or any(ax._is_3d for ax in self._axes)
                    or (include_set is not None and "text/html" in include_set)
                ):
                    candidates.append("text/html")

        bundle = {}
        eff_dpi = (
            self._effective_repr_dpi(dpi)
            if (dpi is not None or rc.is_explicit("dpi"))
            else None
        )
        for mime in candidates:
            if not _allowed(mime):
                continue
            if mime == "image/png":
                bundle[mime] = (
                    self.to_png(dpi=eff_dpi)
                    if eff_dpi is not None
                    else self.to_png(dpi=self._effective_repr_dpi())
                )
            elif mime == "image/svg+xml":
                bundle[mime] = self.to_svg()
            elif mime == "application/pdf":
                bundle[mime] = self.to_pdf()
            elif mime == "text/html":
                bundle[mime] = self._render_repr_html_direct()
            elif mime == "text/plain":
                bundle[mime] = repr(self)
        return bundle


_GEO_PROJECTION_ALIASES: dict[str, str] = {
    "geo": "platecarree",
    "eqc": "platecarree",
    "longlat": "platecarree",
    "pcarree": "platecarree",
    "cyl": "platecarree",
    "platecarree": "platecarree",
    "plate_carree": "platecarree",
    "plate-carree": "platecarree",
    "equirectangular": "platecarree",
    "merc": "mercator",
    "mercator": "mercator",
    "robin": "robinson",
    "robinson": "robinson",
    "moll": "mollweide",
    "mollweide": "mollweide",
    "ortho": "orthographic",
    "orthographic": "orthographic",
    "eqearth": "equal_earth",
    "equal_earth": "equal_earth",
    "equalearth": "equal_earth",
    "equal-earth": "equal_earth",
    "hammer": "hammer",
    "aitoff": "aitoff",
    "sinu": "sinu",
    "sinusoidal": "sinu",
    "eck4": "eck4",
    "eckert4": "eck4",
    "eckert_iv": "eck4",
    "eckert-iv": "eck4",
    "npstere": "npstere",
    "north_polar_stereographic": "npstere",
    "north-polar-stereographic": "npstere",
    "northpolarstereo": "npstere",
    "north_polar_stereo": "npstere",
    "spstere": "spstere",
    "south_polar_stereographic": "spstere",
    "south-polar-stereographic": "spstere",
    "southpolarstereo": "spstere",
    "south_polar_stereo": "spstere",
    "kav7": "kav7",
    "kavrayskiy7": "kav7",
    "kavrayskiyvii": "kav7",
    "kavrayskiy_vii": "kav7",
    "kavrayskiy-vii": "kav7",
    "wintri": "wintri",
    "winkeltripel": "wintri",
    "winkel_tripel": "wintri",
    "winkel-tripel": "wintri",
    "npaeqd": "npaeqd",
    "north_polar_azimuthal_equidistant": "npaeqd",
    "northpolarazimuthalequidistant": "npaeqd",
    "north-polar-azimuthal-equidistant": "npaeqd",
    "spaeqd": "spaeqd",
    "south_polar_azimuthal_equidistant": "spaeqd",
    "southpolarazimuthalequidistant": "spaeqd",
    "south-polar-azimuthal-equidistant": "spaeqd",
    "nplaea": "nplaea",
    "north_polar_lambert_azimuthal_equal_area": "nplaea",
    "northpolarlambertazimuthalequalarea": "nplaea",
    "north-polar-lambert-azimuthal-equal-area": "nplaea",
    "splaea": "splaea",
    "south_polar_lambert_azimuthal_equal_area": "splaea",
    "southpolarlambertazimuthalequalarea": "splaea",
    "south-polar-lambert-azimuthal-equal-area": "splaea",
    "npgnom": "npgnom",
    "north_polar_gnomonic": "npgnom",
    "northpolargnomonic": "npgnom",
    "north-polar-gnomonic": "npgnom",
    "spgnom": "spgnom",
    "south_polar_gnomonic": "spgnom",
    "southpolargnomonic": "spgnom",
    "south-polar-gnomonic": "spgnom",
    "lcc": "lcc",
    "lambertconformal": "lcc",
    "lambert_conformal": "lcc",
    "lambert-conformal": "lcc",
    "lambert_conformal_conic": "lcc",
    "lambertconformalconic": "lcc",
    "aea": "aea",
    "albers": "aea",
    "albersequalarea": "aea",
    "albers_equal_area": "aea",
    "albers-equal-area": "aea",
    "laea": "laea",
    "lambertazimuthalequalarea": "laea",
    "lambert_azimuthal_equal_area": "laea",
    "lambert-azimuthal-equal-area": "laea",
    "aeqd": "aeqd",
    "azimuthalequidistant": "aeqd",
    "azimuthal_equidistant": "aeqd",
    "azimuthal-equidistant": "aeqd",
    "stere": "stere",
    "stereographic": "stere",
    "gnom": "gnom",
    "gnomonic": "gnom",
    "tmerc": "tmerc",
    "transversemercator": "tmerc",
    "transverse_mercator": "tmerc",
    "transverse-mercator": "tmerc",
    "mill": "mill",
    "miller": "mill",
    "eqdc": "eqdc",
    "equidistantconic": "eqdc",
    "equidistant_conic": "eqdc",
    "equidistant-conic": "eqdc",
    "geos": "geos",
    "geostationary": "geos",
    "rotpole": "rotpole",
    "rotatedpole": "rotpole",
    "rotated_pole": "rotpole",
    "rotated-pole": "rotpole",
    "igh": "igh",
    "goode": "igh",
    "goodehomolosine": "igh",
    "goode_homolosine": "igh",
    "goode-homolosine": "igh",
    "interruptedgoodehomolosine": "igh",
    "interrupted_goode_homolosine": "igh",
    "interrupted-goode-homolosine": "igh",
    "utm": "utm",
    "nsper": "nsper",
    "nearsideperspective": "nsper",
    "nearside_perspective": "nsper",
    "nearside-perspective": "nsper",
    "eck1": "eck1",
    "eckert1": "eck1",
    "eckert_i": "eck1",
    "eckert-i": "eck1",
    "eck2": "eck2",
    "eckert2": "eck2",
    "eckert_ii": "eck2",
    "eckert-ii": "eck2",
    "eck3": "eck3",
    "eckert3": "eck3",
    "eckert_iii": "eck3",
    "eckert-iii": "eck3",
    "eck5": "eck5",
    "eckert5": "eck5",
    "eckert_v": "eck5",
    "eckert-v": "eck5",
    "eck6": "eck6",
    "eckert6": "eck6",
    "eckert_vi": "eck6",
    "eckert-vi": "eck6",
    "cass": "cass",
    "cassini": "cass",
    "cassini_soldner": "cass",
    "cassini-soldner": "cass",
    "poly": "poly",
    "polyconic": "poly",
    "cea": "cea",
    "cylindricalequalarea": "cea",
    "cylindrical_equal_area": "cea",
    "cylindrical-equal-area": "cea",
    "lambertcylindrical": "cea",
    "lambert_cylindrical": "cea",
    "lambert-cylindrical": "cea",
    "lambert_cylindrical_equal_area": "cea",
    "behrmann": "behrmann",
    "gall": "gall",
    "peters": "peters",
    "gall_peters": "peters",
    "gall-peters": "peters",
    "gallpeters": "peters",
    "hobo_dyer": "hobo_dyer",
    "hobo-dyer": "hobo_dyer",
    "hobodyer": "hobo_dyer",
    "europp": "europp",
    "euro_pp": "europp",
    "euro-pp": "europp",
    "osgb": "osgb",
    "osgb36": "osgb",
    "osgb_1936": "osgb",
    "osgb-1936": "osgb",
    "british_national_grid": "osgb",
    "bng": "osgb",
    "healpix": "healpix",
    "hpx": "healpix",
    "spilhaus": "spilhaus",
    "oblique_mercator": "oblique_mercator",
    "obliquemercator": "oblique_mercator",
    "oblique-mercator": "oblique_mercator",
    "omerc": "oblique_mercator",
    "hotine": "oblique_mercator",
    "hotine_oblique_mercator": "oblique_mercator",
    "hotine-oblique-mercator": "oblique_mercator",
    "natural_earth": "natural_earth",
    "naturalearth": "natural_earth",
    "natural-earth": "natural_earth",
    "natearth": "natural_earth",
    "ne1": "natural_earth",
    "natural_earth1": "natural_earth",
    "natural-earth1": "natural_earth",
    "natural_earth_i": "natural_earth",
    "natural-earth-i": "natural_earth",
    "natural_earth2": "natural_earth2",
    "naturalearth2": "natural_earth2",
    "natural-earth2": "natural_earth2",
    "natural_earth_2": "natural_earth2",
    "natural-earth-2": "natural_earth2",
    "natural_earth_ii": "natural_earth2",
    "natural-earth-ii": "natural_earth2",
    "natearth2": "natural_earth2",
    "ne2": "natural_earth2",
    "wagner4": "wagner4",
    "wag4": "wagner4",
    "wagner_iv": "wagner4",
    "wagner-iv": "wagner4",
    "wagneriv": "wagner4",
    "wagner_4": "wagner4",
    "wagner-4": "wagner4",
    "putp2p": "wagner4",
    "wagner7": "wagner7",
    "wag7": "wagner7",
    "wagner_vii": "wagner7",
    "wagner-vii": "wagner7",
    "wagnervii": "wagner7",
    "wagner_7": "wagner7",
    "wagner-7": "wagner7",
    "bonne": "bonne",
    "werner": "werner",
    "two_point_equidistant": "two_point_equidistant",
    "twopointequidistant": "two_point_equidistant",
    "two-point-equidistant": "two_point_equidistant",
    "tpeqd": "two_point_equidistant",
}


_WCS_PROJECTION_CODES = (
    "tan",
    "sin",
    "arc",
    "stg",
    "zea",
    "ncp",
    "ait",
    "mol",
    "car",
    "mer",
    "cea",
    "sfl",
    "par",
    "cyp",
)


def _extract_sip_matrix(sip: Any, attr: str) -> list[list[float]] | None:
    mat = getattr(sip, attr, None)
    if mat is None:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return None
    return arr.tolist()


def _extract_astropy_wcs_params(obj: Any) -> dict[str, Any] | None:
    """Detect an `astropy.wcs.WCS` (or duck-typed WCS) and extract native FITS WCS + SIP parameters."""
    wcs_inner = getattr(obj, "wcs", None)
    if wcs_inner is None or not hasattr(wcs_inner, "ctype"):
        return None
    ctypes = list(wcs_inner.ctype)
    if len(ctypes) < 2:
        return None
    c0 = str(ctypes[0]).strip().upper()
    c1 = str(ctypes[1]).strip().upper()
    c0_base = c0[:-4] if c0.endswith("-SIP") else c0
    code = c0_base.rsplit("-", 1)[-1] if "-" in c0_base else c0_base
    if code.lower() not in _WCS_PROJECTION_CODES:
        return None
    crpix = (float(wcs_inner.crpix[0]), float(wcs_inner.crpix[1]))
    crval = (float(wcs_inner.crval[0]), float(wcs_inner.crval[1]))
    if hasattr(obj, "pixel_scale_matrix"):
        psm = obj.pixel_scale_matrix
        cd = (
            (float(psm[0, 0]), float(psm[0, 1])),
            (float(psm[1, 0]), float(psm[1, 1])),
        )
    elif hasattr(wcs_inner, "has_cd") and wcs_inner.has_cd():
        m = wcs_inner.cd
        cd = (
            (float(m[0, 0]), float(m[0, 1])),
            (float(m[1, 0]), float(m[1, 1])),
        )
    else:
        pc = wcs_inner.get_pc()
        cdelt = wcs_inner.cdelt
        cd = (
            (float(pc[0, 0] * cdelt[0]), float(pc[0, 1] * cdelt[0])),
            (float(pc[1, 0] * cdelt[1]), float(pc[1, 1] * cdelt[1])),
        )
    if c0.startswith("GLON") or c1.startswith("GLAT"):
        frame = "GALACTIC"
    elif c0.startswith("ELON") or c1.startswith("ELAT"):
        frame = "ECLIPTIC"
    else:
        frame = str(getattr(wcs_inner, "radesys", "ICRS") or "ICRS")

    sip = getattr(obj, "sip", None)
    return {
        "projection": code,
        "crpix": crpix,
        "crval": crval,
        "cd": cd,
        "frame": frame,
        "sip_a": _extract_sip_matrix(sip, "a") if sip is not None else None,
        "sip_b": _extract_sip_matrix(sip, "b") if sip is not None else None,
        "sip_ap": _extract_sip_matrix(sip, "ap") if sip is not None else None,
        "sip_bp": _extract_sip_matrix(sip, "bp") if sip is not None else None,
    }


def _extract_cartopy_crs_params(obj: Any) -> tuple[str, dict[str, Any]] | None:
    """Detect a `cartopy.crs.Projection` / `CRS` instance and extract `(proj_name, proj_kw)`."""
    if obj is None or isinstance(obj, (str, Proj, dict)):
        return None
    mod = getattr(type(obj), "__module__", "") or ""
    p4 = getattr(obj, "proj4_params", None)
    if not (mod.startswith("cartopy.crs") or isinstance(p4, dict)):
        return None
    cls_key = type(obj).__name__.strip().lower()
    proj_name = _GEO_PROJECTION_ALIASES.get(cls_key)
    if proj_name is None and isinstance(p4, dict):
        p4_proj = str(p4.get("proj", "")).strip().lower()
        proj_name = _GEO_PROJECTION_ALIASES.get(p4_proj)
    if proj_name is None:
        proj_name = "platecarree"
    kw: dict[str, Any] = {}
    if isinstance(p4, dict):
        if p4.get("lon_0") is not None:
            kw["center_lon"] = float(p4["lon_0"])
        if p4.get("lat_0") is not None:
            kw["center_lat"] = float(p4["lat_0"])
        if p4.get("lat_1") is not None and p4.get("lat_2") is not None:
            kw["std_parallels"] = (float(p4["lat_1"]), float(p4["lat_2"]))
        if p4.get("lat_ts") is not None:
            kw["std_parallel"] = float(p4["lat_ts"])
        if p4.get("h") is not None:
            kw["satellite_height"] = float(p4["h"])
        if p4.get("zone") is not None:
            kw["zone"] = int(p4["zone"])
        if "south" in p4:
            kw["southern"] = True
        if p4.get("o_lon_p") is not None:
            kw["pole_lon"] = float(p4["o_lon_p"])
        if p4.get("o_lat_p") is not None:
            kw["pole_lat"] = float(p4["o_lat_p"])
    return proj_name, kw


def _parse_mosaic_array(
    arr: Any,
) -> tuple[int, int, list[tuple[int, int, int, int]], list[int]]:
    """Convert a 1D/2D integer or string mosaic array into `(nrows, ncols, cells, sorted_ids)`.

    Zero (or `""` / `"."` / `None` in string mosaics) denotes an empty cell;
    positive integers (or non-empty string labels) denote spanning subplots.
    """
    np_arr = np.asarray(arr)
    if np_arr.ndim == 1:
        if np_arr.shape[0] == 0:
            raise ValueError("mosaic array must be a non-empty 1D or 2D grid")
        np_arr = np_arr.reshape(1, -1)
    if np_arr.ndim != 2 or np_arr.shape[0] == 0 or np_arr.shape[1] == 0:
        raise ValueError("mosaic array must be a non-empty 2D integer grid")

    if np_arr.dtype.kind in ("U", "S", "O"):
        label_to_id: dict[Any, int] = {}
        next_id = 1
        int_grid = np.zeros(np_arr.shape, dtype=np.int64)
        for r in range(np_arr.shape[0]):
            for c in range(np_arr.shape[1]):
                val = np_arr[r, c]
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                if val is None:
                    int_grid[r, c] = 0
                elif isinstance(val, str):
                    s = val.strip()
                    if s in ("", "."):
                        int_grid[r, c] = 0
                    else:
                        if s not in label_to_id:
                            label_to_id[s] = next_id
                            next_id += 1
                        int_grid[r, c] = label_to_id[s]
                elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    iv = int(val)
                    if iv < 0:
                        raise ValueError(
                            "mosaic array entries must be >= 0 (0 = empty cell)"
                        )
                    int_grid[r, c] = iv
                else:
                    raise TypeError(
                        f"mosaic array must contain integers or strings, got {type(val).__name__}"
                    )
        np_arr = int_grid
    elif not np.issubdtype(np_arr.dtype, np.integer):
        raise TypeError(f"mosaic array must contain integers, got dtype {np_arr.dtype}")

    nrows, ncols = int(np_arr.shape[0]), int(np_arr.shape[1])
    if int(np.min(np_arr)) < 0:
        raise ValueError("mosaic array entries must be >= 0 (0 = empty cell)")

    ids = sorted({int(v) for v in np_arr.ravel() if int(v) > 0})
    if not ids:
        raise ValueError("mosaic array must contain at least one positive subplot ID")

    cells: list[tuple[int, int, int, int]] = []
    for sid in ids:
        rs, cs = np.where(np_arr == sid)
        r0, r1 = int(rs.min()), int(rs.max())
        c0, c1 = int(cs.min()), int(cs.max())
        block = np_arr[r0 : r1 + 1, c0 : c1 + 1]
        if not np.all(block == sid):
            raise ValueError(
                f"mosaic subplot ID {sid} must form a contiguous rectangle"
            )
        cells.append((r0, c0, r1 - r0 + 1, c1 - c0 + 1))
    return nrows, ncols, cells, ids


_TAYLOR_QUADRANT_ALIASES: dict[str, int] = {
    "1": 1,
    "q1": 1,
    "1q": 1,
    "quarter": 1,
    "pos": 1,
    "positive": 1,
    "ne": 1,
    "ur": 1,
    "upper right": 1,
    "upper-right": 1,
    "upper_right": 1,
    "2": 2,
    "q2": 2,
    "2q": 2,
    "half": 2,
    "semi": 2,
    "semicircle": 2,
    "both": 2,
    "nw": 2,
    "ul": 2,
    "upper left": 2,
    "upper-left": 2,
    "upper_left": 2,
    "3": 3,
    "q3": 3,
    "3q": 3,
    "three_quarter": 3,
    "three-quarter": 3,
    "sw": 3,
    "ll": 3,
    "lower left": 3,
    "lower-left": 3,
    "lower_left": 3,
    "4": 4,
    "q4": 4,
    "4q": 4,
    "full": 4,
    "circle": 4,
    "all": 4,
    "se": 4,
    "lr": 4,
    "lower right": 4,
    "lower-right": 4,
    "lower_right": 4,
}

_POLAR_THETA0_ALIASES: dict[str, float] = {
    "e": 0.0,
    "ne": 45.0,
    "n": 90.0,
    "nw": 135.0,
    "w": 180.0,
    "sw": 225.0,
    "s": 270.0,
    "se": 315.0,
}


def _parse_taylor_quadrant(val: Any) -> int:
    if isinstance(val, bool):
        raise TypeError("Taylor quadrant must be int (1..4) or str, not bool")
    if isinstance(val, (int, np.integer)):
        q = int(val)
        if 1 <= q <= 4:
            return q
        raise ValueError(f"Taylor diagram quadrant must be in 1..=4, got {q}")
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _TAYLOR_QUADRANT_ALIASES:
            return _TAYLOR_QUADRANT_ALIASES[key]
        raise ValueError(f"Unknown Taylor diagram quadrant alias: {val!r}")
    raise TypeError(f"Taylor quadrant must be int or str, got {type(val).__name__}")


def _parse_polar_theta0(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _POLAR_THETA0_ALIASES:
            return _POLAR_THETA0_ALIASES[key]
    return float(val)


def _parse_polar_thetadir(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in ("cw", "clockwise", "-1"):
            return -1.0
        if key in ("ccw", "counterclockwise", "counter-clockwise", "+1", "1"):
            return 1.0
        raise ValueError(f"Unknown polar thetadir: {val!r}")
    return float(val)


def _parse_polar_rscale(val: Any) -> bool:
    if isinstance(val, str):
        key = val.strip().lower()
        if key == "log":
            return True
        if key in ("linear", "lin"):
            return False
        raise ValueError(f"Unknown polar rscale: {val!r}")
    return bool(val)


def _coerce_f64_pair(val: Any, name: str) -> tuple[float, float]:
    if (
        isinstance(val, (Sequence, np.ndarray))
        and not isinstance(val, (str, bytes))
        and len(val) == 2
    ):
        return (float(val[0]), float(val[1]))
    raise ValueError(f"{name} must be a 2-element sequence, got {val!r}")


def _apply_axes_projection(
    ax: Axes,
    handle: FigureHandle,
    proj: Any,
    proj_kw: dict[str, Any] | None,
    elev: float | None,
    azim: float | None,
    distance: float | None,
    fov: float | None,
    orthographic: bool | None,
) -> None:
    if proj is None:
        return
    if isinstance(proj, Proj):
        merged_kw = {**proj.kwargs, **(proj_kw or {})}
        _apply_axes_projection(
            ax,
            handle,
            proj.name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return
    kw = dict(proj_kw) if proj_kw is not None else {}

    # Cartopy CRS instance -> native Plotato geo projection!
    crs_params = _extract_cartopy_crs_params(proj)
    if crs_params is not None:
        crs_name, crs_kw = crs_params
        merged_kw = {**crs_kw, **kw}
        _apply_axes_projection(
            ax,
            handle,
            crs_name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return

    # Duck-typed Astropy WCS object -> native pure-Rust FITS WCS projection (including SIP)!
    wcs_params = _extract_astropy_wcs_params(proj)
    if wcs_params is not None:
        frame = str(kw.get("frame", wcs_params["frame"]))
        handle.set_wcs_projection(
            ax._id,
            projection=str(kw.get("projection", wcs_params["projection"])),
            crpix=tuple(kw.get("crpix", wcs_params["crpix"])),
            crval=tuple(kw.get("crval", wcs_params["crval"])),
            cd=tuple(tuple(row) for row in kw.get("cd", wcs_params["cd"])),
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a", wcs_params["sip_a"]),
            sip_b=kw.get("sip_b", wcs_params["sip_b"]),
            sip_ap=kw.get("sip_ap", wcs_params["sip_ap"]),
            sip_bp=kw.get("sip_bp", wcs_params["sip_bp"]),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        frame_u = frame.upper()
        if frame_u.startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame_u.startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return

    if not isinstance(proj, str):
        raise TypeError(
            f"projection must be a str, Astropy WCS, dict, or sequence thereof, got {type(proj).__name__}"
        )
    p = proj.strip().lower()
    _wcs_only_keys = (
        "wcs",
        "crpix",
        "crval",
        "cd",
        "cdelt",
        "frame",
        "sip_a",
        "sip_b",
        "sip_ap",
        "sip_bp",
    )
    _is_wcs_code = p in ("wcs", "astro") or (
        p in _WCS_PROJECTION_CODES
        and (p not in _GEO_PROJECTION_ALIASES or any(k in kw for k in _wcs_only_keys))
    )
    if _is_wcs_code:
        if "wcs" in kw and _extract_astropy_wcs_params(kw["wcs"]) is not None:
            wcs_obj = kw.pop("wcs")
            _apply_axes_projection(
                ax, handle, wcs_obj, kw, elev, azim, distance, fov, orthographic
            )
            return
        code = str(kw.get("projection", "TAN" if p in ("wcs", "astro") else p.upper()))
        crpix = tuple(kw.get("crpix", (128.0, 128.0)))
        crval = tuple(kw.get("crval", (180.0, 30.0)))
        if "cd" in kw:
            cd_raw = kw["cd"]
            cd = (
                (float(cd_raw[0][0]), float(cd_raw[0][1])),
                (float(cd_raw[1][0]), float(cd_raw[1][1])),
            )
        elif "cdelt" in kw:
            cdelt = kw["cdelt"]
            cd = ((float(cdelt[0]), 0.0), (0.0, float(cdelt[1])))
        else:
            cd = ((-0.01, 0.0), (0.0, 0.01))
        frame = str(kw.get("frame", "ICRS"))
        handle.set_wcs_projection(
            ax._id,
            projection=code,
            crpix=(float(crpix[0]), float(crpix[1])),
            crval=(float(crval[0]), float(crval[1])),
            cd=cd,
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a"),
            sip_b=kw.get("sip_b"),
            sip_ap=kw.get("sip_ap"),
            sip_bp=kw.get("sip_bp"),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        if frame.upper().startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame.upper().startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return
    if p in ("ternary", "simplex"):
        from .ternary import init_ternary_axes

        init_ternary_axes(
            ax,
            scale=float(kw.get("scale", 1.0)),
            nticks=int(kw.get("nticks", 5)),
            grid=bool(kw.get("grid", True)),
            show_ticks=bool(kw.get("show_ticks", kw.get("ticks", True))),
            gridcolor=kw.get("gridcolor", kw.get("grid_color")),
            gridalpha=float(kw.get("gridalpha", kw.get("grid_alpha", 0.32))),
            edgecolor=kw.get("edgecolor", kw.get("edge_color")),
            tlabel=kw.get("tlabel", kw.get("alabel")),
            llabel=kw.get("llabel", kw.get("blabel")),
            rlabel=kw.get("rlabel", kw.get("clabel")),
            facecolor=kw.get("facecolor"),
        )
        return
    if p == "taylor":
        quadrant = _parse_taylor_quadrant(kw.get("quadrant", 1))
        std_max_val = kw.get("std_max")
        if std_max_val is None and kw.get("rlim") is not None:
            rlim_v = kw["rlim"]
            if isinstance(rlim_v, (Sequence, np.ndarray)) and len(rlim_v) == 2:
                std_max_val = rlim_v[1]
        taylor_extra: dict[str, Any] = {}
        ct = kw.get("corr_ticks", kw.get("corrticks"))
        if ct is not None:
            taylor_extra["corr_ticks"] = [float(v) for v in ct]
        if kw.get("theta_unit") is not None:
            taylor_extra["theta_unit"] = str(kw["theta_unit"])
        cl = kw.get("corr_label", kw.get("corrlabel"))
        if cl is not None:
            taylor_extra["corr_label"] = str(cl)
        handle.set_axes_projection_taylor(
            ax._id,
            quadrant=quadrant,
            std_max=float(std_max_val) if std_max_val is not None else None,
            ref_std=float(kw["ref_std"]) if kw.get("ref_std") is not None else None,
            show_rmsd=bool(kw.get("show_rmsd", True)),
            **taylor_extra,
        )
        return
    if p in ("2d", "cart", "cartesian", "cartesian2d", "rectilinear"):
        return
    if p == "geo" and kw.get("map_projection") is not None:
        mp_proj = kw.pop("map_projection")
        _apply_axes_projection(
            ax, handle, mp_proj, kw, elev, azim, distance, fov, orthographic
        )
        return
    if p in ("3d", "threed", "three"):
        ax._is_3d = True
        handle.set_axes_projection_3d(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            fov=kw.get("fov", fov),
            orthographic=_opt_bool(kw.get("orthographic", orthographic)),
        )
        return
    if p == "polar":
        handle.set_axes_projection_polar(ax._id)
        polar_kw: dict[str, Any] = {}
        t0 = kw.get("theta0_deg", kw.get("theta0", kw.get("theta_zero_location")))
        if t0 is not None:
            polar_kw["theta0_deg"] = _parse_polar_theta0(t0)
        td = kw.get("theta_dir", kw.get("thetadir", kw.get("theta_direction")))
        if td is not None:
            polar_kw["theta_dir"] = _parse_polar_thetadir(td)
        if kw.get("thetalim") is not None:
            polar_kw["thetalim"] = _coerce_f64_pair(kw["thetalim"], "thetalim")
        if kw.get("r0") is not None:
            polar_kw["r0"] = float(kw["r0"])
        rlp = kw.get("r_label_pos_deg", kw.get("rlabelpos", kw.get("r_label_position")))
        if rlp is not None:
            polar_kw["r_label_pos_deg"] = float(rlp)
        rb = kw.get("show_r_border", kw.get("rborder"))
        if rb is not None:
            polar_kw["show_r_border"] = bool(rb)
        rs = kw.get("r_scale_log", kw.get("rscale"))
        if rs is not None:
            polar_kw["r_scale_log"] = _parse_polar_rscale(rs)
        ts = kw.get("theta_step_deg", kw.get("thetastep", kw.get("theta_step")))
        if ts is not None:
            polar_kw["theta_step_deg"] = float(ts)
        tlab = kw.get("theta_label", kw.get("thetalabel"))
        if tlab is not None:
            polar_kw["theta_label"] = str(tlab)
        rlab = kw.get("r_label", kw.get("rlabel"))
        if rlab is not None:
            polar_kw["r_label"] = str(rlab)
        if polar_kw:
            handle.configure_polar(ax._id, **polar_kw)
        return
    if p in ("globe", "globe3d"):
        ax._is_3d = True
        handle.set_axes_projection_globe(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
        )
        return
    if p in _GEO_PROJECTION_ALIASES:
        geo_extra: dict[str, Any] = {}
        if kw.get("std_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["std_parallels"], "std_parallels"
            )
        elif kw.get("standard_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["standard_parallels"], "standard_parallels"
            )
        elif kw.get("lat_1") is not None and kw.get("lat_2") is not None:
            geo_extra["std_parallels"] = (float(kw["lat_1"]), float(kw["lat_2"]))
        if kw.get("satellite_height") is not None:
            geo_extra["satellite_height"] = float(kw["satellite_height"])
        if kw.get("lonlim") is not None:
            geo_extra["lonlim"] = _coerce_f64_pair(kw["lonlim"], "lonlim")
        if kw.get("latlim") is not None:
            geo_extra["latlim"] = _coerce_f64_pair(kw["latlim"], "latlim")
        if kw.get("boundinglat") is not None:
            geo_extra["boundinglat"] = float(kw["boundinglat"])
        if kw.get("lon_step") is not None:
            geo_extra["lon_step"] = float(kw["lon_step"])
        if kw.get("lat_step") is not None:
            geo_extra["lat_step"] = float(kw["lat_step"])
        sl = kw.get("show_labels", kw.get("labels"))
        if sl is not None:
            geo_extra["show_labels"] = bool(sl)
        sllon = kw.get("show_lon_labels", kw.get("lonlabels"))
        if sllon is not None:
            geo_extra["show_lon_labels"] = bool(sllon)
        sllat = kw.get("show_lat_labels", kw.get("latlabels"))
        if sllat is not None:
            geo_extra["show_lat_labels"] = bool(sllat)
        if kw.get("dms") is not None:
            geo_extra["dms"] = bool(kw["dms"])
        slakes = kw.get("show_lakes", kw.get("lakes"))
        if slakes is not None:
            geo_extra["show_lakes"] = bool(slakes)
        rb = kw.get("round_boundary", kw.get("round"))
        if rb is not None:
            geo_extra["round_boundary"] = bool(rb)
        if kw.get("show_minor_graticules") is not None:
            geo_extra["show_minor_graticules"] = bool(kw["show_minor_graticules"])
        if kw.get("coast_color") is not None:
            geo_extra["coast_color"] = _coerce_color_arg(kw["coast_color"])
        if kw.get("border_color") is not None:
            geo_extra["border_color"] = _coerce_color_arg(kw["border_color"])
        if kw.get("river_color") is not None:
            geo_extra["river_color"] = _coerce_color_arg(kw["river_color"])
        if kw.get("lake_color") is not None:
            geo_extra["lake_color"] = _coerce_color_arg(kw["lake_color"])
        sib = kw.get("show_innerborders", kw.get("innerborders"))
        if isinstance(sib, str):
            if sib.strip().lower() in ("none", "false", ""):
                geo_extra["show_innerborders"] = False
            else:
                geo_extra["show_innerborders"] = True
                if kw.get("innerborders_color", kw.get("innerborderscolor")) is None:
                    geo_extra["innerborders_color"] = _coerce_color_arg(sib)
        elif sib is not None:
            geo_extra["show_innerborders"] = bool(sib)
        ibc = kw.get("innerborders_color", kw.get("innerborderscolor"))
        if ibc is not None:
            geo_extra["innerborders_color"] = _coerce_color_arg(ibc)
        if kw.get("pole_lon") is not None:
            geo_extra["pole_lon"] = float(kw["pole_lon"])
        if kw.get("pole_lat") is not None:
            geo_extra["pole_lat"] = float(kw["pole_lat"])
        if kw.get("central_rotated_lon") is not None:
            geo_extra["central_rotated_lon"] = float(kw["central_rotated_lon"])
        if kw.get("zone") is not None:
            geo_extra["zone"] = int(kw["zone"])
        if kw.get("southern") is not None:
            geo_extra["southern"] = bool(kw["southern"])
        if kw.get("std_parallel") is not None:
            geo_extra["std_parallel"] = float(kw["std_parallel"])
        if kw.get("azimuth_deg") is not None:
            geo_extra["azimuth_deg"] = float(kw["azimuth_deg"])
        if kw.get("lon1") is not None:
            geo_extra["lon1"] = float(kw["lon1"])
        if kw.get("lat1") is not None:
            geo_extra["lat1"] = float(kw["lat1"])
        if kw.get("lon2") is not None:
            geo_extra["lon2"] = float(kw["lon2"])
        if kw.get("lat2") is not None:
            geo_extra["lat2"] = float(kw["lat2"])

        center_lon_val = kw.get(
            "center_lon", kw.get("lon_0", kw.get("central_longitude"))
        )
        center_lat_val = kw.get(
            "center_lat", kw.get("lat_0", kw.get("central_latitude"))
        )
        handle.set_axes_projection_geo(
            ax._id,
            projection=_GEO_PROJECTION_ALIASES[p],
            center_lon=float(center_lon_val) if center_lon_val is not None else None,
            center_lat=float(center_lat_val) if center_lat_val is not None else None,
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
            **geo_extra,
        )
        return
    from .rosti import rosti_error as _rosti_error

    raise ValueError(
        _rosti_error(
            "projection",
            f"Unknown projection {proj!r}; expected '2d', '3d', 'polar', 'taylor', 'ternary', 'wcs'/'astro', or one of {available_geo_projections()}",
            value=proj,
            candidates=[
                "2d",
                "3d",
                "polar",
                "taylor",
                "ternary",
                "wcs",
                "astro",
                *available_geo_projections(),
            ],
        )
    )


@overload
def subplots(
    nrows: Literal[1] = 1,
    ncols: Literal[1] = 1,
    *,
    array: None = None,
    squeeze: Literal[True] = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: Literal[False],
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Sequence[Any] | np.ndarray[Any, Any],
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Sequence[Any] | np.ndarray[Any, Any] | GridSpec,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: _MultiPanelCount,
    ncols: int = 1,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: int,
    ncols: _MultiPanelCount,
    *,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    *,
    nrows: int = 1,
    ncols: _MultiPanelCount,
    array: None = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, SubplotGrid]: ...


@overload
def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes | SubplotGrid]: ...


def subplots(
    nrows: Any = 1,
    ncols: int = 1,
    *,
    array: Any = None,
    squeeze: bool = True,
    width_ratios: Sequence[float] | None = None,
    wratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    refnum: int | None = None,
    ref: int | None = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    sharexlimits: Any = None,
    sharexlabels: Any = None,
    sharexticklabels: Any = None,
    shareylimits: Any = None,
    shareylabels: Any = None,
    shareyticklabels: Any = None,
    span: bool | int | None = None,
    spanx: bool | int = True,
    spany: bool | int = True,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    proj: Any = None,
    projection: Any = None,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None = None,
    subplot_kw: dict[str, Any] | None = None,
    gridspec_kw: dict[str, Any] | None = None,
    subplotpars: Any = None,
    basemap: Any = None,
    elev: float | None = None,
    azim: float | None = None,
    distance: float | None = None,
    fov: float | None = None,
    orthographic: bool | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    tight: bool | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    order: str | None = None,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes | SubplotGrid]:
    """Create a figure and a grid (or mosaic array) of subplots with UltraPlot defaults.

    Parameters
    ----------
    nrows : int, 2D array, or GridSpec, default 1
        Number of rows, a 2D integer/string mosaic array, or a ``GridSpec``.
    ncols : int, default 1
        Number of columns (ignored when ``nrows`` or ``array`` is a mosaic).
    array : 2D sequence, optional
        Explicit mosaic specification (e.g. ``[[1, 1], [2, 3]]``).
    squeeze : bool, default True
        When ``True``, a single subplot returns ``(fig, ax)``; when ``False``,
        always returns ``(fig, SubplotGrid)``.
    refwidth, refaspect, figsize, journal : float, str, or tuple, optional
        Sizing controls (e.g. ``refwidth=3.0``, ``journal="nat2"``).
    share, sharex, sharey : bool, int (0..4), or str, optional
        Axis sharing level across rows/columns.
    proj : str, Proj, dict, or sequence, optional
        Projection(s) such as ``"polar"``, ``"3d"``, ``"ternary"``, ``"robinson"``, ``"ortho"``.
    abc : bool or str, optional
        Auto-label subplots (e.g. ``True``, ``"a."``, ``"(a)"``).

    Returns
    -------
    tuple[Figure, Axes] or tuple[Figure, SubplotGrid]
        ``(fig, ax)`` for a single subplot when ``squeeze=True``, otherwise ``(fig, axs)``.

    Example
    -------
    >>> fig, ax = plt.subplots()
    >>> fig, axs = plt.subplots(1, 2, share=True, abc="a.")
    """
    from .gridspec import GridSpec

    if array is not None:
        nrows = array

    if width_ratios is None and wratios is not None:
        width_ratios = wratios
    if height_ratios is None and hratios is not None:
        height_ratios = hratios
    if refwidth is None and axwidth is not None:
        refwidth = axwidth
    if refheight is None and axheight is not None:
        refheight = axheight
    if refnum is None and ref is not None:
        refnum = ref
    if suptitle is None and figtitle is not None:
        suptitle = figtitle
    if toplabels is None and collabels is not None:
        toplabels = collabels
    if leftlabels is None and rowlabels is not None:
        leftlabels = rowlabels
    if innerpad is None and pad is not None:
        innerpad = pad
    if align is None and (alignx is not None or aligny is not None):
        align = bool(alignx) if alignx is not None else bool(aligny)

    if isinstance(gridspec_kw, dict):
        if width_ratios is None and "width_ratios" in gridspec_kw:
            width_ratios = gridspec_kw["width_ratios"]
        if height_ratios is None and "height_ratios" in gridspec_kw:
            height_ratios = gridspec_kw["height_ratios"]
        if wspace is None and "wspace" in gridspec_kw:
            wspace = gridspec_kw["wspace"]
        if hspace is None and "hspace" in gridspec_kw:
            hspace = gridspec_kw["hspace"]
        if left is None and "left" in gridspec_kw:
            left = gridspec_kw["left"]
        if right is None and "right" in gridspec_kw:
            right = gridspec_kw["right"]
        if top is None and "top" in gridspec_kw:
            top = gridspec_kw["top"]
        if bottom is None and "bottom" in gridspec_kw:
            bottom = gridspec_kw["bottom"]

    if isinstance(nrows, GridSpec):
        gs_kw = nrows.to_subplots_kwargs()
        nrows = gs_kw["nrows"]
        ncols = gs_kw["ncols"]
        if width_ratios is None:
            width_ratios = gs_kw.get("width_ratios")
        if height_ratios is None:
            height_ratios = gs_kw.get("height_ratios")
        if wspace is None and space is None:
            wspace = gs_kw.get("wspace")
        if hspace is None and space is None:
            hspace = gs_kw.get("hspace")
        if left is None:
            left = gs_kw.get("left")
        if right is None:
            right = gs_kw.get("right")
        if top is None:
            top = gs_kw.get("top")
        if bottom is None:
            bottom = gs_kw.get("bottom")

    eff_dpi = float(dpi) if dpi is not None else float(rc["dpi"])
    eff_theme = theme if theme is not None else str(rc["theme"])

    raw_sx = (
        share_x if share_x is not None else (sharex if sharex is not None else share)
    )
    raw_sy = (
        share_y if share_y is not None else (sharey if sharey is not None else share)
    )
    if raw_sx is None and rc.is_explicit("subplots.share"):
        raw_sx = rc["subplots.share"]
    if raw_sy is None and rc.is_explicit("subplots.share"):
        raw_sy = rc["subplots.share"]
    sx_mode, sx_lvl = _parse_share_arg(raw_sx)
    sy_mode, sy_lvl = _parse_share_arg(raw_sy)

    spx = (
        bool(span_x)
        if span_x is not None
        else (bool(span) if span is not None else bool(spanx))
    )
    spy = (
        bool(span_y)
        if span_y is not None
        else (bool(span) if span is not None else bool(spany))
    )
    eff_abc = abc if abc is not None else rc["abc"]
    eff_abcloc = (
        abcloc
        if abcloc is not None
        else (abc_loc if abc_loc is not None else str(rc["abcloc"]))
    )

    is_mosaic = not isinstance(nrows, (int, np.integer))
    mosaic_ids: list[int] | None = None
    mosaic_cells: list[tuple[int, int, int, int]] | None = None

    if is_mosaic:
        grid_rows, grid_cols, mosaic_cells, mosaic_ids = _parse_mosaic_array(nrows)
    else:
        grid_rows = int(nrows)
        grid_cols = int(ncols)

    wr_list = (
        [float(v) for v in width_ratios]
        if width_ratios is not None
        else [1.0] * grid_cols
    )
    hr_list = (
        [float(v) for v in height_ratios]
        if height_ratios is not None
        else [1.0] * grid_rows
    )

    ref_num_val = 1 if refnum is None else int(refnum)
    if is_mosaic:
        assert mosaic_cells is not None and mosaic_ids is not None
        if ref_num_val in mosaic_ids:
            ref_idx = mosaic_ids.index(ref_num_val)
        elif 1 <= ref_num_val <= len(mosaic_cells):
            ref_idx = ref_num_val - 1
        else:
            raise ValueError(
                f"refnum={ref_num_val} out of range for mosaic subplots {mosaic_ids}"
            )
        rr, cc, rspan, cspan = mosaic_cells[ref_idx]
        wr_span = sum(wr_list[cc : cc + cspan])
        hr_span = sum(hr_list[rr : rr + rspan])
    else:
        if not (1 <= ref_num_val <= grid_rows * grid_cols):
            raise ValueError(
                f"refnum={ref_num_val} out of range for ({grid_rows}, {grid_cols}) grid"
            )
        ref_r = (ref_num_val - 1) // grid_cols
        ref_c = (ref_num_val - 1) % grid_cols
        wr_span = wr_list[ref_c] if ref_c < len(wr_list) else 1.0
        hr_span = hr_list[ref_r] if ref_r < len(hr_list) else 1.0

    eff_proj_preview = proj if proj is not None else projection
    if eff_proj_preview is None and subplot_kw is not None:
        eff_proj_preview = subplot_kw.get("proj", subplot_kw.get("projection"))
    ref_proj_item: Any = None
    if eff_proj_preview is not None:
        if (
            isinstance(eff_proj_preview, (str, Proj))
            or _extract_astropy_wcs_params(eff_proj_preview) is not None
            or _extract_cartopy_crs_params(eff_proj_preview) is not None
        ):
            ref_proj_item = eff_proj_preview
        elif isinstance(eff_proj_preview, dict):
            ref_proj_item = eff_proj_preview.get(ref_num_val)
        elif isinstance(eff_proj_preview, Sequence) and not isinstance(
            eff_proj_preview, (str, bytes)
        ):
            r_seq_idx = ref_idx if is_mosaic else (ref_num_val - 1)
            if 0 <= r_seq_idx < len(eff_proj_preview):
                ref_proj_item = eff_proj_preview[r_seq_idx]

    rw_explicit = ref_width_in if ref_width_in is not None else refwidth
    rw_in = _coerce_unit_in(rw_explicit)
    rh_in = _coerce_unit_in(refheight)
    ra_explicit = (
        refaspect
        if refaspect is not None
        else (ref_aspect if ref_aspect is not None else aspect)
    )
    ra_val = float(ra_explicit) if ra_explicit is not None else None
    default_ref_aspect = _default_proj_aspect(ref_proj_item)
    target_ref_aspect = ra_val if ra_val is not None else default_ref_aspect

    # Rust computes `col_w[c] = ref_w * wr[c]` and `row_h[r] = (ref_w / ref_aspect) * hr[r]`.
    # For a reference subplot spanning `(wr_span, hr_span)`, its width/height ratio is
    # `ref_aspect * (wr_span / hr_span)`, so to achieve `target_ref_aspect` on the reference
    # subplot we pass `eff_ra = target_ref_aspect * (hr_span / wr_span)`.
    span_ratio_hw = hr_span / max(wr_span, 1e-12)

    if rw_in is not None and rh_in is not None:
        base_ref_w = rw_in / wr_span
        base_ref_h = rh_in / hr_span
        eff_ra: float | None = base_ref_w / base_ref_h
        target_ref_aspect = rw_in / max(rh_in, 1e-12)
    elif rh_in is not None:
        base_ref_h = rh_in / hr_span
        eff_ra = target_ref_aspect * span_ratio_hw
        base_ref_w = base_ref_h * eff_ra
    elif rw_in is not None:
        base_ref_w = rw_in / wr_span
        eff_ra = target_ref_aspect * span_ratio_hw
    else:
        base_ref_w = float(rc["refwidth"]) / wr_span
        eff_ra = target_ref_aspect * span_ratio_hw

    sz_raw = size_in if size_in is not None else figsize
    sz_w = _coerce_unit_in(sz_raw[0]) if sz_raw is not None else None
    sz_h = _coerce_unit_in(sz_raw[1]) if sz_raw is not None else None
    if (
        sz_raw is None
        and figwidth is None
        and figheight is None
        and rw_in is None
        and rh_in is None
        and journal is None
    ):
        quarto_mod = sys.modules.get("plotato.quarto")
        q_w, q_h = (
            quarto_mod._quarto_figure_size() if quarto_mod is not None else (None, None)
        )
        if q_w is not None or q_h is not None:
            if q_w is not None:
                sz_w = _coerce_unit_in(q_w)
            if q_h is not None:
                sz_h = _coerce_unit_in(q_h)
        elif rc.is_explicit("figure.figsize"):
            rc_fs = rc.get("figure.figsize")
            if isinstance(rc_fs, (list, tuple)) and len(rc_fs) == 2:
                sz_w = _coerce_unit_in(rc_fs[0])
                sz_h = _coerce_unit_in(rc_fs[1])
    rust_journal_preset: tuple[str, float, float | None] | None = None
    if journal is not None:
        jkey = str(journal).strip().lower()
        try:
            jp_info = _journal_preset_info(
                str(journal),
                columns=float(columns),
                aspect=ra_val,
            )
            rust_journal_preset = (str(journal), float(columns), ra_val)
            if figwidth is None and sz_w is None:
                sz_w = float(jp_info["width_in"])
            if dpi is None:
                eff_dpi = float(jp_info["dpi"])
        except ValueError as jp_err:
            if "unknown journal preset" in str(jp_err).lower():
                if jkey in JOURNAL_SIZES:
                    if figwidth is None and sz_w is None:
                        sz_w = JOURNAL_SIZES[jkey]
                else:
                    raise ValueError(
                        f"Unknown journal {journal!r}; expected one of {available_journals()} "
                        f"(or UltraPlot width presets {sorted(JOURNAL_SIZES)})"
                    ) from jp_err
            else:
                raise
    if figwidth is not None:
        sz_w = _coerce_unit_in(figwidth)
    if figheight is not None:
        sz_h = _coerce_unit_in(figheight)

    if sz_w is not None and sz_h is None:
        sum_wr = sum(wr_list)
        sum_hr = sum(hr_list)
        if rh_in is not None:
            sz_h = sum_hr * (rh_in / hr_span) + 0.6
        else:
            a = eff_ra if eff_ra is not None else 1.0
            sz_h = sz_w * (sum_hr / sum_wr) / a
    elif sz_h is not None and sz_w is None:
        sum_wr = sum(wr_list)
        sum_hr = sum(hr_list)
        if rw_in is not None:
            sz_w = sum_wr * (rw_in / wr_span) + 0.6
        else:
            a = eff_ra if eff_ra is not None else 1.0
            sz_w = sz_h * (sum_wr / sum_hr) * a

    final_size_in = (
        (float(sz_w), float(sz_h)) if (sz_w is not None and sz_h is not None) else None
    )

    eff_align_row_titles = bool(align_row_titles) or bool(align)

    if is_mosaic:
        assert mosaic_cells is not None
        handle = FigureHandle.from_mosaic(
            nrows=grid_rows,
            ncols=grid_cols,
            cells=mosaic_cells,
            width_ratios=[float(v) for v in width_ratios]
            if width_ratios is not None
            else None,
            height_ratios=[float(v) for v in height_ratios]
            if height_ratios is not None
            else None,
            ref_width_in=float(base_ref_w),
            ref_aspect=float(eff_ra) if eff_ra is not None else None,
            share_x=sx_mode,
            share_y=sy_mode,
            span_x=spx,
            span_y=spy,
            size_in=final_size_in,
            dpi=eff_dpi,
            theme_name=eff_theme,
            align_row_titles=eff_align_row_titles,
        )
        fig = Figure(
            handle,
            nrows=grid_rows,
            ncols=grid_cols,
            backend=backend,
            cells=mosaic_cells,
        )
    else:
        handle = FigureHandle.subplots(
            nrows=grid_rows,
            ncols=grid_cols,
            width_ratios=[float(v) for v in width_ratios]
            if width_ratios is not None
            else None,
            height_ratios=[float(v) for v in height_ratios]
            if height_ratios is not None
            else None,
            ref_width_in=float(base_ref_w),
            ref_aspect=float(eff_ra) if eff_ra is not None else None,
            share_x=sx_mode,
            share_y=sy_mode,
            span_x=spx,
            span_y=spy,
            size_in=final_size_in,
            dpi=eff_dpi,
            theme_name=eff_theme,
            align_row_titles=eff_align_row_titles,
        )
        fig = Figure(handle, nrows=grid_rows, ncols=grid_cols, backend=backend)

    if rust_journal_preset is not None:
        j_name, j_cols, j_aspect = rust_journal_preset
        handle.apply_journal_preset(j_name, columns=j_cols, aspect=j_aspect)
        if final_size_in is not None and (
            size_in is not None
            or figsize is not None
            or figwidth is not None
            or figheight is not None
        ):
            handle.set_size_in(final_size_in[0], final_size_in[1])
        if dpi is not None:
            handle.set_dpi(eff_dpi)
        if theme is not None:
            handle.set_theme(eff_theme)

    # Resolve text_mode precedence: explicit kwarg > rc["text.usetypst"] > rc["text.mode"]
    if text_mode is not None:
        fig.set_text_mode(text_mode)
    elif bool(rc.get("text.usetypst", False)):
        handle.set_text_mode("typst")
    else:
        rc_tm = str(rc.get("text.mode", "mathtext")).strip().lower()
        if rc_tm != "mathtext":
            handle.set_text_mode(rc_tm)

    if typst_preamble is not None:
        fig.set_typst_preamble(typst_preamble)
    else:
        rc_pre = rc.get("text.typst.preamble", "")
        if isinstance(rc_pre, str) and rc_pre.strip():
            handle.set_typst_preamble(rc_pre)

    fig._refnum = ref_num_val
    fig._dpi = float(eff_dpi)
    fig._refaspect_target = float(target_ref_aspect)
    fig._refaspect_explicit = ra_val is not None
    if rh_in is not None and rh_in > 0.0:
        fig._refheight_target = float(rh_in)
    if (
        rw_explicit is not None
        and size_in is None
        and figsize is None
        and figwidth is None
    ):
        rw_in_val = _coerce_unit_in(rw_explicit)
        if rw_in_val is not None and rw_in_val > 0.0:
            fig._refwidth_target = float(rw_in_val)
    fig._layout_options = {
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "tight": tight,
        "align": bool(align) if align is not None else None,
        "includepanels": bool(includepanels) if includepanels is not None else None,
        "order": order,
    }

    # Wire explicit `rc` overrides, 5-level share levels, grid spacing, and super-labels.
    ov = rc.to_theme_override()
    custom_cycle_colors: list[str] | None = None
    if ov and "cycle" in ov and not isinstance(ov["cycle"], str):
        raw_cyc = ov.pop("cycle")
        try:
            custom_cycle_colors = Cycle(raw_cyc).to_plotato_cycle()
        except Exception:
            if isinstance(raw_cyc, (list, tuple)):
                custom_cycle_colors = [str(c) for c in raw_cyc]
    if ov:
        handle.set_theme_override(ov)
    if custom_cycle_colors:
        for _ax in fig._axes:
            _ax.set_prop_cycle(custom_cycle_colors)
    eff_sx_lvl = None if (sx_lvl == 0 and spx) else sx_lvl
    eff_sy_lvl = None if (sy_lvl == 0 and spy) else sy_lvl
    if eff_sx_lvl is not None or eff_sy_lvl is not None:
        handle.set_share_levels(eff_sx_lvl, eff_sy_lvl)

    eff_wspace = (
        wspace
        if wspace is not None
        else (
            space
            if space is not None
            else (
                innerpad
                if innerpad is not None
                else (
                    rc["subplots.wspace"] if rc.is_explicit("subplots.wspace") else None
                )
            )
        )
    )
    eff_hspace = (
        hspace
        if hspace is not None
        else (
            space
            if space is not None
            else (
                innerpad
                if innerpad is not None
                else (
                    rc["subplots.hspace"] if rc.is_explicit("subplots.hspace") else None
                )
            )
        )
    )
    ws_pt = _coerce_spacing_pt(eff_wspace)
    hs_pt = _coerce_spacing_pt(eff_hspace)
    op_pt = _coerce_spacing_pt(outerpad)
    ip_pt = _coerce_spacing_pt(innerpad)
    pp_pt = _coerce_spacing_pt(panelpad)
    l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
    r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
    t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
    b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
    eff_align_labels = bool(align) if align is not None else None
    if any(
        v is not None
        for v in (
            ws_pt,
            hs_pt,
            l_pt,
            r_pt,
            t_pt,
            b_pt,
            op_pt,
            ip_pt,
            pp_pt,
            eff_align_labels,
        )
    ):
        handle.set_grid_spacing(
            wspace_pt=ws_pt,
            hspace_pt=hs_pt,
            left_pad_pt=l_pt,
            right_pad_pt=r_pt,
            top_pad_pt=t_pt,
            bottom_pad_pt=b_pt,
            align_labels=eff_align_labels,
            outer_pad_pt=op_pt,
            inner_pad_pt=ip_pt,
            panel_pad_pt=pp_pt,
        )

    if any(v is not None for v in (leftlabels, rightlabels, toplabels, bottomlabels)):
        handle.set_grid_super_labels(
            left=_coerce_label_list(leftlabels),
            right=_coerce_label_list(rightlabels),
            top=_coerce_label_list(toplabels),
            bottom=_coerce_label_list(bottomlabels),
        )

    # Apply explicit rc defaults (`grid`, `cycle`, `facecolor`) before projection overrides.
    rc_fmt: dict[str, Any] = {}
    if rc.is_explicit("grid"):
        rc_fmt["grid"] = bool(rc["grid"])
    if rc.is_explicit("cycle"):
        rc_fmt["cycle"] = resolve_cycle_spec(rc["cycle"])
    if rc.is_explicit("facecolor"):
        rc_fmt["facecolor"] = str(rc["facecolor"])
    if rc_fmt:
        for ax in fig._axes:
            ax.format(**rc_fmt)

    eff_proj = proj if proj is not None else projection
    if eff_proj is None and subplot_kw is not None:
        eff_proj = subplot_kw.get("proj", subplot_kw.get("projection"))
    eff_proj_kw = proj_kw
    if eff_proj_kw is None and subplot_kw is not None:
        extra_kw = {
            k: v for k, v in subplot_kw.items() if k not in ("projection", "proj")
        }
        if extra_kw:
            eff_proj_kw = extra_kw

    if eff_proj is not None:
        subplot_nums = (
            mosaic_ids if mosaic_ids is not None else list(range(1, len(fig._axes) + 1))
        )

        def _kw_for(idx: int, num: int) -> dict[str, Any] | None:
            if eff_proj_kw is None:
                return None
            if isinstance(eff_proj_kw, dict):
                if eff_proj_kw and all(
                    isinstance(k, (int, np.integer)) for k in eff_proj_kw.keys()
                ):
                    return eff_proj_kw.get(num)
                return eff_proj_kw
            if isinstance(eff_proj_kw, Sequence) and not isinstance(
                eff_proj_kw, (str, bytes)
            ):
                return eff_proj_kw[idx]
            return None

        if (
            isinstance(eff_proj, (str, Proj))
            or _extract_astropy_wcs_params(eff_proj) is not None
            or _extract_cartopy_crs_params(eff_proj) is not None
        ):
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                _apply_axes_projection(
                    ax,
                    handle,
                    eff_proj,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )
        elif isinstance(eff_proj, dict):
            valid_nums = set(subplot_nums)
            for k in eff_proj.keys():
                if not isinstance(k, (int, np.integer)) or int(k) not in valid_nums:
                    raise ValueError(
                        f"proj dict key {k!r} is invalid; expected 1-based subplot ID in {sorted(valid_nums)}"
                    )
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                p_item = eff_proj.get(num)
                if p_item is not None:
                    _apply_axes_projection(
                        ax,
                        handle,
                        p_item,
                        _kw_for(idx, num),
                        elev,
                        azim,
                        distance,
                        fov,
                        orthographic,
                    )
        else:
            proj_list = list(eff_proj)
            if len(proj_list) != len(fig._axes):
                raise ValueError(
                    f"projection sequence length ({len(proj_list)}) != axes count ({len(fig._axes)})"
                )
            if isinstance(eff_proj_kw, Sequence) and not isinstance(
                eff_proj_kw, (str, bytes)
            ):
                if len(eff_proj_kw) != len(fig._axes):
                    raise ValueError(
                        f"proj_kw sequence length ({len(eff_proj_kw)}) != axes count ({len(fig._axes)})"
                    )
            for idx, (ax, num, p_item) in enumerate(
                zip(fig._axes, subplot_nums, proj_list)
            ):
                _apply_axes_projection(
                    ax,
                    handle,
                    p_item,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )

    if suptitle is not None:
        handle.set_suptitle(str(suptitle))
    if (
        eff_abc is not None
        and eff_abc is not False
        and not (isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 0)
    ):
        if eff_abc is True or (
            isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 1
        ):
            handle.set_abc("a", eff_abcloc)
        else:
            handle.set_abc(str(eff_abc), eff_abcloc)

    if kwargs:
        fig.format(**kwargs)

    if squeeze and len(fig._axes) == 1:
        return fig, fig._axes[0]
    return fig, fig.subplotgrid


def figure(
    *,
    figsize: tuple[Any, Any] | None = None,
    size_in: tuple[Any, Any] | None = None,
    dpi: float | None = None,
    theme: str | None = None,
    backend: BackendName | str | None = None,
    suptitle: str | None = None,
    figtitle: str | None = None,
    suptitlesize: Any = None,
    journal: str | None = None,
    columns: float = 1.0,
    figwidth: float | str | None = None,
    figheight: float | str | None = None,
    refwidth: float | str | None = None,
    ref_width_in: float | str | None = None,
    axwidth: float | str | None = None,
    refheight: float | str | None = None,
    axheight: float | str | None = None,
    refaspect: float | None = None,
    ref_aspect: float | None = None,
    aspect: float | None = None,
    ref: int | None = None,
    refnum: int | None = None,
    wratios: Sequence[float] | None = None,
    hratios: Sequence[float] | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    wspace: Any = None,
    hspace: Any = None,
    space: Any = None,
    left: Any = None,
    right: Any = None,
    top: Any = None,
    bottom: Any = None,
    leftlabels: Any = None,
    rightlabels: Any = None,
    toplabels: Any = None,
    bottomlabels: Any = None,
    collabels: Any = None,
    rowlabels: Any = None,
    share: bool | int | str | None = None,
    sharex: bool | int | str | None = None,
    sharey: bool | int | str | None = None,
    share_x: bool | int | str | None = None,
    share_y: bool | int | str | None = None,
    span: bool | int | None = None,
    spanx: bool | int | None = None,
    spany: bool | int | None = None,
    span_x: bool | int | None = None,
    span_y: bool | int | None = None,
    align: bool | int | None = None,
    alignx: bool | int | None = None,
    aligny: bool | int | None = None,
    includepanels: bool | None = None,
    tight: bool | None = None,
    outerpad: Any = None,
    innerpad: Any = None,
    panelpad: Any = None,
    pad: Any = None,
    wequal: bool | None = None,
    hequal: bool | None = None,
    abc: bool | int | str | None = None,
    abcloc: str | None = None,
    abc_loc: str | None = None,
    align_row_titles: bool = False,
    text_mode: str | None = None,
    typst_preamble: str | None = None,
    **kwargs: Any,
) -> Figure:
    """Create a standalone ``Figure`` storing UltraPlot layout defaults for later subplots.

    Parameters
    ----------
    figsize, refwidth, refaspect, journal : float, str, or tuple, optional
        Figure or reference subplot sizing (e.g. ``refwidth=2.5``, ``journal="nat1"``).
    dpi : float, optional
        Default output resolution in dots per inch.
    theme : str, optional
        Named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
    backend : BackendName, optional
        Default rendering backend for this figure.
    share, span, abc : bool, int, or str, optional
        Layout sharing, spanning labels, and panel label defaults passed to ``fig.subplots()``.

    Returns
    -------
    Figure
        Configured figure ready for ``fig.subplots(...)`` or ``fig.add_subplot(...)``.

    Example
    -------
    >>> fig = plt.figure(refwidth=2.8, share=True)
    >>> axs = fig.subplots(1, 2)
    """
    eff_refnum = refnum if refnum is not None else ref
    eff_refwidth = refwidth if refwidth is not None else axwidth
    eff_refheight = refheight if refheight is not None else axheight
    eff_suptitle = suptitle if suptitle is not None else figtitle
    eff_toplabels = toplabels if toplabels is not None else collabels
    eff_leftlabels = leftlabels if leftlabels is not None else rowlabels

    stored_defaults: dict[str, Any] = {}
    candidate_defaults: dict[str, Any] = {
        "figsize": figsize,
        "size_in": size_in,
        "dpi": dpi,
        "theme": theme,
        "backend": backend,
        "suptitle": eff_suptitle,
        "suptitlesize": suptitlesize,
        "journal": journal,
        "columns": columns if journal is not None else None,
        "figwidth": figwidth,
        "figheight": figheight,
        "refwidth": eff_refwidth,
        "ref_width_in": ref_width_in,
        "refheight": eff_refheight,
        "refaspect": refaspect,
        "ref_aspect": ref_aspect,
        "aspect": aspect,
        "refnum": eff_refnum,
        "width_ratios": width_ratios if width_ratios is not None else wratios,
        "height_ratios": height_ratios if height_ratios is not None else hratios,
        "wspace": wspace,
        "hspace": hspace,
        "space": space,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "leftlabels": eff_leftlabels,
        "rightlabels": rightlabels,
        "toplabels": eff_toplabels,
        "bottomlabels": bottomlabels,
        "share": share,
        "sharex": sharex,
        "sharey": sharey,
        "share_x": share_x,
        "share_y": share_y,
        "span": span,
        "spanx": spanx,
        "spany": spany,
        "span_x": span_x,
        "span_y": span_y,
        "align": align,
        "alignx": alignx,
        "aligny": aligny,
        "includepanels": includepanels,
        "tight": tight,
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "abc": abc,
        "abcloc": abcloc,
        "abc_loc": abc_loc,
        "align_row_titles": align_row_titles if align_row_titles else None,
        "text_mode": text_mode,
        "typst_preamble": typst_preamble,
    }
    for k, v in candidate_defaults.items():
        if v is not None:
            stored_defaults[k] = v

    # Create the initial 1x1 canvas using only 1x1-safe kwargs (deferring multi-cell
    # refnum / width_ratios / height_ratios to fig.subplots() / fig.add_subplot()).
    fig, _ = subplots(
        nrows=1,
        ncols=1,
        figsize=figsize,
        size_in=size_in,
        dpi=dpi,
        theme=theme,
        backend=backend,
        suptitle=eff_suptitle,
        suptitlesize=suptitlesize,
        journal=journal,
        columns=columns,
        figwidth=figwidth,
        figheight=figheight,
        refwidth=eff_refwidth,
        ref_width_in=ref_width_in,
        refheight=eff_refheight,
        refaspect=refaspect,
        ref_aspect=ref_aspect,
        aspect=aspect,
        wspace=wspace,
        hspace=hspace,
        space=space,
        left=left,
        right=right,
        top=top,
        bottom=bottom,
        leftlabels=eff_leftlabels,
        rightlabels=rightlabels,
        toplabels=eff_toplabels,
        bottomlabels=bottomlabels,
        share=share,
        sharex=sharex,
        sharey=sharey,
        share_x=share_x,
        share_y=share_y,
        span=span,
        spanx=True if spanx is None else spanx,
        spany=True if spany is None else spany,
        span_x=span_x,
        span_y=span_y,
        align=align,
        alignx=alignx,
        aligny=aligny,
        includepanels=includepanels,
        tight=tight,
        outerpad=outerpad,
        innerpad=innerpad,
        panelpad=panelpad,
        pad=pad,
        wequal=wequal,
        hequal=hequal,
        abc=abc,
        abcloc=abcloc,
        abc_loc=abc_loc,
        align_row_titles=align_row_titles,
        text_mode=text_mode,
        typst_preamble=typst_preamble,
    )
    fig._figure_defaults = stored_defaults
    fig._is_fresh_figure = True
    if eff_refnum is not None:
        fig._refnum = int(eff_refnum)
    if kwargs:
        fig._figure_defaults.update(kwargs)
    return fig


def subplot(*args: Any, **kwargs: Any) -> Axes | tuple[Figure, Axes]:
    """Create a figure/grid and return `(fig, ax)` when called with no positional args, or the requested `Axes` for `subplot(221)` / `subplot(2, 2, 1)`."""
    if not args:
        fig, ax = subplots(nrows=1, ncols=1, **kwargs)
        assert isinstance(ax, Axes)
        return fig, ax
    if len(args) == 1:
        pos = int(args[0])
        if 100 <= pos <= 999:
            nrows = pos // 100
            ncols = (pos // 10) % 10
            index = pos % 10
        else:
            nrows, ncols, index = 1, max(1, pos), pos
    elif len(args) == 3:
        nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
    else:
        raise TypeError(
            f"subplot() expected 0, 1, or 3 positional arguments, got {len(args)}"
        )

    if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
        raise ValueError(f"Invalid subplot specification ({nrows}, {ncols}, {index})")

    _, out = subplots(nrows=nrows, ncols=ncols, **kwargs)
    if isinstance(out, Axes):
        return out
    return out.flat[index - 1]


def close(fig: Any = None) -> None:
    """Close a figure (and any open live viewer window) and release the current-figure reference."""
    global _CURRENT_FIGURE
    if fig is None or fig == "all":
        target = _CURRENT_FIGURE
        _CURRENT_FIGURE = None
        if target is not None:
            target.close()
        return None
    if isinstance(fig, Figure):
        fig.close()
        return None
    if fig is _CURRENT_FIGURE:
        _CURRENT_FIGURE = None
    return None


def legend(*args: Any, **kwargs: Any) -> Any:
    """Top-level legend helper forwarding to the passed or most recently created `Figure` / `Axes`."""
    if args and isinstance(args[0], (Figure, Axes)):
        return args[0].legend(*args[1:], **kwargs)
    if _CURRENT_FIGURE is None:
        fig = figure()
        return fig.legend(*args, **kwargs)
    return _CURRENT_FIGURE.legend(*args, **kwargs)


legend._resolve_country_geometry = _legend_resolve_country_geometry  # type: ignore[attr-defined]


def _make_proj_constructor(canonical_name: str, display_name: str):
    def _ctor(*args: Any, **kwargs: Any) -> Proj:
        if args:
            if (
                len(args) == 1
                and "central_longitude" not in kwargs
                and "lon_0" not in kwargs
            ):
                kwargs["central_longitude"] = args[0]
            else:
                raise TypeError(
                    f"{display_name}() accepts at most 1 positional argument (central_longitude), got {len(args)}"
                )
        return Proj(canonical_name, **kwargs)

    _ctor.__name__ = display_name
    _ctor.__qualname__ = display_name
    _ctor.__doc__ = (
        f"Return a `Proj({canonical_name!r}, **kwargs)` specification ({display_name})."
    )
    return _ctor


PlateCarree = _make_proj_constructor("platecarree", "PlateCarree")
Mercator = _make_proj_constructor("mercator", "Mercator")
Robinson = _make_proj_constructor("robinson", "Robinson")
Mollweide = _make_proj_constructor("mollweide", "Mollweide")
Orthographic = _make_proj_constructor("orthographic", "Orthographic")
EqualEarth = _make_proj_constructor("equal_earth", "EqualEarth")
NorthPolarStereo = _make_proj_constructor("npstere", "NorthPolarStereo")
SouthPolarStereo = _make_proj_constructor("spstere", "SouthPolarStereo")
LambertConformal = _make_proj_constructor("lcc", "LambertConformal")
AlbersEqualArea = _make_proj_constructor("aea", "AlbersEqualArea")
Stereographic = _make_proj_constructor("stere", "Stereographic")
KavrayskiyVII = _make_proj_constructor("kav7", "KavrayskiyVII")
WinkelTripel = _make_proj_constructor("wintri", "WinkelTripel")
AzimuthalEquidistant = _make_proj_constructor("aeqd", "AzimuthalEquidistant")
LambertAzimuthalEqualArea = _make_proj_constructor("laea", "LambertAzimuthalEqualArea")
TransverseMercator = _make_proj_constructor("tmerc", "TransverseMercator")
Miller = _make_proj_constructor("mill", "Miller")
Geostationary = _make_proj_constructor("geos", "Geostationary")
RotatedPole = _make_proj_constructor("rotpole", "RotatedPole")
EckertIV = _make_proj_constructor("eck4", "EckertIV")


def show(*args: Any, **kwargs: Any) -> None:
    """Display helper: if passed a `Figure`, calls `fig.show()`; otherwise returns `None`."""
    if args and isinstance(args[0], Figure):
        args[0].show(*args[1:], **kwargs)
    return None


def use_style(style: str | Mapping[str, Any] | Sequence[Any]) -> str:
    """Set the active global Plotato theme (``rc['theme']``) or apply an rc style dict/list."""
    if isinstance(style, Mapping):
        rc.update(style)
        return str(rc["theme"])
    if isinstance(style, (list, tuple)):
        last = str(rc["theme"])
        for entry in style:
            last = use_style(entry)
        return last
    rc["theme"] = str(style)
    return str(rc["theme"])


def ion() -> None:
    """Enable interactive mode so ``fig.show()`` defaults to non-blocking live-updating windows."""
    global _INTERACTIVE_MODE
    _INTERACTIVE_MODE = True


def ioff() -> None:
    """Disable interactive mode so standalone scripts block on ``fig.show()`` by default."""
    global _INTERACTIVE_MODE
    _INTERACTIVE_MODE = False


def isinteractive() -> bool:
    """Return ``True`` when interactive mode (``plt.ion()``) is currently enabled."""
    return _INTERACTIVE_MODE


def journal_preset(
    name: str,
    *,
    columns: float = 1.0,
    aspect: float | None = None,
) -> dict[str, Any]:
    """Return exact physical layout and typography metadata for a publication journal preset.

    Parameters
    ----------
    name : str
        Canonical journal name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
        ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
    columns : float, default 1.0
        Column span (typically ``1``, ``1.5``, or ``2``).
    aspect : float, optional
        Optional figure width-to-height ratio (``width / height``).

    Returns
    -------
    dict[str, Any]
        Dictionary containing ``name``, ``display_name``, ``columns``, ``width_mm``,
        ``width_in``, ``height_in``, ``aspect``, ``dpi``, ``font_family``,
        ``font_families``, ``font_size``, ``label_size``, ``title_size``,
        ``suptitle_size``, ``tick_label_size``, ``legend_fontsize``, ``abc_size``,
        ``abc_bold``, ``linewidth``, ``axes_linewidth``, ``tick_major_size``,
        ``tick_minor_size``, and ``marker_size``.

    Example
    -------
    >>> spec = plt.journal_preset("nature", columns=2)
    >>> spec["width_mm"], spec["dpi"]
    (183.0, 300.0)
    """
    return dict(
        _journal_preset_info(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
    )


def adjust_text(
    ax: Axes,
    x: Any,
    y: Any,
    labels: Sequence[str],
    **kwargs: Any,
) -> list[dict[str, Any]]:
    """Top-level convenience wrapper for ``ax.adjust_text(x, y, labels, **kwargs)``.

    Parameters
    ----------
    ax : Axes
        Target subplot axes.
    x, y : array-like of float
        Anchor coordinates in data space.
    labels : sequence of str
        Label strings corresponding to each ``(x, y)`` point.
    **kwargs : Any
        Additional keyword arguments forwarded to :meth:`Axes.adjust_text`.

    Returns
    -------
    list[dict[str, Any]]
        Placed label metadata dictionaries returned by :meth:`Axes.adjust_text`.

    Example
    -------
    >>> fig, ax = plt.subplots()
    >>> ax.scatter(x, y)
    >>> plt.adjust_text(ax, x, y, [f"P{i}" for i in range(len(x))])
    """
    if not isinstance(ax, Axes):
        raise TypeError(
            f"adjust_text() expects an Axes instance, got {type(ax).__name__}"
        )
    return ax.adjust_text(x, y, labels, **kwargs)


switch_backend = set_backend
