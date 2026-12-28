"""Spec JSON round-trip and interactive HTML runtime helpers for Plotato Figure."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any
import numpy as np
from ._plotato import FigureHandle
from ._plotato import embed_html_runtime_js as _rust_embed_html_runtime_js
from .legends import _rgba_dict_to_hex

if TYPE_CHECKING:
    pass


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


def _list_has_none(seq: object) -> bool:
    return isinstance(seq, list) and any(item is None for item in seq)


def _restore_nan_1d(seq: Sequence[Any]) -> np.ndarray:
    return np.array(
        [float("nan") if v is None else float(v) for v in seq], dtype=np.float64
    )


def _restore_nan_2d(seq: Sequence[object], nrows: int, ncols: int) -> np.ndarray:
    return _restore_nan_1d(seq).reshape((int(nrows), int(ncols)))


def _split_finite_runs(
    body: dict[str, Any], keys: tuple[str, ...]
) -> list[dict[str, object]]:
    """Split a contiguous curve/band series at `None` (`NaN`) gaps without inventing `0.0`."""
    raw_arrays = [body.get(k) for k in keys]
    if not all(isinstance(a, list) for a in raw_arrays):
        return [body]
    arrays: list[list[Any]] = [a for a in raw_arrays if isinstance(a, list)]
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
    out: list[dict[str, object]] = []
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
) -> dict[str, object]:
    """Drop entries where any required coordinate is `None`, keeping aligned arrays in lockstep."""
    raw_req = [body.get(k) for k in required_keys]
    if not all(isinstance(a, list) for a in raw_req):
        return body
    req_lists: list[list[Any]] = [a for a in raw_req if isinstance(a, list)]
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
    deferred_readds = []

    def _sanitize_series_list(axes_id: int, series_list: list[object]) -> list[object]:
        new_series: list[object] = []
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
                    keep_p: list[object] = []
                    keep_g: list[object] = []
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

    def _walk_axes(ax_dict: object) -> None:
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


def embed_html_runtime_js() -> str:
    """Return the shared JS runtime defining ``window.__plotatoInitEmbed(embedId)``.

    Include this script once per HTML page when rendering multiple figures with
    ``fig.to_embed_html(include_js=False)``.

    Returns
    -------
    str
        JavaScript source code for the Plotato interactive embed runtime.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> runtime_js = plt.embed_html_runtime_js()
    >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x), color="#2563eb")
    >>> frag = fig.to_embed_html(include_js=False)
    >>> assert "__plotatoInitEmbed" in runtime_js and len(frag) > 0
    """
    return _rust_embed_html_runtime_js()


def embed_html_script_tag() -> str:
    """Return a ``<script>...</script>`` tag wrapping :func:`embed_html_runtime_js`.

    Returns
    -------
    str
        Ready-to-inject HTML ``<script>`` block for multi-figure interactive pages.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> script_tag = plt.embed_html_script_tag()
    >>> x = np.linspace(0.0, 5.0, 80)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.exp(-0.4 * x), color="#0f766e")
    >>> page = script_tag + fig.to_embed_html(include_js=False)
    >>> assert page.startswith("<script>")
    """
    return f"<script>\n{embed_html_runtime_js()}\n</script>"
