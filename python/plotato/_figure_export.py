"""Export, serialization, patching, and notebook display mixin for Plotato Figure."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
import shutil
import sys
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from . import axes as _axes_mod
from ._figure_helpers import _coerce_color_arg, _normalize_figure_facecolor
from ._plotato import FigureHandle
from ._plotato import embed_html_runtime_js as _rust_embed_html_runtime_js
from ._typing import BackendName
from .axes import Axes
from .legends import _rgba_dict_to_hex
from .rc import rc

if TYPE_CHECKING:
    from .cvd import CheckReport
    from .figure import Figure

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


class _FigureExportMixin:
    """Export, serialization, CVD/linting, live patching, and rich-repr methods for Plotato Figure."""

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
        from .figure import _normalize_backend, get_backend

        if backend is not None:
            return _normalize_backend(backend)
        if self._backend is not None:
            return self._backend
        if self._should_route_typst():
            return "typst"
        return get_backend()

    def to_typst(
        self,
        standalone: bool = True,
        svg_passthrough: bool = False,
    ) -> str:
        """Render the figure to a Typst source string.

        Parameters
        ----------
        standalone : bool, default True
            When ``True``, emit a standalone Typst document with ``#set page(...)``.
            When ``False``, emit a self-contained ``#box(...)`` fragment suitable
            for ``#include`` inside a host Typst document.
        svg_passthrough : bool, default False
            When ``True``, embed Plotato's complete vector SVG (including native
            SVG text and mathtext) directly via ``#image(bytes(...), format: "svg")``
            without stripping ``<text>`` elements or re-measuring glyph metrics.

        Returns
        -------
        str
            UTF-8 Typst markup string ready to compile with ``typst compile`` or include.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.25 * t) * np.cos(2.0 * t), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Response ($y$)")
        >>> typ_src = fig.to_typst(standalone=False)
        >>> assert len(typ_src) > 0
        """
        eff_backend = "svg" if svg_passthrough else "typst"
        with self._export_text_mode_context(backend=eff_backend):
            self._flush_guide_queue()
            return self._handle.to_typst(
                standalone=bool(standalone),
                svg_passthrough=bool(svg_passthrough),
            )

    def to_typst_svg_passthrough(self, standalone: bool = False) -> str:
        """Render a Typst SVG passthrough fragment or standalone document.

        Shorthand for ``fig.to_typst(standalone=standalone, svg_passthrough=True)``.

        Parameters
        ----------
        standalone : bool, default False
            When ``True``, wrap the embedded vector SVG in a standalone Typst page
            document; when ``False``, return an embeddable fragment.

        Returns
        -------
        str
            Typst source embedding the full Plotato vector SVG directly.
        """
        return self.to_typst(standalone=standalone, svg_passthrough=True)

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

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x) * np.exp(-0.15 * x), color="#2563eb")
        >>> ax.format(xlabel="Distance ($x$, cm)", ylabel="Field ($E$)")
        >>> svg_text = fig.to_svg()
        >>> assert "<svg" in svg_text
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            if eff_b == "typst":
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

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.cos(x) * np.exp(-0.1 * x), color="#0f766e")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)")
        >>> pdf_bytes = fig.to_pdf()
        >>> assert pdf_bytes.startswith(b"%PDF")
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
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
        """Render the figure directly to an ``(H, W, 4)`` ``uint8`` RGBA NumPy array.

        Bypasses PNG encoding for zero-copy streaming, video encoding, or image
        processing pipelines.

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to the figure DPI).
        fast : bool, optional
            Override GPU fast-path rasterization when using ``"wgpu"`` backends.
        backend : str, optional
            Raster backend override (``"cpu"``, ``"wgpu"``, ``"wgpu-fast"``,
            ``"wgpu-quality"``, ``"typst"``, or ``"auto"``).

        Returns
        -------
        numpy.ndarray
            Contiguous ``uint8`` RGBA pixel buffer of shape ``(height_px, width_px, 4)``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 2.0 * np.pi, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#dc2626")
        >>> rgba = fig.to_rgba(dpi=72, backend="cpu")
        >>> assert rgba.ndim == 3 and rgba.shape[2] == 4
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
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
            elif eff_b in ("wgpu-fast", "wgpu-quality"):
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend=eff_b)
            else:
                rgba = self._handle.to_rgba(dpi=dpi, fast=eff_fast, backend="auto")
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

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.4 * x) * np.sin(3.0 * x), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Voltage ($V$, mV)")
        >>> png_bytes = fig.to_png(dpi=96, backend="cpu")
        >>> assert png_bytes[1:4] == b"PNG"
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            if eff_b == "typst":
                self._ensure_typst_cli()
            self._flush_guide_queue()
            if eff_b in ("svg", "pdf", "html"):
                eff_b = "auto"
            if eff_b == "typst":
                self._ensure_typst_cli()
            if self._external_slots:
                from .external import encode_rgba_to_png

                fast_flag = eff_b == "wgpu-fast"
                return encode_rgba_to_png(
                    self.to_rgba(dpi=dpi, fast=fast_flag, backend=eff_b)
                )
            return self._handle.to_png_with_backend(dpi=dpi, backend=eff_b)

    def to_tiff(
        self,
        dpi: float | None = None,
        *,
        compression: str = "lzw",
        backend: BackendName | str | None = None,
        alpha: bool | None = None,
    ) -> bytes:
        """Render the figure to publication lossless TIFF bytes with exact DPI tags.

        Writes classic little-endian TIFF with exact ``XResolution``/``YResolution``
        (``ResolutionUnit=2`` inches), ``Software="Plotato"``, horizontal differencing
        predictor for compressed strips, and RGB8 output by default for journal
        submission (Nature, Science, PNAS, PLOS, Elsevier) unless ``alpha=True`` or
        the figure facecolor is transparent (``"none"``/``"transparent"``).

        Parameters
        ----------
        dpi : float, optional
            Output raster resolution in dots per inch (defaults to figure DPI).
        compression : {"lzw", "deflate", "none"}, default "lzw"
            Lossless TIFF compression method (``"lzw"`` default for maximum journal
            compatibility, ``"deflate"``/``"zlib"``, or ``"none"``/``"uncompressed"``).
        backend : BackendName, optional
            Raster backend (``"wgpu"``, ``"cpu"``, ``"wgpu-quality"``, ``"wgpu-fast"``).
        alpha : bool, optional
            When ``True``, emit 4-channel RGBA8 with ``ExtraSamples=2``; when ``False``,
            emit 3-channel RGB8. When ``None`` (default), emit RGB8 unless the figure
            facecolor is transparent.

        Returns
        -------
        bytes
            Lossless TIFF-encoded image bytes.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(2.0 * x), color="#0f766e")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel=r"Flux ($\\Phi$)")
        >>> tiff_bytes = fig.to_tiff(dpi=96, compression="lzw", backend="cpu")
        >>> assert tiff_bytes[:2] == b"II"
        """
        with self._export_text_mode_context(backend=backend) as eff_b:
            self._flush_guide_queue()
            if eff_b in ("svg", "pdf", "html", "typst"):
                eff_b = "auto"
            if self._external_slots:
                from . import _plotato

                eff_dpi = float(dpi) if dpi is not None else float(self.dpi)
                fast_flag = eff_b == "wgpu-fast"
                rgba = self.to_rgba(dpi=eff_dpi, fast=fast_flag, backend=eff_b)
                if alpha is None:
                    fc_ov = self._handle.get_figure_facecolor_override()
                    inc_alpha = fc_ov == "none" or (
                        isinstance(fc_ov, str) and len(fc_ov) == 9
                    )
                else:
                    inc_alpha = bool(alpha)
                return _plotato.encode_rgba_tiff_rust(
                    rgba,
                    dpi=eff_dpi,
                    compression=compression,
                    include_alpha=inc_alpha,
                )
            return self._handle.to_tiff(
                dpi=dpi,
                compression=compression,
                backend=eff_b,
                alpha=alpha,
            )

    def render(
        self, backend: BackendName | str | None = None, dpi: float | None = None
    ) -> bytes | str:
        """Render the figure using the specified or active global backend.

        Parameters
        ----------
        backend : BackendName or str, optional
            Explicit backend override (``"svg"``, ``"pdf"``, ``"html"``, ``"typst"``,
            ``"cpu"``, ``"wgpu"``, ``"wgpu-fast"``, ``"wgpu-quality"``). Defaults to
            the figure or global backend.
        dpi : float, optional
            Output resolution in dots per inch for raster backends.

        Returns
        -------
        bytes or str
            String output for ``"svg"``, ``"html"``, and ``"typst"``; raw ``bytes``
            for ``"pdf"`` and raster PNG backends.
        """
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
        """Render the figure to a standalone interactive HTML document.

        Returns
        -------
        str
            Complete UTF-8 HTML5 document string with embedded vector/interactive view.
        """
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
            ``"transparent"`` for a transparent container background). When omitted
            (default), the embed uses the **adaptive host theme**: the outer
            background is transparent and default-ink outer chrome (spines, ticks,
            tick/axis labels, outer titles, suptitle, outer colorbars and legends) plus
            the toolbar, HUD, and tooltips follow the host page's light/dark mode, while
            inner plot content keeps its exact colors. Adaptive mode is skipped when the
            figure has an explicit facecolor (``fig.set_facecolor``, ``facecolor=`` at
            creation, or a modified ``rc["figure.facecolor"]``), a dark or tinted theme,
            or a geo/Taylor/3D projection. Pass e.g. ``facecolor="white"`` to force the
            classic opaque stage. Static exports (``to_svg``/``to_png``/``to_pdf``) are
            never affected.
        linked_brush : bool, default False
            When ``True``, enable linked cross-panel brushing by default so box-select
            and freehand lasso selections in one subplot highlight matching point
            indices across all matching-length series in other subplots.

        Returns
        -------
        str
            Embeddable HTML ``<div>`` snippet with scoped CSS and interactive hover/zoom.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(t, np.exp(-0.2 * t) * np.sin(2.5 * t), color="#2563eb")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Displacement ($x$)")
        >>> html_fragment = fig.to_embed_html()
        >>> assert "<div" in html_fragment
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
        facecolor: str | None = None,
    ) -> Any:
        """Wrap this figure in a bidirectional Jupyter `PlotatoWidget` (`anywidget`).

        Requires `anywidget` and `traitlets` (`pip install anywidget`). Supports
        live callbacks (`on_select`, `on_selection`, `on_zoom`, `on_click`,
        `on_camera_change`), in-place re-rendering via `widget.update(fig)`,
        and atomic incremental updates via `widget.patch_spec(patch)` /
        `widget.update_series(...)`. With ``facecolor=None`` (default) the widget
        uses the adaptive host theme of :meth:`to_embed_html` (transparent outer
        background, light/dark-aware chrome and toolbar); pass a color such as
        ``"white"`` to force an opaque stage.

        Parameters
        ----------
        width : int, float, or str, optional
            CSS width of the widget frame (numeric values are interpreted in pixels).
        height : int, float, or str, optional
            CSS height of the widget frame (numeric values are interpreted in pixels).
        dpi : float, default 144
            Raster resolution for the static (``interactive=False``) PNG fallback.
        interactive : bool, default True
            Render the interactive HTML embed instead of a static PNG.
        linked_brush : bool, default False
            Enable linked cross-panel brushing by default.
        facecolor : str or color, optional
            Embed stage background override. ``None`` (default) uses the adaptive
            host theme; e.g. ``"white"`` forces an opaque stage.

        Returns
        -------
        PlotatoWidget
            Interactive Jupyter ``anywidget`` instance synchronized with this figure.
        """
        from .widget import PlotatoWidget

        return PlotatoWidget(
            self,
            width=width,
            height=height,
            dpi=dpi,
            interactive=interactive,
            linked_brush=linked_brush,
            facecolor=facecolor,
        )

    @property
    def schema_version(self) -> int:
        """Return the ``FigureSpec`` integer JSON schema version for this figure."""
        return int(self._handle.schema_version)

    @property
    def spec_version(self) -> str:
        """Return the semantic ``FigureSpec`` version string (``"1.0"``)."""
        return str(self._handle.spec_version)

    def to_json(self) -> str:
        """Serialize the figure specification to JSON.

        Returns
        -------
        str
            Canonical JSON string representing the complete ``FigureSpec``.
        """
        self._flush_guide_queue()
        return self._handle.to_json()

    def to_spec_json(self) -> str:
        """Serialize this figure to canonical ``FigureSpec`` 1.0 JSON.

        Returns
        -------
        str
            Canonical JSON string conforming to the ``FigureSpec`` 1.0 schema.
        """
        return self.to_json()

    @classmethod
    def from_spec_json(cls, json_str: str) -> Figure:
        """Deserialize and validate a :class:`Figure` from a ``FigureSpec`` 1.0 JSON string.

        Parameters
        ----------
        json_str : str
            JSON string serialized by :meth:`to_spec_json` or :meth:`to_json`.

        Returns
        -------
        Figure
            Reconstructed live ``Figure`` instance.
        """
        return cls.from_json(json_str)

    @staticmethod
    def spec_schema() -> dict[str, Any]:
        """Return the JSON Schema (Draft 2020-12) document for ``FigureSpec`` 1.0.

        Returns
        -------
        dict of str to Any
            Parsed JSON Schema mapping describing all valid ``FigureSpec`` fields.
        """
        from .cvd import figure_spec_schema

        return figure_spec_schema()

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
        self._sync_from_native_spec()
        return self

    def _sync_from_native_spec(self, parsed: dict[str, Any] | None = None) -> None:
        """Reconcile Python Axes wrapper state from the authoritative native JSON spec."""
        if parsed is None:
            try:
                parsed = json.loads(self._handle.spec_meta_json())
            except Exception:
                return
        if not isinstance(parsed, dict):
            return

        spec_by_id: dict[int, dict[str, Any]] = {}

        def _collect_specs(ax_spec: dict[str, Any]) -> None:
            if not isinstance(ax_spec, dict) or "id" not in ax_spec:
                return
            spec_by_id[int(ax_spec["id"])] = ax_spec
            for k in ("twin_x", "twin_y"):
                sub = ax_spec.get(k)
                if isinstance(sub, dict):
                    _collect_specs(sub)
            for sub in ax_spec.get("extra_twins") or ():
                if isinstance(sub, dict):
                    _collect_specs(sub)
            for p in ax_spec.get("panels") or ():
                if isinstance(p, dict) and isinstance(p.get("axes"), dict):
                    _collect_specs(p["axes"])
            for ins in ax_spec.get("insets") or ():
                if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                    _collect_specs(ins["axes"])

        for ax_spec in parsed.get("axes") or ():
            _collect_specs(ax_spec)

        ab_map = {"below": True, "line": "line", "above": False}
        title_keys = (
            "title",
            "ltitle",
            "rtitle",
            "ultitle",
            "uctitle",
            "urtitle",
            "lltitle",
            "lctitle",
            "lrtitle",
        )

        def _sync_wrapper(ax_obj: Axes) -> None:
            ax_spec = spec_by_id.get(int(ax_obj._id))
            if ax_spec is None:
                return
            cfg = ax_spec.get("config") or {}
            ax_obj._axis_on = bool(cfg.get("axis_on", True))
            ax_obj._frame_on = bool(cfg.get("frame_on", True))
            raw_ab = cfg.get("axisbelow", "below")
            mapped_ab = ab_map.get(str(raw_ab).strip().lower(), True)
            ax_obj._axisbelow = mapped_ab
            ax_obj._format_meta["axisbelow"] = mapped_ab

            for tk in title_keys:
                val = cfg.get(tk)
                if val is not None:
                    ax_obj._format_meta[tk] = str(val)
                else:
                    ax_obj._format_meta.pop(tk, None)
            if "title_align" in cfg and cfg["title_align"] is not None:
                ax_obj._format_meta["title_align"] = str(cfg["title_align"]).lower()
            else:
                ax_obj._format_meta.pop("title_align", None)

            if "facecolor" in cfg:
                ax_obj._facecolor = cfg["facecolor"]
            if ax_obj._spines_proxy is not None and isinstance(cfg.get("spines"), dict):
                sp_cfg = cfg["spines"]
                for side, proxy in ax_obj._spines_proxy.items():
                    if side in sp_cfg:
                        proxy._visible = bool(sp_cfg[side])

        seen: set[int] = set()
        candidates: list[Axes] = []
        for group in (
            getattr(self, "_axes", ()),
            getattr(self, "_added_axes", ()),
            getattr(self, "_live_axes_wrappers", ()),
        ):
            for a in group:
                if isinstance(a, Axes) and id(a) not in seen:
                    seen.add(id(a))
                    candidates.append(a)
        if getattr(self, "_figure_patch_axes", None) is not None:
            fp_ax = self._figure_patch_axes
            if isinstance(fp_ax, Axes) and id(fp_ax) not in seen:
                seen.add(id(fp_ax))
                candidates.append(fp_ax)
        for a in candidates:
            _sync_wrapper(a)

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
        x : array-like, optional
            Replacement 1D finite numeric x-coordinate array.
        y : array-like, optional
            Replacement 1D finite numeric y-coordinate array.
        z : array-like, optional
            Replacement 1D (3D scatter/line) or 2D (image/surface/contour) finite
            numeric z-value array.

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
        """Solve and serialize the figure layout geometry to JSON.

        Returns
        -------
        str
            JSON string containing solved figure dimensions, subplot bounding boxes,
            and guide geometry in points.
        """
        self._flush_guide_queue()
        return self._handle.layout_json()

    def _preview_legend_slot(
        self, target_key: Any, slot: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """`legend_text_info` of a pending `queue=True` legend slot, as it will export.

        Flushes a detached snapshot (never `self`) and reads the guide the slot emits.
        """
        if slot is None:
            return None
        captured: list[int] = []
        snap = self._snapshot_flushed_handle(_capture_slot=slot, _captured=captured)
        if not captured:
            return None
        return snap.legend_text_info(guide_index=int(captured[0]))

    def _snapshot_flushed_handle(
        self,
        _capture_slot: dict[str, Any] | None = None,
        _captured: list[int] | None = None,
    ) -> FigureHandle:
        """Return a detached `FigureHandle` with deferred guides flushed WITHOUT mutating `self`."""
        from ._spec_tree import iter_live_axes

        all_axes: list[Axes] = iter_live_axes(self)

        orig_handle = self._handle
        tmp_handle = orig_handle.clone_handle()
        orig_axes_handles = [(a, a._handle) for a in all_axes]
        orig_guide_queue = self._guide_queue
        orig_pending_1d = self._pending_1d_colorbars
        orig_last_legend = self._last_legend_entries
        orig_axes_last_legend = [
            (a, getattr(a, "_last_legend_entries", None)) for a in all_axes
        ]
        orig_axes_refs = [(a, getattr(a, "_last_legend_ref", None)) for a in all_axes]
        orig_fig_ref = getattr(self, "_last_legend_ref", None)
        orig_stale = self.stale
        orig_fancy = [
            (a, a._fancy_arrows) for a in all_axes if getattr(a, "_fancy_arrows", None)
        ]
        orig_custom = [
            (a, a._custom_arrows)
            for a in all_axes
            if getattr(a, "_custom_arrows", None)
        ]
        orig_tp = [
            (a, a._transformed_patches)
            for a in all_axes
            if getattr(a, "_transformed_patches", None)
        ]
        orig_ba = [
            (a, a._blended_annotations)
            for a in all_axes
            if getattr(a, "_blended_annotations", None)
        ]
        orig_scatter_pins = [
            (
                a,
                getattr(a, "_scatter_pinned_xlim", None),
                getattr(a, "_scatter_pinned_ylim", None),
            )
            for a in all_axes
        ]

        try:
            self._handle = tmp_handle
            for a in all_axes:
                a._handle = tmp_handle

            from .legends import _copy_text_colors

            self._guide_queue = {
                k: {
                    **slot,
                    "kw": dict(slot.get("kw", {})),
                    "entries": list(slot.get("entries", ())),
                    "auto_axes_ids": list(slot.get("auto_axes_ids", ())),
                    "proxies": [],
                    "on_flush": (
                        [_captured.append]
                        if slot is _capture_slot and _captured is not None
                        else []
                    ),
                    "text_colors": _copy_text_colors(slot.get("text_colors")),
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
            for a, recs in orig_tp:
                a._transformed_patches = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]
            for a, recs in orig_ba:
                a._blended_annotations = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]

            self._flush_guide_queue()
            return self._handle
        finally:
            self._handle = orig_handle
            for a, h in orig_axes_handles:
                a._handle = h
            self._guide_queue = orig_guide_queue
            self._pending_1d_colorbars = orig_pending_1d
            self._last_legend_entries = orig_last_legend
            for a, le in orig_axes_last_legend:
                try:
                    a._last_legend_entries = le
                except Exception:
                    pass
            for a, r in orig_axes_refs:
                try:
                    a._last_legend_ref = r
                except Exception:
                    pass
            self._last_legend_ref = orig_fig_ref
            self.stale = orig_stale
            for a, recs in orig_fancy:
                a._fancy_arrows = recs
            for a, recs in orig_custom:
                a._custom_arrows = recs
            for a, recs in orig_tp:
                a._transformed_patches = recs
            for a, recs in orig_ba:
                a._blended_annotations = recs
            for a, px, py in orig_scatter_pins:
                a._scatter_pinned_xlim = px
                a._scatter_pinned_ylim = py

    def check(
        self,
        *,
        journal: str | Mapping[str, Any] | None = None,
        strict: bool = False,
        cvd: bool = True,
        cvd_severity: float = 1.0,
        min_font_pt: float | None = None,
        min_contrast: float = 3.0,
        min_series_contrast: float = 1.5,
        min_cvd_delta_e: float = 12.0,
    ) -> CheckReport:
        """Audit this figure with Plotato's pure-Rust publication QA & accessibility engine.

        Checks overlapping text/tick/legend/annotation bounding boxes, canvas clipping,
        minimum readable font sizes, WCAG 2.1 text and series contrast, CVD palette
        separability, rainbow colormap risk, journal/page column width and height
        compliance, missing axis labels, panel overlaps, and legend completeness.
        Does not mutate the live figure or flush pending guide queues.

        Parameters
        ----------
        journal : str or Mapping, optional
            Target journal or page preset name (e.g. ``"nature"``, ``"science"``,
            ``"pnas"``, ``"cell"``, ``"ieee"``, ``"aps"``, ``"lancet"``, ``"nejm"``,
            ``"elsevier"``, ``"agu"``, ``"a4"``, ``"single_col"``, ``"double_col"``),
            or a custom specification dict with keys ``name``, ``col1_mm``, ``col2_mm``,
            and optional ``col15_mm``, ``max_height_mm``, ``min_font_pt``, ``min_dpi``.
        strict : bool, default False
            When True, warning-severity findings also cause ``report.ok`` to be False.
        cvd : bool, default True
            When True, checks series palettes under Protanopia, Deuteranopia, and
            Tritanopia and flags non-colorblind-safe rainbow colormaps.
        cvd_severity : float, default 1.0
            CVD simulation severity in ``[0.0, 1.0]``.
        min_font_pt : float, optional
            Minimum allowed font size in points (defaults to journal minimum or ``5.0`` pt).
        min_contrast : float, default 3.0
            Minimum WCAG 2.1 contrast ratio for text elements.
        min_series_contrast : float, default 1.5
            Minimum WCAG 2.1 contrast ratio for data series against the axes background.
        min_cvd_delta_e : float, default 12.0
            Minimum CIEDE2000 delta-E between distinct categorical series colors under CVD.

        Returns
        -------
        CheckReport
            Structured QA report with ``.ok``, ``.strict``, ``.score`` (0-100),
            ``.issues``, ``.findings``, ``.errors``, ``.warnings``, ``.to_dict()``,
            and ``.to_json()``.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.5 * x), color="#2563eb", label="Model")
        >>> ax.format(xlabel="Time ($t$, s)", ylabel="Response ($R$)")
        >>> report = fig.check(journal="nature", strict=False)
        >>> assert 0.0 <= report.score <= 100.0
        """
        from .cvd import CheckReport

        journal_name: str | None = None
        journal_spec_json: str | None = None
        if isinstance(journal, Mapping):
            journal_spec_json = json.dumps(dict(journal))
        elif journal is not None and not isinstance(journal, str):
            raise TypeError(
                f"journal must be a str, mapping, or None, got {type(journal).__name__}"
            )
        else:
            journal_name = journal
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool, got {type(strict).__name__}")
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
        if isinstance(min_series_contrast, bool) or not isinstance(
            min_series_contrast, (int, float)
        ):
            raise TypeError(
                f"min_series_contrast must be a float, got {min_series_contrast!r}"
            )
        if isinstance(min_cvd_delta_e, bool) or not isinstance(
            min_cvd_delta_e, (int, float)
        ):
            raise TypeError(f"min_cvd_delta_e must be a float, got {min_cvd_delta_e!r}")

        snap = self._snapshot_flushed_handle()
        payload = snap.check_json(
            journal=journal_name,
            strict=strict,
            cvd=cvd,
            cvd_severity=float(cvd_severity),
            min_font_pt=float(min_font_pt) if min_font_pt is not None else None,
            min_contrast=float(min_contrast),
            min_series_contrast=float(min_series_contrast),
            min_cvd_delta_e=float(min_cvd_delta_e),
            journal_spec_json=journal_spec_json,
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

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#dc2626", label="Control")
        >>> ax.plot(x, np.cos(x), color="#16a34a", label="Treatment")
        >>> png = fig.simulate_cvd("deuteranopia", severity=1.0, dpi=96)
        >>> assert png[1:4] == b"PNG"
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

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb", label="Run A")
        >>> ax.plot(x, np.cos(x), color="#ea580c", label="Run B")
        >>> preview = fig.cvd_preview(dpi=72)
        >>> assert len(preview.axes) == 4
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
        from .figure import Figure

        fig = Figure(handle, nrows=2, ncols=2, axes_list=axes_list)
        for ax in fig._axes:
            ax._figure = fig
        return fig

    def _reconstruct_figure_roles_from_spec(
        self, parsed: dict[str, Any] | None = None
    ) -> dict[int, Axes]:
        """Reconstruct internal backing canvas flags, positioned `add_axes`, and
        full-figure artist overlay wrappers from the authoritative native spec."""
        if parsed is None:
            parsed = json.loads(self._handle.spec_meta_json())
        axes_specs = parsed.get("axes") or []
        reconstructed: dict[int, Axes] = {}

        def _is_3d_spec(ax_spec: dict[str, Any]) -> bool:
            proj = ax_spec.get("projection", "Cartesian2D")
            return isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)

        def _is_full_plate_bounds(bounds: Any) -> bool:
            return (
                isinstance(bounds, (list, tuple))
                and len(bounds) == 4
                and all(
                    abs(float(a) - b) < 1e-6
                    for a, b in zip(bounds, (0.0, 0.0, 1.0, 1.0))
                )
            )

        existing_insets: dict[int, Axes] = {}
        for host_ax in self._axes:
            for ins in getattr(host_ax, "_insets", ()):
                existing_insets[int(ins._id)] = ins

        def _walk_insets(parent_ax: Axes, parent_spec: dict[str, Any]) -> None:
            for ins_spec in parent_spec.get("insets") or ():
                if not isinstance(ins_spec, dict):
                    continue
                ins_ax_spec = ins_spec.get("axes")
                if not isinstance(ins_ax_spec, dict) or "id" not in ins_ax_spec:
                    continue
                ins_id = int(ins_ax_spec["id"])
                bounds_in_fig = bool(ins_spec.get("bounds_in_figure", False))
                is_artist_ov = bool(ins_spec.get("is_figure_artist_overlay", False))
                is_pos_ax = bool(ins_spec.get("is_positioned_axes", False))
                if not bounds_in_fig and not is_artist_ov and not is_pos_ax:
                    continue
                ins_ax = existing_insets.get(ins_id)
                if ins_ax is None:
                    ins_ax = Axes(
                        self,
                        self._handle,
                        ins_id,
                        is_3d=_is_3d_spec(ins_ax_spec),
                        _sync_rc=False,
                    )
                    ins_ax._is_inset = True
                    ins_ax._bounds_in_figure = bounds_in_fig
                    parent_ax._insets.append(ins_ax)
                    existing_insets[ins_id] = ins_ax
                reconstructed[ins_id] = ins_ax
                if is_artist_ov and _is_full_plate_bounds(ins_spec.get("bounds_frac")):
                    ins_ax._is_figure_overlay = True
                    self._figure_patch_axes = ins_ax
                elif is_pos_ax:
                    if not any(int(a._id) == ins_id for a in self._added_axes):
                        self._added_axes.append(ins_ax)
                _walk_insets(ins_ax, ins_ax_spec)

        for host_ax, ax_spec in zip(self._axes, axes_specs):
            cfg = ax_spec.get("config") or {}
            if bool(cfg.get("internal_backing_canvas", False)):
                host_ax._is_internal_backing_canvas = True
            _walk_insets(host_ax, ax_spec)

        # Preserve monotonic creation order in public `fig.axes` regardless of host reparenting.
        self._added_axes.sort(key=lambda a: int(a._id))

        if len(axes_specs) == 1 and len(self._axes) == 1:
            if getattr(self._axes[0], "_is_internal_backing_canvas", False):
                self._implicit_canvas_ax = self._axes[0]
                self._implicit_canvas_hidden = True

        self._sync_from_native_spec(parsed)
        return reconstructed

    @classmethod
    def _from_handle(cls, handle: FigureHandle) -> Figure:
        """Wrap a native Rust `FigureHandle` into a live Python `Figure` using metadata-only JSON."""
        parsed = json.loads(handle.spec_meta_json())
        grid = parsed.get("grid", {})
        nrows = int(grid.get("nrows", 1))
        ncols = int(grid.get("ncols", 1))
        axes_specs = parsed.get("axes", [])

        def _is_3d_spec(ax_spec: dict[str, Any]) -> bool:
            proj = ax_spec.get("projection", "Cartesian2D")
            return isinstance(proj, dict) and ("ThreeD" in proj or "Globe3D" in proj)

        axes_list = []
        for ax_spec in axes_specs:
            ax_id = int(ax_spec["id"])
            axes_list.append(
                Axes(None, handle, ax_id, is_3d=_is_3d_spec(ax_spec), _sync_rc=False)
            )
        fig = cls(handle, nrows=nrows, ncols=ncols, axes_list=axes_list)
        if "text_mode" in parsed:
            fig._text_mode_explicit = True
        if "typst_preamble" in parsed:
            fig._typst_preamble_explicit = True
        for ax in fig._axes:
            ax._figure = fig
            fig._live_axes_wrappers.add(ax)

        fig._reconstruct_figure_roles_from_spec(parsed)
        return fig

    @classmethod
    def from_json(cls, json_str: str) -> Figure:
        """Deserialize a :class:`Figure` from a JSON ``FigureSpec`` string.

        Parameters
        ----------
        json_str : str
            JSON string serialized by :meth:`to_json` or :meth:`to_spec_json`.

        Returns
        -------
        Figure
            Reconstructed ``Figure`` instance with live subplot wrappers.
        """
        handle = FigureHandle.from_json(json_str)
        fig = cls._from_handle(handle)
        if '"text_mode"' in json_str:
            fig._text_mode_explicit = True
        if '"typst_preamble"' in json_str:
            fig._typst_preamble_explicit = True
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
        """Add styled text at figure-fraction coordinates ``(x, y)`` in ``[0, 1] x [0, 1]``.

        Parameters
        ----------
        x : float
            Horizontal text anchor position in figure-fraction coordinates (or in the
            coordinate space of ``transform`` when supplied).
        y : float
            Vertical text anchor position in figure-fraction coordinates (or in the
            coordinate space of ``transform`` when supplied).
        s : str
            Text string to render (supports Plotato mathtext and Typst markup).
        color : str or RGBA tuple, optional
            Text fill color as a CSS/hex string, named color, or RGBA tuple.
        c : str or RGBA tuple, optional
            Shorthand alias for ``color`` accepting a CSS/hex string, named color,
            or RGBA tuple.
        fontsize : float or str, optional
            Font size in points or named size (``"small"``, ``"medium"``, ``"large"``).
        font_size : float or str, optional
            Snake-case alias for ``fontsize``.
        size : float or str, optional
            Matplotlib-compatible alias for ``fontsize``.
        ha : {'left', 'center', 'right'}, optional
            Horizontal text alignment relative to ``x``.
        horizontalalignment : {'left', 'center', 'right'}, optional
            Matplotlib-compatible alias for ``ha``.
        va : {'bottom', 'center', 'top', 'baseline'}, optional
            Vertical text alignment relative to ``y``.
        verticalalignment : {'bottom', 'center', 'top', 'baseline'}, optional
            Matplotlib-compatible alias for ``va``.
        weight : str, optional
            Font weight such as ``"normal"`` or ``"bold"``.
        fontweight : str, optional
            Matplotlib-compatible alias for ``weight``.
        fontstyle : {'normal', 'italic', 'oblique'}, optional
            Font slant style.
        style : {'normal', 'italic', 'oblique'}, optional
            Alias for ``fontstyle``.
        linespacing : float, optional
            Line-height multiplier for multi-line text blocks.
        align : {'left', 'center', 'right'}, optional
            Explicit horizontal alignment override taking precedence over ``ha``.
        rotation : float or str, optional
            Counter-clockwise rotation angle in degrees, or ``"horizontal"`` / ``"vertical"``.
        rotation_deg : float, optional
            Explicit counter-clockwise rotation angle in degrees.
        alpha : float, optional
            Opacity multiplier in ``[0, 1]`` applied to the text color.
        border : bool, optional
            When ``True``, draw a contrasting halo/outline around text glyphs.
        bordercolor : str, optional
            Color of the text border halo when ``border=True``.
        borderwidth : float, optional
            Stroke width in points of the text border halo.
        bbox : bool or dict, optional
            When ``True`` or a Matplotlib-style dict (``facecolor``, ``edgecolor``,
            ``alpha``, ``pad``, ``boxstyle``), draw a background box behind the text.
        bboxcolor : str, optional
            Fill color for the text background box.
        bboxalpha : float, optional
            Opacity in ``[0, 1]`` for the text background box.
        bboxpad : float, optional
            Padding in points around the text inside the background box.
        transform : Transform, optional
            Coordinate transform (``fig.transFigure``, ``ax.transAxes``, ``ax.transData``,
            or blended transform) interpreting ``(x, y)``; defaults to figure fraction.
        zorder : float, optional
            Drawing order hint (accepted for Matplotlib compatibility).
        **extra_kwargs : Any
            Additional Matplotlib-compatible font metadata such as ``fontfamily``,
            ``family``, ``fontname``, or ``name``.

        Returns
        -------
        _TextProxy
            Lightweight proxy holding the added text string, coordinates, and styling.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 100)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.3 * x), color="#2563eb")
        >>> txt = fig.text(0.5, 0.96, "Decay Profile ($\\tau = 3.3$ s)", ha="center", weight="bold")
        >>> assert txt.get_text().startswith("Decay")
        """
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
        _axes_mod._validate_transform_object(transform, target_fig=self)
        tf_kind, tf_owner = (
            ("figure", self)
            if transform is None
            else _axes_mod._classify_transform(transform, target_fig=self)
        )
        if tf_kind is not None:
            _axes_mod._validate_transform_owner(tf_kind, tf_owner, target_fig=self)

        pos_x, pos_y = float(x), float(y)
        if tf_kind == "axes":
            target_ax = (
                tf_owner
                if tf_owner is not None
                else (self._axes[0] if self._axes else None)
            )
            if target_ax is not None:
                self._handle.add_annotation(
                    target_ax._id,
                    str(s),
                    pos_x,
                    pos_y,
                    color=eff_col,
                    font_size=eff_fs,
                    align=eff_align,
                    valign=eff_valign,
                    font_weight=str(eff_weight) if eff_weight is not None else None,
                    linespacing=float(linespacing) if linespacing is not None else None,
                    in_axes_fraction=True,
                    **style_kw,
                )
            else:
                self._handle.add_figure_annotation(
                    str(s),
                    pos_x,
                    pos_y,
                    color=eff_col,
                    font_size=eff_fs,
                    align=eff_align,
                    valign=eff_valign,
                    font_weight=str(eff_weight) if eff_weight is not None else None,
                    linespacing=float(linespacing) if linespacing is not None else None,
                    **fig_style_kw,
                )
        elif tf_kind in ("data", "xaxis", "yaxis") and tf_owner is not None:
            tf_owner.text(
                x,
                y,
                s,
                color=eff_col,
                fontsize=eff_fs,
                ha=eff_align,
                va=eff_valign,
                weight=eff_weight,
                fontstyle=fontstyle,
                style=style,
                linespacing=linespacing,
                rotation=rotation,
                rotation_deg=rotation_deg,
                border=border,
                bordercolor=bordercolor,
                borderwidth=borderwidth,
                bbox=bbox,
                bboxcolor=bboxcolor,
                bboxalpha=bboxalpha,
                bboxpad=bboxpad,
                transform=transform,
                **extra_kwargs,
            )
        elif (
            tf_kind is None
            and transform is not None
            and callable(getattr(transform, "transform", None))
        ):
            px_pt = np.asarray(
                transform.transform((pos_x, pos_y)), dtype=np.float64
            ).ravel()
            fig_pt = np.asarray(
                self.transFigure.inverted().transform(px_pt[:2]), dtype=np.float64
            ).ravel()
            pos_x, pos_y = float(fig_pt[0]), float(fig_pt[1])
            self._handle.add_figure_annotation(
                str(s),
                pos_x,
                pos_y,
                color=eff_col,
                font_size=eff_fs,
                align=eff_align,
                valign=eff_valign,
                font_weight=str(eff_weight) if eff_weight is not None else None,
                linespacing=float(linespacing) if linespacing is not None else None,
                **fig_style_kw,
            )
        else:
            self._handle.add_figure_annotation(
                str(s),
                pos_x,
                pos_y,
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
            position=(pos_x, pos_y),
            fontfamily=extra_kwargs.get("fontfamily", extra_kwargs.get("family")),
            fontname=extra_kwargs.get("fontname", extra_kwargs.get("name")),
        )
        if eff_col is not None:
            txt_proxy.set_color(eff_col)
        if eff_fs is not None:
            txt_proxy.set_fontsize(eff_fs)
        if eff_align is not None:
            txt_proxy.set_ha(eff_align)
        if eff_valign is not None:
            txt_proxy.set_va(eff_valign)
        if eff_weight is not None:
            txt_proxy.set_fontweight(eff_weight)
        if rotation is not None or rotation_deg is not None:
            txt_proxy.set_rotation(
                rotation_deg if rotation_deg is not None else rotation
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
        compression: str = "lzw",
        alpha: bool | None = None,
        **extra_kwargs: Any,
    ) -> Path | None:
        """Save the figure to a file path or writable buffer (``BytesIO`` / ``StringIO``).

        Parameters
        ----------
        path : str, os.PathLike, or file-like
            Destination path (``.svg``, ``.pdf``, ``.png``, ``.tif``, ``.tiff``,
            ``.html``, ``.typ``, ``.json``) or writable file-like object.
        dpi : float, optional
            Raster resolution in dots per inch for PNG and TIFF output.
        backend : BackendName, optional
            Override rendering backend (``"wgpu"``, ``"cpu"``, ``"svg"``, ``"pdf"``, ``"typst"``, ``"html"``).
        format : str, optional
            Explicit output format when saving to a buffer or non-standard filename.
        facecolor : color or ``"auto"`` or ``"none"``, optional
            Temporary figure background color override for this export (accepts CSS/hex
            strings, RGB/RGBA tuples, ``"auto"``, or ``"none"``).
        edgecolor : color or None, optional
            Accepted for Matplotlib ``savefig`` compatibility (CSS/hex color or RGB/RGBA
            tuple); Plotato figures are borderless by default.
        transparent : bool, optional
            When ``True``, export with a transparent figure background.
        bbox_inches : {'tight'} or None, optional
            Pass ``"tight"`` to shrink outer margins to ``pad_inches`` on a detached
            export snapshot without mutating the figure.
        pad_inches : float, optional
            Outer padding in inches applied when ``bbox_inches="tight"`` (defaults to ``0.1``).
        compress : bool, default True
            When exporting to ``.pdf``, whether to Flate-compress PDF content streams.
        compression : {"lzw", "deflate", "none"}, default "lzw"
            Lossless compression method when exporting to ``.tif`` / ``.tiff``.
        alpha : bool, optional
            Explicitly include or strip the alpha channel when exporting to ``.tif`` / ``.tiff``.
        **extra_kwargs : Any
            Additional Matplotlib ``savefig`` keyword arguments accepted for compatibility.

        Returns
        -------
        Path or None
            Resolved output ``Path`` when writing to disk, or ``None`` for buffers.

        Examples
        --------
        >>> import io
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 6.0, 120)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.sin(x), color="#2563eb")
        >>> buf = io.BytesIO()
        >>> fig.save(buf, format="png", dpi=96, backend="cpu")
        >>> assert buf.getvalue()[1:4] == b"PNG"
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

        # Validate export format and overrides up front before touching handles or guide queues.
        if fmt not in (
            "svg",
            "pdf",
            "png",
            "tif",
            "tiff",
            "html",
            "htm",
            "typ",
            "typst",
            "json",
        ):
            label = (
                f"format {format!r}"
                if format is not None
                else f"extension {Path(path).suffix!r}"
            )
            raise ValueError(
                f"Unsupported export {label}; expected .svg, .pdf, .png, .tif, .tiff, .html, .typ, or .json"
            )

        override_fc: str | None = None
        has_fc_override = False
        if transparent is True:
            override_fc = "none"
            has_fc_override = True
        elif facecolor is not None:
            if not (isinstance(facecolor, str) and facecolor.strip().lower() == "auto"):
                override_fc = _normalize_figure_facecolor(facecolor)
                has_fc_override = True

        is_tight_bbox = (
            isinstance(bbox_inches, str) and bbox_inches.strip().lower() == "tight"
        )
        pad_pt = (
            max(0.0, (0.1 if pad_inches is None else float(pad_inches)) * 72.0)
            if is_tight_bbox
            else 0.0
        )

        if out is not None and not out.parent.is_dir():
            import errno

            # Fail before flushing deferred guides so a bad path never consumes them.
            raise FileNotFoundError(
                errno.ENOENT, "No such file or directory", str(out.parent)
            )
        # Roll back a live deferred-guide flush if the export or the write fails.
        rollback: tuple[Any, ...] | None = None
        if (self._guide_queue or self._pending_1d_colorbars) and not (
            is_tight_bbox or has_fc_override
        ):
            rollback = self._capture_live_guide_state()
        try:
            return self._save_payload(
                path,
                out,
                fmt,
                is_file_like=is_file_like,
                is_tight_bbox=is_tight_bbox,
                has_fc_override=has_fc_override,
                override_fc=override_fc,
                pad_pt=pad_pt,
                backend=backend,
                dpi=dpi,
                compress=compress,
                compression=compression,
                alpha=alpha,
            )
        except BaseException:
            if rollback is not None:
                self._restore_live_guide_state(rollback)
            raise

    def _capture_live_guide_state(self) -> tuple[Any, ...]:
        """Capture everything a live deferred-guide flush mutates, for `save()` rollback:
        the native spec, both queues (same slot objects), colorbar proxy bindings, legend
        ref bindings, and per-owner cached legend state."""
        slots = list(self._guide_queue.values()) + list(
            self._pending_1d_colorbars.values()
        )
        proxies = [
            (p, p.__dict__.get("_cb_id"), p.__dict__.get("_slot_ref"))
            for s in slots
            for p in s.get("proxies", ())
        ]
        refs = [
            (r, r.legend_id) for r in getattr(self, "_queued_legend_refs", None) or ()
        ]
        owners = [self, *self._iter_all_axes_for_guides()]
        owner_state = [
            (
                o,
                getattr(o, "_last_legend_entries", None),
                getattr(o, "_last_legend_ref", None),
            )
            for o in owners
        ]

        def _snap(obj: Any, depth: int = 0) -> Any:
            # In-place restorable snapshot of nested slot containers (same objects).
            if depth > 6:
                return None
            if isinstance(obj, dict):
                return (obj, [(k, v, _snap(v, depth + 1)) for k, v in obj.items()])
            if isinstance(obj, list):
                return (obj, [(v, _snap(v, depth + 1)) for v in obj])
            return None

        return (
            self._handle.clone_handle(),
            dict(self._guide_queue),
            dict(self._pending_1d_colorbars),
            [_snap(s) for s in slots],
            proxies,
            refs,
            owner_state,
            self.stale,
            dict(getattr(self, "_legend_seq_by_id", None) or {}),
            getattr(self, "_legend_seq", 0),
        )

    def _restore_live_guide_state(self, saved: tuple[Any, ...]) -> None:
        (
            pre_handle,
            pre_queue,
            pre_pending,
            slot_snaps,
            proxies,
            refs,
            owner_state,
            stale,
            seq_map,
            seq,
        ) = saved

        def _unsnap(snap: Any) -> None:
            if snap is None:
                return
            obj, items = snap
            if isinstance(obj, dict):
                obj.clear()
                for k, v, sub in items:
                    obj[k] = v
                    _unsnap(sub)
            else:
                obj[:] = [v for v, _ in items]
                for _, sub in items:
                    _unsnap(sub)

        # Spec AND every native id counter / retired-id set, in place (handle identity kept),
        # so an identical retry never advances legend, entry or colorbar ids.
        self._handle.restore_from_handle(pre_handle)
        self._legend_seq_by_id = seq_map
        self._legend_seq = seq
        for snap in slot_snaps:
            _unsnap(snap)
        self._guide_queue.clear()
        self._guide_queue.update(pre_queue)
        self._pending_1d_colorbars.clear()
        self._pending_1d_colorbars.update(pre_pending)
        for p, cb_id, slot_ref in proxies:
            p._cb_id = cb_id
            p._slot_ref = slot_ref
        for r, legend_id in refs:
            r.legend_id = legend_id
        for o, ents, ref in owner_state:
            try:
                o._last_legend_entries = ents
                o._last_legend_ref = ref
            except Exception:
                pass
        self.stale = stale

    def _iter_all_axes_for_guides(self) -> list[Any]:
        out: list[Any] = []
        seen: set[int] = set()
        stack = list(self._axes)
        while stack:
            ax = stack.pop(0)
            if ax is None or id(ax) in seen:
                continue
            seen.add(id(ax))
            out.append(ax)
            pdict = getattr(ax, "_panel_dict", None)
            if isinstance(pdict, dict):
                for plist in pdict.values():
                    stack.extend(plist)
            for attr in ("_insets", "_panels", "_twins", "_twin_axes", "_extra_twins"):
                kids = getattr(ax, attr, None)
                if isinstance(kids, (list, tuple)):
                    stack.extend(kids)
        return out

    def _save_payload(
        self,
        path: Any,
        out: Path | None,
        fmt: str,
        *,
        is_file_like: bool,
        is_tight_bbox: bool,
        has_fc_override: bool,
        override_fc: str | None,
        pad_pt: float,
        backend: Any,
        dpi: Any,
        compress: bool,
        compression: str = "lzw",
        alpha: bool | None = None,
    ) -> Path | None:
        orig_handle: Any = None
        orig_guide_queue: Any = None
        orig_pending_1d: Any = None
        orig_fancy_axes: Any = None
        orig_custom_axes: Any = None
        has_fancy_attr = False
        has_custom_attr = False
        if is_tight_bbox or has_fc_override:
            tmp_handle = self._snapshot_flushed_handle()
            if is_tight_bbox:
                tmp_handle.set_grid_spacing(
                    left_pad_pt=pad_pt,
                    right_pad_pt=pad_pt,
                    top_pad_pt=pad_pt,
                    bottom_pad_pt=pad_pt,
                    outer_pad_pt=pad_pt,
                )
            if has_fc_override:
                tmp_handle.set_figure_facecolor_override(override_fc)
            orig_handle = self._handle
            orig_guide_queue = self._guide_queue
            orig_pending_1d = self._pending_1d_colorbars
            has_fancy_attr = hasattr(self, "_fancy_arrow_axes")
            if has_fancy_attr:
                orig_fancy_axes = self._fancy_arrow_axes
                self._fancy_arrow_axes = []
            has_custom_attr = hasattr(self, "_custom_arrow_axes")
            if has_custom_attr:
                orig_custom_axes = self._custom_arrow_axes
                self._custom_arrow_axes = []
            self._handle = tmp_handle
            self._guide_queue = {}
            self._pending_1d_colorbars = {}

        try:
            if fmt == "svg":
                payload: str | bytes = self.to_svg(backend=backend)
            elif fmt == "pdf":
                payload = self.to_pdf(backend=backend, compress=compress)
            elif fmt == "png":
                payload = self.to_png(dpi=dpi, backend=backend)
            elif fmt in ("tif", "tiff"):
                payload = self.to_tiff(
                    dpi=dpi,
                    compression=compression,
                    backend=backend,
                    alpha=alpha,
                )
            elif fmt in ("html", "htm"):
                payload = self.to_html()
            elif fmt in ("typ", "typst"):
                payload = self.to_typst()
            else:
                payload = self.to_json()
        finally:
            if orig_handle is not None:
                self._handle = orig_handle
                self._guide_queue = orig_guide_queue
                self._pending_1d_colorbars = orig_pending_1d
                if has_fancy_attr:
                    self._fancy_arrow_axes = orig_fancy_axes
                if has_custom_attr:
                    self._custom_arrow_axes = orig_custom_axes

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

    def _notebook_formats(self, *, request_html: bool = False) -> tuple[str, list[str]]:
        # IPython probes individual hooks for every format omitted by the bundle.
        # Apply the same selection there to avoid unwanted HTML and extra renders.
        raw_rc_fmt = rc.get("inlineformat", None)
        if raw_rc_fmt is not None:
            if not isinstance(raw_rc_fmt, str):
                raise TypeError(
                    f"rc['inlineformat'] must be a str, got {type(raw_rc_fmt).__name__}"
                )
            fmt = raw_rc_fmt.strip().lower()
            using_rc_fmt = True
        else:
            from .figure import get_notebook_format

            fmt = get_notebook_format()
            using_rc_fmt = False

        if fmt in ("retina", "png2x"):
            return fmt, ["image/png", "text/plain"]

        quarto_mod = sys.modules.get("plotato.quarto")
        quarto_active = bool(quarto_mod is not None and quarto_mod.is_quarto_enabled())

        if fmt == "auto":
            candidates = ["image/svg+xml", "image/png", "text/plain"]
            if (
                request_html
                or self._effective_backend(None) == "html"
                or any(ax._is_3d for ax in self._axes)
            ):
                candidates.append("text/html")
        elif fmt == "png":
            candidates = ["image/png"]
        elif fmt == "svg":
            candidates = ["image/svg+xml"]
            if not using_rc_fmt:
                candidates.append("image/png")
        elif fmt == "pdf":
            candidates = ["application/pdf"]
            if not quarto_active:
                candidates.append("image/png")
        elif fmt in ("html", "wasm", "interactive"):
            candidates = ["text/html"]
            if quarto_active:
                candidates.extend(["image/svg+xml", "image/png"])
            elif not using_rc_fmt:
                candidates.append("image/png")
        else:
            raise ValueError(
                f"Unknown rc['inlineformat'] {raw_rc_fmt!r}; expected one of "
                "'svg', 'png', 'pdf', 'retina', 'png2x', 'html', 'wasm', 'interactive', 'auto'"
            )

        if fmt != "auto" and (using_rc_fmt or quarto_active):
            candidates.append("text/plain")
        return fmt, candidates

    def _repr_png_(self) -> bytes | None:
        """Render a crisp GPU PNG for Zed REPL and PNG-first Jupyter frontends."""
        if "image/png" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime("image/png"):
            return None
        return self.to_png(dpi=self._effective_repr_dpi())

    def _repr_svg_(self) -> str | None:
        """Render a vector SVG string for notebook frontends."""
        if "image/svg+xml" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "image/svg+xml"
        ):
            return None
        return self.to_svg()

    def _repr_pdf_(self) -> bytes | None:
        """Render vector PDF bytes for Quarto / Jupyter LaTeX/PDF frontends."""
        if "application/pdf" not in self._notebook_formats()[1]:
            return None
        quarto_mod = sys.modules.get("plotato.quarto")
        if quarto_mod is not None and not quarto_mod._quarto_allows_mime(
            "application/pdf"
        ):
            return None
        return self.to_pdf()

    def _repr_html_(self) -> str | None:
        """Render a self-contained, collision-free interactive HTML fragment for notebook frontends."""
        if "text/html" not in self._notebook_formats()[1]:
            return None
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

        fmt, candidates = self._notebook_formats(
            request_html=include_set is not None and "text/html" in include_set
        )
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
