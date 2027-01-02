"""Colormap registration, live artist sync, cycle resolution, and axis coercion helpers for ``Axes``."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost
    from .axes import Axes


import numpy as np

from . import colors as _colors_mod
from ._colors_cmap_helpers import _is_builtin_cmap, _split_cmap_suffixes
from ._axes_helpers import (
    _ArtistHandle,
    _format_pint_label,
    _is_duck_pint_quantity,
    _to_float_array,
)
from .colors import (
    _CUSTOM_CMAPS,
    Colormap,
    Cycle,
    _lookup_custom_cmap,
    parse_color_rgba,
    resolve_cmap_name,
    rgba_to_hex,
)
from .rc import rc

_LOGGER = logging.getLogger("plotato")
_BUILTIN_CMAP_NAME_CACHE: dict[str, str] = {}


def _axes_default_cmap(self: Axes | _AxesMixinHost) -> str:
    return resolve_cmap_name(rc["cmap"]) or "Fire"


def _axes_register_cmap(
    self: Axes | _AxesMixinHost,
    cmap: Any,
    cmap_kw: dict[str, Any] | None = None,
) -> str:
    """Resolve `cmap` (with optional `cmap_kw`) to a Rust colormap name, registering custom/sliced LUTs."""
    kw = dict(cmap_kw) if cmap_kw else None
    cm: Colormap | None = None
    if kw:
        base = cmap if cmap is not None else self._default_cmap()
        cm = Colormap(base, **kw)
    elif cmap is None:
        return self._default_cmap()
    elif isinstance(cmap, Colormap):
        cm = cmap
    elif isinstance(cmap, (list, tuple)):
        cm = Colormap(cmap)
    elif isinstance(cmap, str):
        if not _CUSTOM_CMAPS:
            cached_name = _BUILTIN_CMAP_NAME_CACHE.get(cmap)
            if cached_name is not None:
                return cached_name
        s_cmap = cmap.strip()
        custom = _lookup_custom_cmap(s_cmap)
        if custom is not None:
            cm = custom
        else:
            resolved = resolve_cmap_name(s_cmap)
            # If s_cmap is a single color name (e.g. "indigo9", "red9") rather than
            # a registered colormap, build a monochromatic white->color colormap.
            if resolved is not None and resolved.lower() == s_cmap.lower():
                base_s, _, _ = _split_cmap_suffixes(s_cmap)
                is_known = _is_builtin_cmap(s_cmap) or (
                    bool(base_s) and _is_builtin_cmap(base_s)
                )
                if not is_known:
                    try:
                        rgba = parse_color_rgba(s_cmap)
                        cm = Colormap(
                            ["#ffffff", rgba_to_hex(rgba, include_alpha=False)]
                        )
                    except (ValueError, KeyError, TypeError):
                        return resolved or self._default_cmap()
                else:
                    if not _CUSTOM_CMAPS and len(_BUILTIN_CMAP_NAME_CACHE) < 512:
                        _BUILTIN_CMAP_NAME_CACHE[cmap] = resolved
                    return resolved
            else:
                out_name = resolved or self._default_cmap()
                if (
                    not _CUSTOM_CMAPS
                    and resolved
                    and len(_BUILTIN_CMAP_NAME_CACHE) < 512
                ):
                    _BUILTIN_CMAP_NAME_CACHE[cmap] = out_name
                return out_name
    elif callable(cmap) and (hasattr(cmap, "N") or hasattr(cmap, "_lut")):
        # Matplotlib Colormap (e.g. ListedColormap / LinearSegmentedColormap from Seaborn)
        xs = np.linspace(0.0, 1.0, 256)
        rgba_arr = np.asarray(cmap(xs), dtype=np.float64)
        if rgba_arr.ndim == 2 and rgba_arr.shape[1] in (3, 4):
            lut = np.empty((256, 4), dtype=np.uint8)
            lut[:, :3] = np.clip(np.round(rgba_arr[:, :3] * 255.0), 0, 255).astype(
                np.uint8
            )
            if rgba_arr.shape[1] == 4:
                lut[:, 3] = np.clip(np.round(rgba_arr[:, 3] * 255.0), 0, 255).astype(
                    np.uint8
                )
            else:
                lut[:, 3] = 255
            self._cmap_counter += 1
            unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
            lut_list = lut.tolist()
            self._handle.register_colormap(unique_name, lut_list)
            self._registered_cmaps[unique_name] = Colormap(
                [
                    (r / 255.0, g / 255.0, b / 255.0, a / 255.0)
                    for r, g, b, a in lut_list
                ]
            )
            return unique_name
        return resolve_cmap_name(getattr(cmap, "name", None)) or self._default_cmap()
    else:
        cmap_arg: Any = cmap
        return resolve_cmap_name(cmap_arg) or self._default_cmap()

    if cm.is_custom_or_sliced() or bool(kw):
        self._cmap_counter += 1
        unique_name = f"__mp_cmap_{self._id}_{self._cmap_counter}"
        self._handle.register_colormap(unique_name, cm.to_lut(256))
        self._registered_cmaps[unique_name] = cm
        return unique_name
    return resolve_cmap_name(cm) or self._default_cmap()


def _axes_find_ax_spec_in_doc(
    spec_doc: dict[str, object], ax_id: int
) -> dict[str, object] | None:
    from ._spec_tree import find_axes_spec

    return find_axes_spec(spec_doc, ax_id)


def _axes_current_series_count(self: Axes | _AxesMixinHost) -> int:
    try:
        return int(self._handle.axes_series_count(self._id))
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to query axes_series_count: %s", exc)
        return 0


def _axes_color_to_spec_rgba(
    c: object, default_alpha: float = 1.0
) -> dict[str, float] | None:
    if c is None:
        return None
    if isinstance(c, dict) and all(k in c for k in ("r", "g", "b")):
        return {
            "r": float(c["r"]),
            "g": float(c["g"]),
            "b": float(c["b"]),
            "a": float(c.get("a", default_alpha)),
        }
    if isinstance(c, (tuple, list, np.ndarray)):
        arr = np.asarray(c, dtype=np.float64).ravel()
        if arr.size in (3, 4):
            r, g, b = float(arr[0]), float(arr[1]), float(arr[2])
            a = float(arr[3]) if arr.size == 4 else float(default_alpha)
            return {
                "r": max(0.0, min(1.0, r)),
                "g": max(0.0, min(1.0, g)),
                "b": max(0.0, min(1.0, b)),
                "a": max(0.0, min(1.0, a)),
            }
    if isinstance(c, str):
        try:
            r, g, b, a = parse_color_rgba(c)
            return {"r": float(r), "g": float(g), "b": float(b), "a": float(a)}
        except (ValueError, KeyError, TypeError):
            return None
    return None


def _axes_sync_artist_color(
    self: Axes | _AxesMixinHost, artist: _ArtistHandle, c: object
) -> None:
    rgba = self._color_to_spec_rgba(
        c, default_alpha=float(artist.alpha) if artist.alpha is not None else 1.0
    )
    if rgba is None:
        return
    try:
        idxs = getattr(artist, "_series_indices", None) or (
            [artist._series_idx] if artist._series_idx is not None else []
        )
        if not idxs:
            return
        self._handle.set_series_color(
            self._id,
            [int(i) for i in idxs],
            float(rgba["r"]),
            float(rgba["g"]),
            float(rgba["b"]),
            float(rgba["a"]),
        )
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to sync artist color to native handle: %s", exc)


def _axes_sync_artist_facecolors(
    self: Axes | _AxesMixinHost, artist: _ArtistHandle, c: object
) -> None:
    if c is None:
        return
    try:
        s_idx = artist._series_idx
        if s_idx is None:
            return
        rgba_list: list[tuple[float, float, float, float]] = []
        if isinstance(c, str):
            col_d = self._color_to_spec_rgba(c)
            if col_d is not None:
                rgba_list = [
                    (
                        float(col_d["r"]),
                        float(col_d["g"]),
                        float(col_d["b"]),
                        float(col_d["a"]),
                    )
                ]
        else:
            try:
                c_arr = np.asarray(c, dtype=np.float64)
                if c_arr.ndim == 1 and c_arr.size in (3, 4):
                    col_d = self._color_to_spec_rgba(c_arr)
                    if col_d is not None:
                        rgba_list = [
                            (
                                float(col_d["r"]),
                                float(col_d["g"]),
                                float(col_d["b"]),
                                float(col_d["a"]),
                            )
                        ]
                elif c_arr.ndim == 2 and c_arr.shape[1] in (3, 4):
                    for row in c_arr:
                        col_d = self._color_to_spec_rgba(row)
                        if col_d is not None:
                            rgba_list.append(
                                (
                                    float(col_d["r"]),
                                    float(col_d["g"]),
                                    float(col_d["b"]),
                                    float(col_d["a"]),
                                )
                            )
            except (TypeError, ValueError):
                if isinstance(c, (list, tuple)):
                    for item in c:
                        col_d = self._color_to_spec_rgba(item)
                        if col_d is not None:
                            rgba_list.append(
                                (
                                    float(col_d["r"]),
                                    float(col_d["g"]),
                                    float(col_d["b"]),
                                    float(col_d["a"]),
                                )
                            )
        if not rgba_list:
            return

        def _q(tup: tuple[float, float, float, float]) -> tuple[int, int, int, int]:
            return (
                round(max(0.0, min(1.0, tup[0])) * 255.0),
                round(max(0.0, min(1.0, tup[1])) * 255.0),
                round(max(0.0, min(1.0, tup[2])) * 255.0),
                round(max(0.0, min(1.0, tup[3])) * 255.0),
            )

        cur_idxs_raw = getattr(artist, "_series_indices", None)
        cur_idxs = [int(i) for i in cur_idxs_raw] if cur_idxs_raw else [int(s_idx)]

        # Uniform color (single scalar or repeated identical list): recolor every active
        # native scatter series in place without altering series indices or row masks.
        first_q = _q(rgba_list[0])
        if len(rgba_list) == 1 or all(_q(t) == first_q for t in rgba_list[1:]):
            r, g, b, a = rgba_list[0]
            self._handle.set_series_color(self._id, cur_idxs, r, g, b, a)
            return

        fin_rows = getattr(artist, "_finite_orig_rows", None)
        n_orig = getattr(artist, "_n_original_rows", None)
        n_fin = len(fin_rows) if fin_rows is not None else int(artist._offsets.shape[0])
        if len(rgba_list) == n_fin:
            rgba_fin = rgba_list
        elif n_orig is not None and len(rgba_list) == n_orig and fin_rows is not None:
            rgba_fin = [rgba_list[r] for r in fin_rows]
        else:
            return

        cur_masks_fin = getattr(artist, "_split_masks_finite", None)
        cur_masks_orig = getattr(artist, "_split_masks", None)
        if (
            len(cur_idxs) > 1
            and cur_masks_fin is not None
            and len(cur_masks_fin) == len(cur_idxs)
        ):
            if cur_masks_orig is None or len(cur_masks_orig) != len(cur_idxs):
                cur_masks_orig = (
                    [
                        [fin_rows[i] for i in m if i < len(fin_rows)]
                        for m in cur_masks_fin
                    ]
                    if fin_rows is not None
                    else [list(m) for m in cur_masks_fin]
                )
            new_idxs: list[int] = []
            new_masks_fin: list[list[int]] = []
            new_masks_orig: list[list[int]] = []
            for ser_i, fm, om in zip(
                cur_idxs, cur_masks_fin, cur_masks_orig, strict=True
            ):
                sub_rgba = [rgba_fin[p] for p in fm if p < len(rgba_fin)]
                if not sub_rgba:
                    new_idxs.append(ser_i)
                    new_masks_fin.append(list(fm))
                    new_masks_orig.append(list(om))
                    continue
                sub_q0 = _q(sub_rgba[0])
                if len(sub_rgba) == 1 or all(_q(t) == sub_q0 for t in sub_rgba[1:]):
                    r, g, b, a = sub_rgba[0]
                    self._handle.set_series_color(self._id, [ser_i], r, g, b, a)
                    new_idxs.append(ser_i)
                    new_masks_fin.append(list(fm))
                    new_masks_orig.append(list(om))
                else:
                    sub_res = self._handle.set_scatter_facecolors(
                        self._id, ser_i, sub_rgba
                    )
                    if sub_res is None:
                        new_idxs.append(ser_i)
                        new_masks_fin.append(list(fm))
                        new_masks_orig.append(list(om))
                        continue
                    sub_new_idxs, sub_local_masks = sub_res
                    if sub_local_masks is not None and len(sub_local_masks) == len(
                        sub_new_idxs
                    ):
                        for s_new, loc_m in zip(
                            sub_new_idxs, sub_local_masks, strict=True
                        ):
                            new_idxs.append(int(s_new))
                            new_masks_fin.append([fm[k] for k in loc_m if k < len(fm)])
                            new_masks_orig.append([om[k] for k in loc_m if k < len(om)])
                    else:
                        new_idxs.append(ser_i)
                        new_masks_fin.append(list(fm))
                        new_masks_orig.append(list(om))
            artist._series_indices = new_idxs
            artist._split_masks_finite = new_masks_fin
            artist._split_masks = new_masks_orig
            return

        res = self._handle.set_scatter_facecolors(self._id, int(cur_idxs[0]), rgba_fin)
        if res is None:
            self._sync_artist_color(artist, c)
            return
        new_indices, split_masks = res
        if split_masks is not None:
            artist._series_indices = [int(i) for i in new_indices]
            artist._split_masks_finite = [list(m) for m in split_masks]
            if fin_rows is not None and len(fin_rows) > 0:
                artist._split_masks = [
                    [fin_rows[i] for i in m if i < len(fin_rows)] for m in split_masks
                ]
            else:
                artist._split_masks = [list(m) for m in split_masks]
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to sync scatter facecolors to native handle: %s", exc)


def _axes_sync_artist_sizes(
    self: Axes | _AxesMixinHost, artist: _ArtistHandle, s: object
) -> None:
    if s is None:
        return
    try:
        sz_arr = np.asarray(s, dtype=np.float64).ravel()
        if sz_arr.size == 0:
            return
        idxs = getattr(artist, "_series_indices", None) or (
            [artist._series_idx] if artist._series_idx is not None else []
        )
        if not idxs:
            return
        masks = getattr(artist, "_split_masks", None)
        fin_rows = getattr(artist, "_finite_orig_rows", None)
        n_orig = getattr(artist, "_n_original_rows", None)
        if (
            fin_rows is not None
            and sz_arr.size == len(fin_rows)
            and (n_orig is None or sz_arr.size != n_orig)
        ):
            masks = getattr(artist, "_split_masks_finite", masks)
        self._handle.set_scatter_sizes(
            self._id,
            [int(i) for i in idxs],
            sz_arr,
            masks,
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to sync scatter sizes to native handle: %s", exc)


def _axes_sync_artist_offsets(
    self: Axes | _AxesMixinHost, artist: _ArtistHandle, offsets: np.ndarray
) -> None:
    idxs = getattr(artist, "_series_indices", None) or (
        [artist._series_idx] if artist._series_idx is not None else []
    )
    if not idxs:
        artist._offsets = offsets.copy()
        return

    nrows = int(offsets.shape[0])
    n_orig = getattr(artist, "_n_original_rows", None)
    fin_rows = getattr(artist, "_finite_orig_rows", None)
    n_fin = len(fin_rows) if fin_rows is not None else int(artist._offsets.shape[0])

    if nrows == n_fin:
        masks = getattr(artist, "_split_masks_finite", None)
        if masks is None and (n_orig is None or n_orig == n_fin):
            masks = getattr(artist, "_split_masks", None)
        updated_offsets = offsets.copy()
    elif n_orig is not None and nrows == n_orig:
        masks = getattr(artist, "_split_masks", None)
        if fin_rows is not None:
            updated_offsets = (
                offsets[fin_rows].copy()
                if fin_rows
                else np.empty((0, 2), dtype=np.float64)
            )
        else:
            updated_offsets = offsets.copy()
    else:
        expected = (
            f"{n_fin} or {n_orig}"
            if (n_orig is not None and n_orig != n_fin)
            else f"{n_fin}"
        )
        raise ValueError(
            f"offsets length ({nrows}) does not match scatter size ({expected})"
        )

    self._handle.set_scatter_offsets(
        self._id,
        [int(i) for i in idxs],
        np.ascontiguousarray(offsets, dtype=np.float64),
        masks,
    )
    artist._offsets = updated_offsets


def _axes_resolve_call_cycle(
    self: Axes | _AxesMixinHost,
    cycle: Any = None,
    cycle_kw: dict[str, Any] | None = None,
) -> list[str] | None:
    if cycle is None and not cycle_kw:
        return None
    kw = dict(cycle_kw) if cycle_kw else {}
    if cycle is not None:
        c_obj = Cycle(cycle, **kw) if (kw or not isinstance(cycle, Cycle)) else cycle
    else:
        c_obj = Cycle(**kw)
    colors = c_obj.to_list()
    return colors if colors else None


def _axes_resolve_call_cycle_entries(
    self: Axes | _AxesMixinHost,
    cycle: Any = None,
    cycle_kw: dict[str, Any] | None = None,
    *,
    n_items: int = 1,
) -> tuple[list[dict[str, object]], int] | None:
    """Resolve full property-cycle dicts (color, linestyle, marker, sizes, edgecolors, etc.)
    and maintain per-axes cursor across repeated 1D calls using the same (cycle, cycle_kw)."""
    if cycle is None and not cycle_kw:
        return None
    kw = dict(cycle_kw) if cycle_kw else {}
    # Build a stable cache key so sequential calls with the same cycle advance the cursor
    try:
        kw_key = tuple(sorted((k, repr(v)) for k, v in kw.items()))
    except (TypeError, ValueError):
        kw_key = ()
    if isinstance(cycle, Cycle):
        cyc_key: object = ("Cycle", id(cycle), tuple(cycle.to_list()))
    else:
        cyc_key = ("Spec", repr(cycle))
    sig = (cyc_key, kw_key)

    # When cycling a monochromatic / colormap string over N > 1 columns without explicit N, sample N colors
    build_kw = dict(kw)
    if (
        isinstance(cycle, str)
        and n_items > 1
        and "N" not in build_kw
        and "samples" not in build_kw
    ):
        try:
            Cycle(cycle)
            # Discrete palette cycles (e.g. '538', 'colorblind') keep their fixed colors;
            # continuous/monochromatic colormaps (e.g. 'black', 'Blues', 'viridis') sample N evenly.
            mp_palettes = getattr(_colors_mod, "_PALETTES", None)
            if mp_palettes is not None and cycle.strip().lower() not in mp_palettes:
                build_kw["N"] = int(n_items)
        except (ValueError, KeyError, TypeError, AttributeError) as _exc:
            _LOGGER.debug(
                "_axes_core_sync._axes_resolve_call_cycle_entries: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )

    # When passing an existing Cycle with left/right/N in cycle_kw (e.g. Cycle('Blues','Reds') + {'N':10,'left':0.3}),
    # resample the underlying colors with left/right slicing so index 0 isn't near-white.
    if isinstance(cycle, Cycle) and build_kw:
        left_v = build_kw.pop("left", None)
        right_v = build_kw.pop("right", None)
        n_req = build_kw.pop("N", build_kw.pop("samples", None))
        base_cols = cycle.to_list()
        if (left_v is not None or right_v is not None) and len(base_cols) >= 2:
            # Re-sample colors from [left, right] along each sub-ramp or across the palette
            l_f = float(left_v) if left_v is not None else 0.0
            r_f = float(right_v) if right_v is not None else 1.0
            n_out = int(n_req) if n_req is not None else len(base_cols)
            # Detect concatenated ramps (e.g. 6 Blues + 6 Reds) vs single ramp
            n_base = len(base_cols)
            if n_base >= 6 and n_base % 2 == 0:
                half = n_base // 2
                cm1 = Colormap(base_cols[:half])
                cm2 = Colormap(base_cols[half:])
                n1 = (n_out + 1) // 2
                n2 = n_out - n1
                cols1 = [
                    cm1.sample(float(t)) for t in np.linspace(l_f, r_f, max(1, n1))
                ]
                cols2 = (
                    [cm2.sample(float(t)) for t in np.linspace(l_f, r_f, max(1, n2))]
                    if n2 > 0
                    else []
                )
                sampled = cols1 + cols2
            else:
                cm = Colormap(base_cols)
                sampled = [
                    cm.sample(float(t)) for t in np.linspace(l_f, r_f, max(1, n_out))
                ]
            c_obj = Cycle(sampled, **build_kw)
        else:
            if n_req is not None:
                build_kw["N"] = n_req
            c_obj = Cycle(cycle, **build_kw)
    elif cycle is not None:
        c_obj = (
            Cycle(cycle, **build_kw)
            if (build_kw or not isinstance(cycle, Cycle))
            else cycle
        )
    else:
        c_obj = Cycle(**build_kw)

    by_key = c_obj.by_key()
    if not by_key:
        return None
    lengths = [len(v) for v in by_key.values() if isinstance(v, (list, tuple))]
    n_cyc = max(lengths) if lengths else 0
    if n_cyc == 0:
        return None
    entries: list[dict[str, object]] = []
    for i in range(n_cyc):
        ent: dict[str, object] = {}
        for k, vals in by_key.items():
            if isinstance(vals, (list, tuple)) and len(vals) > 0:
                ent[k] = vals[i % len(vals)]
        entries.append(ent)

    if self._call_cycle_state is not None and self._call_cycle_state[0] == sig:
        start_idx = self._call_cycle_state[1]
    else:
        start_idx = 0
    self._call_cycle_state = (sig, start_idx + max(1, int(n_items)))
    return (entries, start_idx)


def _is_strictly_decreasing_1d(arr: object) -> bool | None:
    """Return True if finite elements are strictly decreasing (>= 2), False if not, None if < 2 finite."""
    xv = _to_float_array(arr).ravel()
    n = xv.size
    if n < 2:
        return None
    # O(1) fast rejection for the common ascending/constant finite case
    v0 = float(xv[0])
    v1 = float(xv[1])
    if v0 == v0 and v1 == v1 and abs(v0) != float("inf") and abs(v1) != float("inf"):
        if not (v0 > v1):
            return False
    # Fast path when all elements are finite (avoids copying via boolean indexing)
    if bool(np.isfinite(xv).all()):
        return bool((xv[:-1] > xv[1:]).all())
    xf = xv[np.isfinite(xv)]
    if xf.size < 2:
        return None
    return bool((xf[:-1] > xf[1:]).all())


def _axes_maybe_auto_reverse(
    self: Axes | _AxesMixinHost,
    x_arr: object = None,
    y_arr: object = None,
) -> None:
    """Auto-invert x and/or y axis only when all plotted series are strictly decreasing and not overridden."""
    if x_arr is not None and not (
        self._seen_non_decreasing_x and not self._auto_inverted_x
    ):
        try:
            is_strict_dec = _is_strictly_decreasing_1d(x_arr)
            if is_strict_dec is True:
                if (
                    not self._seen_non_decreasing_x
                    and not self._user_xlim
                    and not self._user_invert_x
                    and not self._invert_x
                ):
                    self._invert_x = True
                    self._auto_inverted_x = True
                    self._handle.format_axes_basic(self._id, invert_x=True)
            elif is_strict_dec is False:
                self._seen_non_decreasing_x = True
                if self._auto_inverted_x and not self._user_invert_x:
                    self._invert_x = False
                    self._auto_inverted_x = False
                    self._handle.format_axes_basic(self._id, invert_x=False)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to sync auto-inversion on x-axis: %s", exc)
    if y_arr is not None and not (
        self._seen_non_decreasing_y and not self._auto_inverted_y
    ):
        try:
            is_strict_dec = _is_strictly_decreasing_1d(y_arr)
            if is_strict_dec is True:
                if (
                    not self._seen_non_decreasing_y
                    and not self._user_ylim
                    and not self._user_invert_y
                    and not self._invert_y
                ):
                    self._invert_y = True
                    self._auto_inverted_y = True
                    self._handle.format_axes_basic(self._id, invert_y=True)
            elif is_strict_dec is False:
                self._seen_non_decreasing_y = True
                if self._auto_inverted_y and not self._user_invert_y:
                    self._invert_y = False
                    self._auto_inverted_y = False
                    self._handle.format_axes_basic(self._id, invert_y=False)
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to sync auto-inversion on y-axis: %s", exc)


def _axes_convert_pint_axis(
    self: Axes | _AxesMixinHost, val: Any, axis: str, autoformat: bool
) -> tuple[object, str | None]:
    """Convert a Pint Quantity to this axes' active unit (or record its unit on first use)."""
    if not _is_duck_pint_quantity(val):
        return val, None
    attr = "_x_unit" if axis == "x" else "_y_unit"
    active_unit = getattr(self, attr, None)
    if active_unit is None:
        setattr(self, attr, getattr(val, "units", None))
        lbl = _format_pint_label(val) if autoformat else None
        return val.magnitude, lbl
    # Convert subsequent series to the active axis unit
    converted = val
    if hasattr(val, "to"):
        try:
            converted = val.to(active_unit)
        except (AttributeError, TypeError, ValueError):
            converted = val
    return converted.magnitude, None
