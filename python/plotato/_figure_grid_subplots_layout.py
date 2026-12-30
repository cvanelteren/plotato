"""Grid layout, sizing, and ``FigureHandle`` construction helper for ``subplots``."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast
from ._typing import ArrayLike, ColorLike, ColorSequence, LabelLike

import numpy as np

from ._figure_grid_axes import Proj
from ._figure_grid_proj import (
    _default_proj_aspect,
    _extract_astropy_wcs_params,
    _extract_cartopy_crs_params,
    _parse_mosaic_array,
)
from ._figure_helpers import (
    JOURNAL_SIZES,
    _coerce_unit_in,
    _normalize_figure_facecolor,
    _parse_share_arg,
)
from ._plotato import FigureHandle, available_journals
from ._plotato import journal_preset_info as _journal_preset_info
from ._typing import BackendName
from .rc import rc

if TYPE_CHECKING:
    from .figure import Figure
    from .gridspec import GridSpec

_CACHED_FIGURE_CLS: type[Figure] | None = None
_CACHED_GRIDSPEC_CLS: type[GridSpec] | None = None


def _resolve_subplots_layout(
    *,
    nrows: int | ArrayLike | GridSpec,
    ncols: int,
    array: ArrayLike | None,
    width_ratios: Sequence[float] | None,
    wratios: Sequence[float] | None,
    height_ratios: Sequence[float] | None,
    hratios: Sequence[float] | None,
    refwidth: float | str | None,
    ref_width_in: float | str | None,
    axwidth: float | str | None,
    refheight: float | str | None,
    axheight: float | str | None,
    refaspect: float | None,
    ref_aspect: float | None,
    aspect: float | None,
    refnum: int | None,
    ref: int | None,
    journal: str | None,
    columns: float,
    figwidth: float | str | None,
    figheight: float | str | None,
    wspace: float | str | Sequence[float | str] | None,
    hspace: float | str | Sequence[float | str] | None,
    space: float | str | Sequence[float | str] | None,
    left: float | str | None,
    right: float | str | None,
    top: float | str | None,
    bottom: float | str | None,
    leftlabels: LabelLike | None,
    toplabels: LabelLike | None,
    collabels: LabelLike | None,
    rowlabels: LabelLike | None,
    share: bool | int | str | None,
    sharex: bool | int | str | None,
    sharey: bool | int | str | None,
    share_x: bool | int | str | None,
    share_y: bool | int | str | None,
    span: bool | int | None,
    spanx: bool | int | None,
    spany: bool | int | None,
    span_x: bool | int | None,
    span_y: bool | int | None,
    figsize: tuple[float | str, float | str] | None,
    size_in: tuple[float | str, float | str] | None,
    dpi: float | None,
    theme: str | None,
    facecolor: ColorLike | ColorSequence | None,
    backend: BackendName | str | None,
    proj: Any,
    projection: Any,
    subplot_kw: dict[str, Any] | None,
    gridspec_kw: dict[str, Any] | None,
    suptitle: str | None,
    figtitle: str | None,
    abc: bool | int | str | None,
    abcloc: str | None,
    abc_loc: str | None,
    align_row_titles: bool,
    innerpad: float | str | None,
    pad: float | str | None,
    align: bool | int | None,
    alignx: bool | int | None,
    aligny: bool | int | None,
) -> tuple[Figure, FigureHandle, dict[str, Any]]:
    """Resolve grid geometry, sizing, journal presets, and construct ``Figure`` + ``FigureHandle``."""
    global _CACHED_GRIDSPEC_CLS, _CACHED_FIGURE_CLS
    norm_facecolor = (
        _normalize_figure_facecolor(facecolor) if facecolor is not None else None
    )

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

    if type(nrows) is not int:
        gs_cls = _CACHED_GRIDSPEC_CLS
        if gs_cls is None:
            from .gridspec import GridSpec as gs_cls

            _CACHED_GRIDSPEC_CLS = gs_cls
        if isinstance(nrows, gs_cls):
            gs_kw = nrows.to_subplots_kwargs()  # type: ignore[attr-defined]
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

    eff_dpi = float(dpi) if dpi is not None else float(dict.__getitem__(rc, "dpi"))
    eff_theme = theme if theme is not None else str(dict.__getitem__(rc, "theme"))

    raw_sx = (
        share_x if share_x is not None else (sharex if sharex is not None else share)
    )
    raw_sy = (
        share_y if share_y is not None else (sharey if sharey is not None else share)
    )
    if rc._explicit:
        if raw_sx is None and "subplots.share" in rc._explicit:
            raw_sx = dict.__getitem__(rc, "subplots.share")
        if raw_sy is None and "subplots.share" in rc._explicit:
            raw_sy = dict.__getitem__(rc, "subplots.share")
    sx_mode, sx_lvl = _parse_share_arg(raw_sx)
    sy_mode, sy_lvl = _parse_share_arg(raw_sy)

    default_span = bool(dict.__getitem__(rc, "subplots.span") if span is None else span)
    x_override = span_x if span_x is not None else spanx
    y_override = span_y if span_y is not None else spany
    spx = default_span if x_override is None else bool(x_override)
    spy = default_span if y_override is None else bool(y_override)
    eff_abc = abc if abc is not None else dict.__getitem__(rc, "abc")
    eff_abcloc = (
        abcloc
        if abcloc is not None
        else (abc_loc if abc_loc is not None else str(dict.__getitem__(rc, "abcloc")))
    )

    mosaic_ids: list[int] | None = None
    mosaic_cells: list[tuple[int, int, int, int]] | None = None

    if isinstance(nrows, (int, np.integer)):
        is_mosaic = False
        grid_rows = int(nrows)
        grid_cols = int(ncols)
    else:
        is_mosaic = True
        grid_rows, grid_cols, mosaic_cells, mosaic_ids = _parse_mosaic_array(
            cast("ArrayLike", nrows)
        )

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
    ref_proj_item = None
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
        base_ref_w = float(dict.__getitem__(rc, "refwidth")) / wr_span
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

    Figure = _CACHED_FIGURE_CLS
    if Figure is None:
        from .figure import Figure as _FigCls

        _CACHED_FIGURE_CLS = _FigCls
        Figure = _FigCls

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

    ctx = {
        "norm_facecolor": norm_facecolor,
        "suptitle": suptitle,
        "toplabels": toplabels,
        "leftlabels": leftlabels,
        "innerpad": innerpad,
        "align": align,
        "wspace": wspace,
        "hspace": hspace,
        "left": left,
        "right": right,
        "top": top,
        "bottom": bottom,
        "eff_dpi": eff_dpi,
        "eff_theme": eff_theme,
        "sx_lvl": sx_lvl,
        "sy_lvl": sy_lvl,
        "spx": spx,
        "spy": spy,
        "eff_abc": eff_abc,
        "eff_abcloc": eff_abcloc,
        "mosaic_ids": mosaic_ids,
        "ref_num_val": ref_num_val,
        "rw_explicit": rw_explicit,
        "rh_in": rh_in,
        "ra_val": ra_val,
        "target_ref_aspect": target_ref_aspect,
        "rust_journal_preset": rust_journal_preset,
        "final_size_in": final_size_in,
    }
    return fig, handle, ctx
