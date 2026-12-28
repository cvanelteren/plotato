"""Layout construction, dendrogram rendering, and heatmap drawing for clustermap."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, cast
from .._typing import ArrayLike, ColormapLike, DataContainer, NormLike

import numpy as np

from .. import _plotato
from .._bridge import axes_bridge
from ..axes import Axes, Mappable
from ..figure import Figure, figure
from ..gridspec import GridSpec
from ._clustermap_data import (
    _AxisSpec,
    _ColorTrack,
    _extract_2d_matrix,
    _ExtractedMatrix,
    _normalize_axis_spec,
    _scale_along_axis,
    _validate_metric_method,
)
from ._clustermap_tracks import (
    _annotate_custom_2d,
    _make_annot_formatter,
    _parse_color_tracks,
    _parse_ratio_pair,
    _render_color_tracks,
    _resolve_ticks,
)
from ._common import validate_finite_scalar


@dataclass
class _PreparedClustermap:
    """Validated and clustered inputs ready for GridSpec figure construction."""

    extracted: _ExtractedMatrix
    processed: np.ndarray
    data2d: np.ndarray
    nrows: int
    ncols: int
    mask_arr: np.ndarray | None
    custom_annot_arr: np.ndarray | None
    annot_numeric: bool
    row_tracks: list[_ColorTrack]
    col_tracks: list[_ColorTrack]
    row_linkage: dict[str, Any] | None
    col_linkage: dict[str, Any] | None
    row_order: list[int]
    col_order: list[int]
    eff_vmin: float | None
    eff_vmax: float | None
    eff_center: float | None
    hm_kw: dict[str, Any]


@dataclass
class _ClustermapPanels:
    """Figure and panel axes created for a clustermap layout."""

    fig: Figure
    ax_heatmap: Axes
    ax_row_dendrogram: Axes | None
    ax_col_dendrogram: Axes | None
    ax_row_colors: Axes | None
    ax_col_colors: Axes | None
    hm_row: int
    hm_col: int


def _prepare_clustermap_inputs(
    data: ArrayLike | DataContainer,
    *,
    metric: str,
    method: str,
    row_cluster: bool,
    col_cluster: bool,
    row_colors: Any,
    col_colors: Any,
    z_score: _AxisSpec | None,
    standard_scale: _AxisSpec | None,
    center: float | None,
    vmin: float | None,
    vmax: float | None,
    annot: bool | Any,
    row_color_labels: Sequence[str] | None,
    col_color_labels: Sequence[str] | None,
    mask: Any,
    heatmap_kwargs: Mapping[str, Any],
) -> _PreparedClustermap:
    if z_score is not None and standard_scale is not None:
        raise ValueError("Cannot specify both 'z_score' and 'standard_scale'")
    if row_cluster or col_cluster:
        _validate_metric_method(metric, method)

    eff_vmin = validate_finite_scalar(vmin, "vmin")
    eff_vmax = validate_finite_scalar(vmax, "vmax")
    eff_center = validate_finite_scalar(center, "center")

    hm_kw: dict[str, Any] = dict(heatmap_kwargs)
    if "aspect" in hm_kw:
        aspect_val = hm_kw["aspect"]
        if aspect_val is None:
            hm_kw.pop("aspect")
        elif isinstance(aspect_val, str) and aspect_val.strip().lower() == "auto":
            hm_kw["aspect"] = "auto"
        else:
            raise ValueError(
                f"heatmap_kwargs['aspect']={aspect_val!r} is not supported in clustermap "
                "because a fixed heatmap aspect breaks dendrogram and color-track alignment; "
                "use figsize=(width, height) to control proportions instead."
            )
    if hm_kw.pop("extent", None) is not None:
        raise ValueError(
            "heatmap_kwargs['extent'] is not supported in clustermap "
            "because cell coordinates are locked to [-0.5, n - 0.5] for dendrogram alignment."
        )
    if bool(hm_kw.pop("transpose", False)):
        raise ValueError(
            "heatmap_kwargs['transpose']=True is not supported in clustermap; "
            "transpose the input data directly before calling clustermap()."
        )

    extracted = _extract_2d_matrix(data)
    raw_values = extracted.values
    nrows, ncols = raw_values.shape
    if nrows == 0 or ncols == 0:
        raise ValueError(
            f"clustermap data must be non-empty, got shape ({nrows}, {ncols})"
        )

    mask_arr: np.ndarray | None = None
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != (nrows, ncols):
            raise ValueError(
                f"mask shape {mask_arr.shape} must match data shape ({nrows}, {ncols})"
            )

    custom_annot_arr: np.ndarray | None = None
    annot_numeric = False
    if isinstance(annot, (bool, np.bool_)):
        annot_numeric = bool(annot)
    elif annot is not None:
        custom_annot_arr = np.asarray(annot, dtype=object)
        if custom_annot_arr.shape != (nrows, ncols):
            raise ValueError(
                f"2D annot array shape {custom_annot_arr.shape} must match data shape ({nrows}, {ncols})"
            )

    if z_score is not None:
        processed = _scale_along_axis(
            raw_values, _normalize_axis_spec(z_score, "z_score"), mode="zscore"
        )
    elif standard_scale is not None:
        processed = _scale_along_axis(
            raw_values,
            _normalize_axis_spec(standard_scale, "standard_scale"),
            mode="minmax",
        )
    else:
        processed = np.ascontiguousarray(
            np.where(np.isfinite(raw_values), raw_values, np.nan), dtype=np.float64
        )

    row_tracks = _parse_color_tracks(
        row_colors, nrows, extracted.row_index_keys, row_color_labels, "row_colors"
    )
    col_tracks = _parse_color_tracks(
        col_colors, ncols, extracted.col_index_keys, col_color_labels, "col_colors"
    )

    row_linkage: dict[str, Any] | None = None
    if row_cluster:
        row_linkage = dict(
            _plotato.hierarchical_cluster_py(
                processed, metric=str(metric), method=str(method)
            )
        )
        row_order = [int(i) for i in row_linkage["leaf_order"]]
    else:
        row_order = list(range(nrows))

    col_linkage: dict[str, Any] | None = None
    if col_cluster:
        col_linkage = dict(
            _plotato.hierarchical_cluster_py(
                np.ascontiguousarray(processed.T),
                metric=str(metric),
                method=str(method),
            )
        )
        col_order = [int(j) for j in col_linkage["leaf_order"]]
    else:
        col_order = list(range(ncols))

    plot_source = (
        np.where(mask_arr, np.nan, processed) if mask_arr is not None else processed
    )
    data2d = np.ascontiguousarray(
        plot_source[np.ix_(row_order, col_order)], dtype=np.float64
    )

    return _PreparedClustermap(
        extracted=extracted,
        processed=processed,
        data2d=data2d,
        nrows=nrows,
        ncols=ncols,
        mask_arr=mask_arr,
        custom_annot_arr=custom_annot_arr,
        annot_numeric=annot_numeric,
        row_tracks=row_tracks,
        col_tracks=col_tracks,
        row_linkage=row_linkage,
        col_linkage=col_linkage,
        row_order=row_order,
        col_order=col_order,
        eff_vmin=eff_vmin,
        eff_vmax=eff_vmax,
        eff_center=eff_center,
        hm_kw=hm_kw,
    )


def _build_clustermap_figure(
    prep: _PreparedClustermap,
    *,
    metric: str,
    method: str,
    row_cluster: bool,
    col_cluster: bool,
    figsize: tuple[float, float] | None,
    cbar: bool,
    dendrogram_ratio: float | tuple[float, float],
    colors_ratio: float | tuple[float, float],
    wspace: float | None,
    hspace: float | None,
    dendrogram_color: str | None,
    dendrogram_linewidth: float,
    title: str | None,
    theme: str | None,
    dpi: float | None,
    tree_kws: Mapping[str, Any] | None,
) -> _ClustermapPanels:
    row_dend_ratio, col_dend_ratio = _parse_ratio_pair(
        dendrogram_ratio, "dendrogram_ratio"
    )
    row_col_ratio, col_col_ratio = _parse_ratio_pair(colors_ratio, "colors_ratio")

    col_slots = (
        ([("row_dendrogram", row_dend_ratio)] if row_cluster else [])
        + (
            [("row_colors", row_col_ratio * len(prep.row_tracks))]
            if prep.row_tracks
            else []
        )
        + [("heatmap", 1.0)]
    )
    row_slots = (
        ([("col_dendrogram", col_dend_ratio)] if col_cluster else [])
        + (
            [("col_colors", col_col_ratio * len(prep.col_tracks))]
            if prep.col_tracks
            else []
        )
        + [("heatmap", 1.0)]
    )
    col_index = {name: idx for idx, (name, _) in enumerate(col_slots)}
    row_index = {name: idx for idx, (name, _) in enumerate(row_slots)}
    hm_row, hm_col = row_index["heatmap"], col_index["heatmap"]

    if figsize is not None:
        fw, fh = float(figsize[0]), float(figsize[1])
        if (not np.isfinite(fw)) or (not np.isfinite(fh)) or fw <= 0.0 or fh <= 0.0:
            raise ValueError(
                f"figsize entries must be finite and positive, got {figsize!r}"
            )
        eff_figsize = (fw, fh)
    else:
        extra_w = (
            (1.1 if row_cluster else 0.0)
            + 0.25 * len(prep.row_tracks)
            + (0.8 if cbar else 0.0)
        )
        extra_h = (1.1 if col_cluster else 0.0) + 0.25 * len(prep.col_tracks)
        eff_figsize = (
            float(np.clip(4.6 + 0.26 * prep.ncols + extra_w, 5.8, 12.0)),
            float(np.clip(4.4 + 0.22 * prep.nrows + extra_h, 5.2, 12.0)),
        )

    fig_kw: dict[str, Any] = {"figsize": eff_figsize, "share": False}
    if theme is not None:
        fig_kw["theme"] = theme
    if dpi is not None:
        fig_kw["dpi"] = dpi
    if title is not None:
        fig_kw["suptitle"] = title

    fig = figure(**fig_kw)
    gs = GridSpec(
        len(row_slots),
        len(col_slots),
        width_ratios=[r for _, r in col_slots],
        height_ratios=[r for _, r in row_slots],
        wspace=0.04 if wspace is None else float(wspace),
        hspace=0.04 if hspace is None else float(hspace),
    )

    ax_col_dendrogram = (
        fig.add_subplot(gs[row_index["col_dendrogram"], hm_col])
        if col_cluster
        else None
    )
    ax_col_colors = (
        fig.add_subplot(gs[row_index["col_colors"], hm_col])
        if prep.col_tracks
        else None
    )
    ax_row_dendrogram = (
        fig.add_subplot(gs[hm_row, col_index["row_dendrogram"]])
        if row_cluster
        else None
    )
    ax_row_colors = (
        fig.add_subplot(gs[hm_row, col_index["row_colors"]])
        if prep.row_tracks
        else None
    )
    ax_heatmap = fig.add_subplot(gs[hm_row, hm_col])

    used_cells = {(hm_row, hm_col)}
    if ax_col_dendrogram is not None:
        used_cells.add((row_index["col_dendrogram"], hm_col))
    if ax_col_colors is not None:
        used_cells.add((row_index["col_colors"], hm_col))
    if ax_row_dendrogram is not None:
        used_cells.add((hm_row, col_index["row_dendrogram"]))
    if ax_row_colors is not None:
        used_cells.add((hm_row, col_index["row_colors"]))

    if fig._grid is not None:
        for rr in range(len(row_slots)):
            for cc in range(len(col_slots)):
                if (rr, cc) not in used_cells and fig._grid[rr, cc] is not None:
                    fig.delaxes(fig._grid[rr, cc])

    eff_dend_color = dendrogram_color
    eff_dend_lw = float(dendrogram_linewidth)
    if tree_kws is not None:
        if (tc := tree_kws.get("color", tree_kws.get("c"))) is not None:
            eff_dend_color = str(tc)
        if (tlw := tree_kws.get("linewidth", tree_kws.get("lw"))) is not None:
            eff_dend_lw = float(tlw)

    if ax_row_dendrogram is not None and prep.row_linkage is not None:
        axes_bridge(ax_row_dendrogram).add_dendrogram(
            cast(Any, prep.row_linkage),
            orientation="left",
            color=eff_dend_color,
            linewidth=eff_dend_lw,
            metric=str(metric),
            method=str(method),
        )
        ax_row_dendrogram.format(invert_y=True)

    if ax_col_dendrogram is not None and prep.col_linkage is not None:
        axes_bridge(ax_col_dendrogram).add_dendrogram(
            cast(Any, prep.col_linkage),
            orientation="top",
            color=eff_dend_color,
            linewidth=eff_dend_lw,
            metric=str(metric),
            method=str(method),
        )

    return _ClustermapPanels(
        fig=fig,
        ax_heatmap=ax_heatmap,
        ax_row_dendrogram=ax_row_dendrogram,
        ax_col_dendrogram=ax_col_dendrogram,
        ax_row_colors=ax_row_colors,
        ax_col_colors=ax_col_colors,
        hm_row=hm_row,
        hm_col=hm_col,
    )


def _draw_clustermap_heatmap(
    prep: _PreparedClustermap,
    panels: _ClustermapPanels,
    *,
    row_cluster: bool,
    z_score: _AxisSpec | None,
    standard_scale: _AxisSpec | None,
    cmap: ColormapLike,
    robust: bool,
    fmt: str | None,
    annot_fontsize: float,
    annot_kws: Mapping[str, Any] | None,
    cbar: bool,
    cbar_label: str | None,
    cbar_loc: str,
    cbar_kw: Mapping[str, Any] | None,
    xticklabels: bool | int | Sequence[str] | Literal["auto"],
    yticklabels: bool | int | Sequence[str] | Literal["auto"],
    xlabel: str | None,
    ylabel: str | None,
    xrotation: float | None,
    yrotation: float | None,
    row_color_edgecolor: str,
    col_color_edgecolor: str,
    norm: NormLike,
    linewidths: float,
    linecolor: str,
) -> tuple[Mappable, dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    hm_kw = prep.hm_kw
    eff_vmin, eff_vmax, eff_center = prep.eff_vmin, prep.eff_vmax, prep.eff_center
    data2d, nrows, ncols = prep.data2d, prep.nrows, prep.ncols
    ax_heatmap = panels.ax_heatmap

    if norm is None:
        if (
            z_score is not None
            and eff_center is None
            and eff_vmin is None
            and eff_vmax is None
        ):
            eff_center = 0.0
        elif (
            standard_scale is not None
            and eff_vmin is None
            and eff_vmax is None
            and not robust
        ):
            eff_vmin, eff_vmax = 0.0, 1.0

        finite_vals = data2d[np.isfinite(data2d)]
        if finite_vals.size > 0:
            data_lo, data_hi = (
                tuple(float(v) for v in np.percentile(finite_vals, [2.0, 98.0]))
                if robust
                else (float(np.min(finite_vals)), float(np.max(finite_vals)))
            )
            if eff_center is not None:
                if eff_vmin is None and eff_vmax is None:
                    half = max(abs(data_lo - eff_center), abs(data_hi - eff_center))
                    half = 1.0 if (not np.isfinite(half) or half == 0.0) else half
                    eff_vmin, eff_vmax = eff_center - half, eff_center + half
                else:
                    eff_vmin = (
                        min(data_lo, eff_center) if eff_vmin is None else eff_vmin
                    )
                    eff_vmax = (
                        max(data_hi, eff_center) if eff_vmax is None else eff_vmax
                    )
            elif robust:
                eff_vmin = data_lo if eff_vmin is None else eff_vmin
                eff_vmax = data_hi if eff_vmax is None else eff_vmax
            elif eff_vmin is None and eff_vmax is None and data_lo == data_hi:
                eff_vmin, eff_vmax = data_lo - 1.0, data_hi + 1.0
        else:
            eff_vmin = 0.0 if eff_vmin is None else eff_vmin
            eff_vmax = 1.0 if eff_vmax is None else eff_vmax
        if (
            eff_center is not None
            and eff_vmin is not None
            and eff_vmax is not None
            and eff_vmin < eff_center < eff_vmax
        ):
            hm_kw.setdefault("vcenter", eff_center)
    else:
        hm_kw["norm"] = norm

    eff_lw = float(linewidths)
    if (nrows * ncols <= 25_000) or (eff_lw > 0.0):
        hm_kw.pop("aspect", None)
        hm_kw.setdefault("discrete", False)
        if eff_lw > 0.0:
            hm_kw.setdefault("edgecolors", linecolor)
            hm_kw.setdefault("linewidth", eff_lw)
        mappable = ax_heatmap.pcolormesh(
            np.arange(ncols + 1, dtype=np.float64) - 0.5,
            np.arange(nrows + 1, dtype=np.float64) - 0.5,
            data2d,
            cmap=cmap,
            vmin=eff_vmin,
            vmax=eff_vmax,
            **hm_kw,
        )
    else:
        hm_kw.setdefault("origin", "upper")
        hm_kw.setdefault("aspect", "auto")
        hm_kw.setdefault("interpolation", "nearest")
        mappable = ax_heatmap.imshow(
            data2d, cmap=cmap, vmin=eff_vmin, vmax=eff_vmax, **hm_kw
        )

    xticks_pos, xticks_lbl = _resolve_ticks(
        xticklabels, prep.extracted.col_labels, prep.col_order, "xticklabels"
    )
    yticks_pos, yticks_lbl = _resolve_ticks(
        yticklabels, prep.extracted.row_labels, prep.row_order, "yticklabels"
    )
    eff_xlabel = xlabel if xlabel is not None else prep.extracted.default_xlabel
    eff_ylabel = ylabel if ylabel is not None else prep.extracted.default_ylabel
    has_left_panel = row_cluster or bool(prep.row_tracks)

    if xrotation is not None:
        eff_xrot: float | None = float(xrotation)
    elif xticks_lbl and (
        len(xticks_lbl) > 8 or max((len(s) for s in xticks_lbl), default=0) > 4
    ):
        eff_xrot = 45.0
    else:
        eff_xrot = None

    hm_fmt: dict[str, Any] = {
        "xlim": (-0.5, float(ncols) - 0.5),
        "ylim": (-0.5, float(nrows) - 0.5),
        "invert_y": True,
        "xmargin": 0.0,
        "ymargin": 0.0,
        "xgrid": False,
        "ygrid": False,
        "xminor": False,
        "yminor": False,
        "xticks": xticks_pos,
        "xticklabels": xticks_lbl,
        "yticks": yticks_pos,
        "yticklabels": yticks_lbl,
        "ytickloc": "right" if has_left_panel else "left",
    }
    if eff_xlabel is not None:
        hm_fmt["xlabel"] = eff_xlabel
    if eff_ylabel is not None:
        if has_left_panel:
            leftmost = panels.ax_row_dendrogram or panels.ax_row_colors
            if leftmost is not None:
                leftmost.format(ylabel=eff_ylabel)
        else:
            hm_fmt["ylabel"] = eff_ylabel
    if eff_xrot is not None:
        hm_fmt["xrotation"] = eff_xrot
    if yrotation is not None:
        hm_fmt["yrotation"] = float(yrotation)
    ax_heatmap.format(**hm_fmt)

    eff_alpha = float(hm_kw.get("alpha", 1.0))
    if prep.annot_numeric:
        kw_copy = dict(annot_kws) if annot_kws is not None else {}
        eff_fmt = kw_copy.pop("fmt", fmt)
        ax_heatmap._annotate_2d_cells(
            data2d,
            np.arange(ncols, dtype=np.float64),
            np.arange(nrows, dtype=np.float64),
            mappable,
            alpha=eff_alpha,
            fmt=_make_annot_formatter(eff_fmt),
            default_fontsize=float(annot_fontsize),
            labels=True,
            labels_kw=kw_copy or None,
        )
    elif prep.custom_annot_arr is not None:
        _annotate_custom_2d(
            ax_heatmap,
            prep.custom_annot_arr[np.ix_(prep.row_order, prep.col_order)],
            data2d,
            mappable,
            alpha=eff_alpha,
            fontsize=float(annot_fontsize),
            annot_kws=annot_kws,
            mask_2d=prep.mask_arr[np.ix_(prep.row_order, prep.col_order)]
            if prep.mask_arr is not None
            else None,
        )

    row_palettes = (
        _render_color_tracks(
            panels.ax_row_colors,
            prep.row_tracks,
            prep.row_order,
            nrows,
            row_color_edgecolor,
            is_row=True,
        )
        if panels.ax_row_colors is not None and prep.row_tracks
        else {}
    )
    col_palettes = (
        _render_color_tracks(
            panels.ax_col_colors,
            prep.col_tracks,
            prep.col_order,
            ncols,
            col_color_edgecolor,
            is_row=False,
        )
        if panels.ax_col_colors is not None and prep.col_tracks
        else {}
    )

    if cbar:
        eff_cbar_label = cbar_label
        if eff_cbar_label is None:
            eff_cbar_label = (
                "Z-score ($z$)"
                if z_score is not None
                else ("Scaled value" if standard_scale is not None else None)
            )
        cb_options: dict[str, Any] = dict(cbar_kw) if cbar_kw is not None else {}
        eff_loc = str(cb_options.pop("loc", cbar_loc)).strip().lower()
        if eff_cbar_label is not None:
            cb_options.setdefault("label", eff_cbar_label)
        if not any(
            k in cb_options for k in ("row", "rows", "col", "cols", "span", "ax")
        ):
            if eff_loc in ("r", "right", "l", "left"):
                cb_options["row"] = panels.hm_row + 1
            elif eff_loc in ("t", "top", "b", "bottom"):
                cb_options["col"] = panels.hm_col + 1
        panels.fig.colorbar(mappable, loc=eff_loc, **cb_options)

    return mappable, row_palettes, col_palettes
