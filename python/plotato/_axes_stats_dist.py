"""Shared distribution plot implementation (`_dist_plot_impl`) for Plotato Axes."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast
from ._typing import ArrayLike, DataContainer, DataKeyOrArray
import numpy as np
from ._axes_helpers import (
    _ArtistHandle,
    _ArtistList,
    _normalize_hatch,
    _to_float_array,
)
from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_grouped_hue,
    extract_xy,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object


class _AxesStatsDistMixin(_MixinBase):
    """Shared distribution plot implementation (`_dist_plot_impl`) for Plotato Axes."""

    def _dist_plot_impl(
        self,
        kind: str,
        dataset: ArrayLike | DataContainer,
        positions: DataKeyOrArray,
        width: Any,
        horizontal: bool,
        data: ArrayLike | DataContainer,
        x: DataKeyOrArray,
        y: DataKeyOrArray,
        hue: DataKeyOrArray,
        by: DataKeyOrArray,
        color: str | None,
        edgecolor: str | None,
        alpha: float,
        label: str | None,
        labels: list[str] | None,
        zorder: int | None,
        extra_kwargs: dict[str, Any],
        call_colors: list[str] | None = None,
    ) -> Axes:
        add_fn = (
            self._handle.add_boxplot if kind == "box" else self._handle.add_violinplot
        )
        cycle_items = bool(extra_kwargs.get("_cycle_items", False))
        auto_width = bool(extra_kwargs.get("_auto_width", False))
        clean_extra = {k: v for k, v in extra_kwargs.items() if not k.startswith("_")}
        grouped_only_split = clean_extra.pop("split", False)
        has_hue = (hue is not None) or (by is not None)

        if data is not None or has_hue:
            val_col = y if y is not None else dataset
            cat_col = x
            if cat_col is not None and has_hue:
                groups = extract_grouped_hue(
                    data=data, x=cat_col, y=val_col, hue=hue, by=by
                )
                raw_x, _ = extract_xy(data=data, x=cat_col, y=val_col)
                if raw_x is None:
                    raise ValueError("x categories required when grouping with hue")
                _, ordered_cats = encode_categories_with_order(raw_x)
                base_positions = [float(i + 1) for i in range(len(ordered_cats))]

                native_grouped = getattr(
                    self._handle,
                    "add_grouped_boxplot" if kind == "box" else "add_grouped_violin",
                    None,
                )
                if native_grouped is not None:
                    hue_labels_list: list[str] = []
                    hue_matrix: list[list[np.ndarray]] = []
                    hue_colors: list[str] | None = None
                    if isinstance(color, (list, tuple)) and len(color) > 0:
                        hue_colors = [str(c) for c in color]
                    elif color is not None:
                        hue_colors = [str(color)]
                    elif call_colors:
                        hue_colors = [str(c) for c in call_colors]

                    for hue_label, grp in groups:
                        gx = grp["x"]
                        gy = grp["y"]
                        if gx is None or gy is None:
                            continue
                        gx_str = [str(v) for v in gx.tolist()]
                        row_cells: list[np.ndarray] = []
                        for cat_name in ordered_cats:
                            mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                            vals = gy[mask]
                            if vals.size > 0:
                                v_num, _, _ = to_numeric_or_categorical(vals)
                                row_cells.append(v_num)
                            else:
                                row_cells.append(np.empty(0, dtype=np.float64))
                        hue_labels_list.append(
                            str(hue_label)
                            if hue_label is not None
                            else (str(label) if label is not None else "")
                        )
                        hue_matrix.append(row_cells)

                    grouped_extra = dict(clean_extra)
                    if kind == "violin":
                        grouped_extra["split"] = bool(grouped_only_split)
                    if "hatch" in grouped_extra:
                        grouped_extra["hatch"] = _normalize_hatch(
                            grouped_extra["hatch"], strict=True
                        )
                    native_grouped(
                        self._id,
                        ordered_cats,
                        hue_labels_list,
                        hue_matrix,
                        group_width=float(width),
                        horizontal=horizontal,
                        alpha=float(alpha),
                        category_centers=base_positions,
                        colors=hue_colors,
                        edgecolor=edgecolor,
                        zorder=zorder,
                        **grouped_extra,
                    )
                    return cast("Axes", self)

                offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))

                for h_idx, (hue_label, grp) in enumerate(groups):
                    gx = grp["x"]
                    gy = grp["y"]
                    if gx is None or gy is None:
                        continue
                    gx_str = [str(v) for v in gx.tolist()]
                    sub_groups: list[np.ndarray] = []
                    sub_pos: list[float] = []
                    for c_idx, cat_name in enumerate(ordered_cats):
                        mask = np.array([v == cat_name for v in gx_str], dtype=bool)
                        vals = gy[mask]
                        if vals.size > 0:
                            v_num, _, _ = to_numeric_or_categorical(vals)
                            sub_groups.append(v_num)
                            sub_pos.append(base_positions[c_idx] + offsets[h_idx])
                    if sub_groups:
                        grp_col = (
                            color[h_idx % len(color)]
                            if isinstance(color, (list, tuple))
                            else (
                                color
                                if color is not None
                                else (
                                    call_colors[h_idx % len(call_colors)]
                                    if call_colors
                                    else None
                                )
                            )
                        )
                        add_fn(
                            self._id,
                            sub_groups,
                            positions=sub_pos,
                            width=dodged_w,
                            horizontal=horizontal,
                            color=grp_col,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=str(hue_label) if hue_label is not None else label,
                            zorder=zorder,
                            **clean_extra,
                        )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=base_positions, yticklabels=ordered_cats
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=base_positions, xticklabels=ordered_cats
                    )
                return cast("Axes", self)

            if has_hue:
                groups = extract_grouped_hue(data=data, x=val_col, hue=hue, by=by)
                grp_arrays = []
                grp_labels = []
                for hue_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(hue_label))
                pos = (
                    np.asarray(positions, dtype=np.float64).ravel().tolist()
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or len(grp_arrays) > 1) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return cast("Axes", self)

            if cat_col is not None and val_col is not None:
                groups = extract_grouped_hue(data=data, x=val_col, hue=cat_col)
                grp_arrays = []
                grp_labels = []
                for cat_label, grp in groups:
                    if grp["x"] is not None:
                        v_num, _, _ = to_numeric_or_categorical(grp["x"])
                        grp_arrays.append(v_num)
                        grp_labels.append(str(cat_label))
                pos = (
                    np.asarray(positions, dtype=np.float64).ravel().tolist()
                    if positions is not None
                    else [float(i) for i in range(len(grp_arrays))]
                )
                if (call_colors or (kind == "violin" or cycle_items)) and color is None:
                    for idx, (arr, p_i, glbl) in enumerate(
                        zip(grp_arrays, pos, grp_labels)
                    ):
                        add_fn(
                            self._id,
                            [arr],
                            positions=[p_i],
                            width=float(width),
                            horizontal=horizontal,
                            color=call_colors[idx % len(call_colors)]
                            if call_colors
                            else None,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=glbl,
                            zorder=zorder,
                            **clean_extra,
                        )
                else:
                    add_fn(
                        self._id,
                        grp_arrays,
                        positions=pos,
                        width=float(width),
                        horizontal=horizontal,
                        color=color if not isinstance(color, (list, tuple)) else None,
                        edgecolor=edgecolor,
                        alpha=float(alpha),
                        label=label,
                        labels=grp_labels,
                        zorder=zorder,
                        **clean_extra,
                    )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=pos, yticklabels=grp_labels
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=pos, xticklabels=grp_labels
                    )
                return cast("Axes", self)

        # Direct arrays / sequence of arrays
        if dataset is None:
            raise ValueError("dataset or data= must be provided")
        if hasattr(dataset, "columns") and hasattr(dataset, "to_numpy"):
            ds_any: Any = dataset
            if labels is None:
                labels = [str(c) for c in ds_any.columns]
            raw_groups = [
                _to_float_array(ds_any[c].to_numpy()).ravel() for c in ds_any.columns
            ]
        elif isinstance(dataset, np.ndarray) and dataset.ndim == 2:
            ds_f = _to_float_array(dataset)
            raw_groups = [ds_f[:, i].ravel() for i in range(ds_f.shape[1])]
        elif isinstance(dataset, np.ndarray) and dataset.dtype == object:
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        elif is_sequence_of_sequences(dataset):
            raw_groups = [_to_float_array(g).ravel() for g in dataset]
        else:
            raw_groups = [_to_float_array(dataset).ravel()]

        pos_list = (
            np.asarray(positions, dtype=np.float64).ravel().tolist()
            if positions is not None
            else [float(i) for i in range(len(raw_groups))]
        )
        vec_widths: list[float] | None = None
        if isinstance(width, (list, tuple, np.ndarray)):
            w_arr = np.asarray(width, dtype=np.float64).ravel()
            if w_arr.size == 0:
                eff_dist_w = 0.5
            elif w_arr.size == 1:
                eff_dist_w = float(w_arr[0])
            else:
                if w_arr.size != len(raw_groups):
                    raise ValueError(
                        f"widths length ({w_arr.size}) != number of groups ({len(raw_groups)})"
                    )
                if bool(np.allclose(w_arr, w_arr[0], rtol=0.0, atol=1e-12)):
                    eff_dist_w = float(w_arr[0])
                else:
                    eff_dist_w = float(np.nanmean(w_arr))
                    vec_widths = [float(v) for v in w_arr.tolist()]
        else:
            eff_dist_w = float(width)
        if len(pos_list) >= 2 and auto_width and vec_widths is None:
            pos_diffs = np.diff(np.sort(np.asarray(pos_list, dtype=np.float64)))
            pos_diffs = pos_diffs[pos_diffs > 1e-12]
            if pos_diffs.size > 0:
                eff_dist_w = min(eff_dist_w, 0.45 * float(np.min(pos_diffs)))
        per_item_colors: list[str] | None = None
        cycle_each_item = False
        if isinstance(color, (list, tuple)):
            per_item_colors = [str(c) for c in color]
        elif call_colors and color is None:
            per_item_colors = list(call_colors)
        elif (
            color is None and len(raw_groups) > 1 and (kind == "violin" or cycle_items)
        ):
            cycle_each_item = True

        vec_alphas = alpha if isinstance(alpha, (list, tuple, np.ndarray)) else None
        raw_hatch = clean_extra.get("hatch")
        vec_hatches = (
            raw_hatch if isinstance(raw_hatch, (list, tuple, np.ndarray)) else None
        )
        if vec_hatches is not None:
            clean_extra = {k: v for k, v in clean_extra.items() if k != "hatch"}
        dist_handles: list[_ArtistHandle] = []

        if (
            per_item_colors is not None
            or cycle_each_item
            or vec_alphas is not None
            or vec_hatches is not None
            or vec_widths is not None
        ):
            for idx, (arr, p_i) in enumerate(zip(raw_groups, pos_list)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                item_col = (
                    per_item_colors[idx % len(per_item_colors)]
                    if per_item_colors is not None
                    else (color if isinstance(color, str) else None)
                )
                item_alpha = (
                    float(vec_alphas[idx % len(vec_alphas)])
                    if vec_alphas is not None
                    else float(alpha)
                )
                item_w = vec_widths[idx] if vec_widths is not None else eff_dist_w
                item_extra = dict(clean_extra)
                if vec_hatches is not None and kind == "box":
                    item_extra["hatch"] = _normalize_hatch(
                        vec_hatches[idx % len(vec_hatches)]
                    )
                elif "hatch" in item_extra:
                    item_extra["hatch"] = _normalize_hatch(item_extra["hatch"])
                add_fn(
                    self._id,
                    [arr],
                    positions=[p_i],
                    width=item_w,
                    horizontal=horizontal,
                    color=item_col,
                    edgecolor=edgecolor,
                    alpha=item_alpha,
                    label=glbl,
                    zorder=zorder,
                    **item_extra,
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=item_col, alpha=item_alpha
                    )
                )
        else:
            add_fn(
                self._id,
                raw_groups,
                positions=pos_list,
                width=eff_dist_w,
                horizontal=horizontal,
                color=color,
                edgecolor=edgecolor,
                alpha=float(alpha),
                label=label,
                labels=labels,
                zorder=zorder,
                **clean_extra,
            )
            for idx in range(len(raw_groups)):
                glbl = (
                    labels[idx]
                    if (labels and idx < len(labels))
                    else (label if idx == 0 else None)
                )
                dist_handles.append(
                    _ArtistHandle(
                        self, kind="patch", label=glbl, color=color, alpha=float(alpha)
                    )
                )
        if labels:
            if horizontal:
                self._handle.format_axes(
                    self._id, yticks=pos_list, yticklabels=list(labels)
                )
            else:
                self._handle.format_axes(
                    self._id, xticks=pos_list, xticklabels=list(labels)
                )
        elif pos_list:
            if horizontal:
                self._handle.format_axes(self._id, yticks=pos_list)
            else:
                self._handle.format_axes(self._id, xticks=pos_list)
        return cast("Axes", _ArtistList(self, dist_handles))
