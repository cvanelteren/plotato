"""Axes and Mappable classes for MegaPlot."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .data import (
    compute_dodged_offsets,
    encode_categories_with_order,
    extract_1d_values,
    extract_grouped_hue,
    extract_xy,
    is_categorical_array,
    is_sequence_of_sequences,
    to_numeric_or_categorical,
)


class Mappable:
    """Color-mapped artist handle returned by `imshow`, `pcolormesh`, `contour`, `contourf`, `scatter`, and `plot_surface`."""

    def __init__(self, colormap: str, vmin: float, vmax: float, axes_id: int) -> None:
        self.colormap = str(colormap)
        self.vmin = float(vmin)
        self.vmax = float(vmax)
        self.axes_id = int(axes_id)

    def __repr__(self) -> str:
        return (
            f"Mappable(colormap={self.colormap!r}, vmin={self.vmin}, "
            f"vmax={self.vmax}, axes_id={self.axes_id})"
        )


def _finite_minmax(arr: Any) -> tuple[float, float]:
    np_arr = np.asarray(arr, dtype=np.float64)
    finite = np_arr[np.isfinite(np_arr)]
    if finite.size == 0:
        return 0.0, 1.0
    return float(np.min(finite)), float(np.max(finite))


def _parse_mpl_fmt(fmt: str) -> tuple[str | None, str | None, str | None]:
    """Parse a Matplotlib shorthand format string like `'ro--'` into `(color, marker, linestyle)`."""
    if not fmt:
        return None, None, None
    s = fmt.strip()
    linestyle = None
    for ls in ("-.", "--", ":", "-"):
        if ls in s:
            linestyle = ls
            s = s.replace(ls, "", 1)
            break
    color = None
    marker = None
    color_chars = set("rgbcmykw")
    marker_map = {
        "o": "o",
        ".": "o",
        "s": "s",
        "^": "^",
        "v": "v",
        "D": "D",
        "d": "d",
        "+": "+",
        "x": "x",
        "X": "X",
        "*": "*",
        "h": "h",
        "H": "H",
    }
    for ch in s:
        if color is None and ch in color_chars:
            color = ch
        elif marker is None and ch in marker_map:
            marker = marker_map[ch]
    return color, marker, linestyle


def _centers_to_edges(centers: np.ndarray) -> np.ndarray:
    """Convert 1D cell center coordinates of length N to edge coordinates of length N + 1."""
    c = np.asarray(centers, dtype=np.float64)
    n = c.size
    if n == 0:
        return np.array([0.0, 1.0], dtype=np.float64)
    if n == 1:
        return np.array([c[0] - 0.5, c[0] + 0.5], dtype=np.float64)
    mids = 0.5 * (c[:-1] + c[1:])
    first = c[0] - 0.5 * (c[1] - c[0])
    last = c[-1] + 0.5 * (c[-1] - c[-2])
    return np.concatenate(([first], mids, [last]))


class Axes:
    """Single 2D or 3D subplot axes wrapping a `FigureHandle` axes slot."""

    def __init__(
        self,
        figure: Any,
        handle: Any,
        axes_id: int,
        is_3d: bool = False,
    ) -> None:
        self._figure = figure
        self._handle = handle
        self._id = int(axes_id)
        self._is_3d = bool(is_3d)
        self._last_mappable: Mappable | None = None
        self._invert_x = False
        self._invert_y = False

    def __repr__(self) -> str:
        kind = "3D" if self._is_3d else "2D"
        return f"Axes(id={self._id}, projection={kind!r})"

    def _default_cmap(self) -> str:
        return "Fire"

    def _record_mappable(
        self,
        values: Any,
        cmap: str | None,
        vmin: float | None,
        vmax: float | None,
    ) -> Mappable:
        resolved_cmap = cmap if cmap is not None else self._default_cmap()
        dmin, dmax = _finite_minmax(values)
        rmin = float(vmin) if vmin is not None else dmin
        rmax = float(vmax) if vmax is not None else dmax
        mappable = Mappable(resolved_cmap, rmin, rmax, self._id)
        self._last_mappable = mappable
        return mappable

    def _apply_norm_and_bounds(
        self,
        norm: Any,
        vmin: float | None,
        vmax: float | None,
    ) -> tuple[float | None, float | None]:
        if norm is not None:
            self._handle.format_axes(self._id, color_norm=norm)
            if vmin is None:
                norm_vmin = getattr(norm, "vmin", None)
                if norm_vmin is not None:
                    vmin = float(norm_vmin)
            if vmax is None:
                norm_vmax = getattr(norm, "vmax", None)
                if norm_vmax is not None:
                    vmax = float(norm_vmax)
        return vmin, vmax

    def _apply_auto_axis_types(
        self,
        x_labels: list[str] | None,
        y_labels: list[str] | None,
        x_dt: bool,
        y_dt: bool,
    ) -> None:
        kwargs: dict[str, Any] = {}
        if x_labels:
            kwargs["xticks"] = list(range(len(x_labels)))
            kwargs["xticklabels"] = x_labels
        if y_labels:
            kwargs["yticks"] = list(range(len(y_labels)))
            kwargs["yticklabels"] = y_labels
        if x_dt:
            kwargs["xscale"] = "datetime"
        if y_dt:
            kwargs["yscale"] = "datetime"
        if kwargs:
            self._handle.format_axes(self._id, **kwargs)

    # ------------------------------------------------------------------
    # 2D Plotting Methods
    # ------------------------------------------------------------------

    def plot(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        label: str | None = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        marker: str | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        step: str | None = None,
        drawstyle: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot lines and/or markers (`plot(y)`, `plot(x, y)`, `plot(x, y, fmt)`, or `data=df, x=..., y=..., hue=...`)."""
        fmt = None
        if len(args) == 1:
            y = args[0]
        elif len(args) == 2:
            if isinstance(args[1], str) and data is None and x is None and y is None:
                y, fmt = args[0], args[1]
            else:
                x, y = args[0], args[1]
        elif len(args) == 3:
            x, y, fmt = args[0], args[1], args[2]
        elif len(args) > 3:
            raise TypeError(f"plot() expected at most 3 positional arguments, got {len(args)}")

        fmt_col, fmt_mk, fmt_ls = _parse_mpl_fmt(fmt) if fmt else (None, None, None)
        resolved_color = color if color is not None else (c if c is not None else fmt_col)
        resolved_lw = linewidth if linewidth is not None else lw
        resolved_ls = linestyle if linestyle is not None else (ls if ls is not None else fmt_ls)
        resolved_mk = marker if marker is not None else fmt_mk
        resolved_ms = markersize if markersize is not None else ms
        resolved_step = step if step is not None else drawstyle

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        for hue_label, grp in groups:
            gx = grp["x"]
            gy = grp["y"]
            if gy is None:
                raise ValueError("plot() requires y data")
            if gx is None:
                gx = np.arange(len(gy), dtype=np.float64)
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

            grp_label = str(hue_label) if hue_label is not None else label
            self._handle.add_line(
                self._id,
                x_num,
                y_num,
                label=grp_label,
                color=resolved_color,
                linewidth=resolved_lw,
                linestyle=resolved_ls,
                marker=resolved_mk,
                markersize=resolved_ms,
                alpha=float(alpha),
                step=resolved_step,
                zorder=zorder,
            )
        return self

    def scatter(
        self,
        x: Any = None,
        y: Any = None,
        s: Any = None,
        c: Any = None,
        *,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        marker: str | None = None,
        edgecolor: str | None = None,
        edgecolors: str | None = None,
        edgewidth: float | None = None,
        linewidths: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable | Axes:
        """Plot a 2D scatter plot, returning a `Mappable` if `c` maps numeric values to a colormap."""
        resolved_cmap = cmap if cmap is not None else colormap
        resolved_ec = edgecolor if edgecolor is not None else edgecolors
        resolved_ew = edgewidth if edgewidth is not None else linewidths
        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)

        c_values = None
        resolved_color = color
        if c is not None:
            if data is not None and isinstance(c, str):
                c_values = extract_1d_values(data=data, key_or_values=c)
            elif isinstance(c, str):
                resolved_color = c
            else:
                c_values = np.asarray(c, dtype=np.float64)

        groups = extract_grouped_hue(data=data, x=x, y=y, hue=hue, by=by)
        mappable: Mappable | None = None

        if c_values is not None and (hue is not None or by is not None):
            # Split c_values consistently if hue grouping is active
            hue_key = hue if hue is not None else by
            hue_arr = extract_1d_values(data=data, key_or_values=hue_key)
            hue_list = hue_arr.tolist()
            levels = list(dict.fromkeys(hue_list))
            c_slices = [
                c_values[np.array([v == lvl for v in hue_list], dtype=bool)]
                for lvl in levels
            ]
        else:
            c_slices = [c_values] * len(groups)

        for (hue_label, grp), grp_c in zip(groups, c_slices):
            gx = grp["x"]
            gy = grp["y"]
            if gx is None or gy is None:
                raise ValueError("scatter() requires both x and y data")
            x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
            y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
            self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

            grp_label = str(hue_label) if hue_label is not None else label
            if grp_c is not None:
                mappable = self._record_mappable(grp_c, resolved_cmap, vmin, vmax)
                use_cmap = mappable.colormap
                use_vmin = mappable.vmin
                use_vmax = mappable.vmax
            else:
                use_cmap = resolved_cmap
                use_vmin = vmin
                use_vmax = vmax

            self._handle.add_scatter(
                self._id,
                x_num,
                y_num,
                sizes=s,
                color=resolved_color,
                c_values=grp_c,
                colormap=use_cmap,
                vmin=use_vmin,
                vmax=use_vmax,
                marker=marker,
                edgecolor=resolved_ec,
                edgewidth=resolved_ew,
                alpha=float(alpha),
                label=grp_label,
                zorder=zorder,
            )

        return mappable if mappable is not None else self

    def _bar_impl(
        self,
        pos_arg: Any,
        val_arg: Any,
        width: float,
        bottom: Any,
        horizontal: bool,
        data: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        edgewidth: float | None,
        alpha: float,
        label: str | None,
        tick_label: list[str] | None,
        zorder: int | None,
    ) -> Axes:
        groups = extract_grouped_hue(data=data, x=pos_arg, y=val_arg, hue=hue, by=by)
        has_hue = (hue is not None) or (by is not None)

        if has_hue and len(groups) > 0:
            raw_pos, _ = extract_xy(data=data, x=pos_arg, y=val_arg)
            if raw_pos is None:
                raise ValueError("bar() requires position coordinates when using hue/by")
            is_cat = is_categorical_array(raw_pos)
            ordered_cats: list[str] | None = None
            if is_cat:
                _, ordered_cats = encode_categories_with_order(raw_pos)
                base_positions = list(range(len(ordered_cats)))
                if horizontal:
                    self._handle.format_axes(
                        self._id,
                        yticks=base_positions,
                        yticklabels=ordered_cats,
                    )
                else:
                    self._handle.format_axes(
                        self._id,
                        xticks=base_positions,
                        xticklabels=ordered_cats,
                    )

            offsets, dodged_w = compute_dodged_offsets(len(groups), float(width))
            for idx, (hue_label, grp) in enumerate(groups):
                gx = grp["x"]
                gy = grp["y"]
                if gx is None or gy is None:
                    raise ValueError("bar() requires both category/position and height/width data")
                if is_cat:
                    pos_num, _ = encode_categories_with_order(gx, ordered_cats)
                else:
                    pos_num, _, _ = to_numeric_or_categorical(gx)
                pos_dodged = np.asarray(pos_num, dtype=np.float64) + offsets[idx]
                val_num, _, _ = to_numeric_or_categorical(gy)
                self._handle.add_bar(
                    self._id,
                    pos_dodged,
                    val_num,
                    width=dodged_w,
                    bottoms=bottom,
                    horizontal=horizontal,
                    color=color,
                    edgecolor=edgecolor,
                    edgewidth=edgewidth,
                    alpha=float(alpha),
                    label=str(hue_label) if hue_label is not None else label,
                    category_labels=None,
                    zorder=zorder,
                )
            return self

        gx, gy = extract_xy(data=data, x=pos_arg, y=val_arg)
        if gy is None:
            raise ValueError("bar() requires bar values")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        pos_num, cats, pos_dt = to_numeric_or_categorical(gx)
        val_num, _, val_dt = to_numeric_or_categorical(gy)
        final_cats = tick_label if tick_label is not None else cats
        if horizontal:
            self._apply_auto_axis_types(None, final_cats, val_dt, pos_dt)
        else:
            self._apply_auto_axis_types(final_cats, None, pos_dt, val_dt)

        self._handle.add_bar(
            self._id,
            pos_num,
            val_num,
            width=float(width),
            bottoms=bottom,
            horizontal=horizontal,
            color=color,
            edgecolor=edgecolor,
            edgewidth=edgewidth,
            alpha=float(alpha),
            label=label,
            category_labels=final_cats,
            zorder=zorder,
        )
        return self

    def bar(
        self,
        x: Any = None,
        height: Any = None,
        width: float = 0.8,
        bottom: Any = None,
        *,
        y: Any = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw vertical bars, optionally dodged by `hue` or `by`."""
        val_arg = height if height is not None else y
        ew = edgewidth if edgewidth is not None else linewidth
        return self._bar_impl(
            pos_arg=x,
            val_arg=val_arg,
            width=width,
            bottom=bottom,
            horizontal=False,
            data=data,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            edgewidth=ew,
            alpha=alpha,
            label=label,
            tick_label=tick_label,
            zorder=zorder,
        )

    def barh(
        self,
        y: Any = None,
        width: Any = None,
        height: float = 0.8,
        left: Any = None,
        *,
        x: Any = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        tick_label: list[str] | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw horizontal bars, optionally dodged by `hue` or `by`."""
        val_arg = width if width is not None else x
        ew = edgewidth if edgewidth is not None else linewidth
        return self._bar_impl(
            pos_arg=y,
            val_arg=val_arg,
            width=height,
            bottom=left,
            horizontal=True,
            data=data,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            edgewidth=ew,
            alpha=alpha,
            label=label,
            tick_label=tick_label,
            zorder=zorder,
        )

    def hist(
        self,
        x: Any = None,
        bins: int | None = None,
        range: tuple[float, float] | None = None,
        density: bool = False,
        cumulative: bool = False,
        orientation: str = "vertical",
        *,
        horizontal: bool | None = None,
        data: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        alpha: float = 0.85,
        label: Any = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a histogram, supporting `data=` + `hue=`/`by=` or multiple sequences."""
        is_horiz = (
            bool(horizontal)
            if horizontal is not None
            else str(orientation).strip().lower().startswith("h")
        )
        if hue is not None or by is not None:
            groups = extract_grouped_hue(data=data, x=x, hue=hue, by=by)
            for hue_label, grp in groups:
                vals = grp["x"]
                if vals is None:
                    raise ValueError("hist() requires values")
                v_num, _, _ = to_numeric_or_categorical(vals)
                self._handle.add_histogram(
                    self._id,
                    v_num,
                    bins=bins,
                    range=range,
                    density=bool(density),
                    cumulative=bool(cumulative),
                    horizontal=is_horiz,
                    color=color,
                    edgecolor=edgecolor,
                    alpha=float(alpha),
                    label=str(hue_label) if hue_label is not None else label,
                    zorder=zorder,
                )
            return self

        if data is None and is_sequence_of_sequences(x):
            seq = list(x) if not isinstance(x, np.ndarray) else [x[:, i] for i in range(x.shape[1])]
            labels = label if isinstance(label, (list, tuple)) else [label] * len(seq)
            for arr, lbl in zip(seq, labels):
                v_num, _, _ = to_numeric_or_categorical(arr)
                self._handle.add_histogram(
                    self._id,
                    v_num,
                    bins=bins,
                    range=range,
                    density=bool(density),
                    cumulative=bool(cumulative),
                    horizontal=is_horiz,
                    color=color,
                    edgecolor=edgecolor,
                    alpha=float(alpha),
                    label=lbl,
                    zorder=zorder,
                )
            return self

        vals = extract_1d_values(data=data, key_or_values=x)
        v_num, _, _ = to_numeric_or_categorical(vals)
        self._handle.add_histogram(
            self._id,
            v_num,
            bins=bins,
            range=range,
            density=bool(density),
            cumulative=bool(cumulative),
            horizontal=is_horiz,
            color=color,
            edgecolor=edgecolor,
            alpha=float(alpha),
            label=label if isinstance(label, str) or label is None else str(label),
            zorder=zorder,
        )
        return self

    def _dist_plot_impl(
        self,
        kind: str,
        dataset: Any,
        positions: Any,
        width: float,
        horizontal: bool,
        data: Any,
        x: Any,
        y: Any,
        hue: Any,
        by: Any,
        color: str | None,
        edgecolor: str | None,
        alpha: float,
        label: str | None,
        labels: list[str] | None,
        zorder: int | None,
        extra_kwargs: dict[str, Any],
    ) -> Axes:
        add_fn = (
            self._handle.add_boxplot
            if kind == "box"
            else self._handle.add_violinplot
        )
        has_hue = (hue is not None) or (by is not None)

        if data is not None or has_hue:
            val_col = y if y is not None else dataset
            cat_col = x
            if cat_col is not None and has_hue:
                groups = extract_grouped_hue(data=data, x=cat_col, y=val_col, hue=hue, by=by)
                raw_x, _ = extract_xy(data=data, x=cat_col, y=val_col)
                if raw_x is None:
                    raise ValueError("x categories required when grouping with hue")
                _, ordered_cats = encode_categories_with_order(raw_x)
                base_positions = [float(i + 1) for i in range(len(ordered_cats))]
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
                        add_fn(
                            self._id,
                            sub_groups,
                            positions=sub_pos,
                            width=dodged_w,
                            horizontal=horizontal,
                            color=color,
                            edgecolor=edgecolor,
                            alpha=float(alpha),
                            label=str(hue_label) if hue_label is not None else label,
                            zorder=zorder,
                            **extra_kwargs,
                        )
                if horizontal:
                    self._handle.format_axes(
                        self._id, yticks=base_positions, yticklabels=ordered_cats
                    )
                else:
                    self._handle.format_axes(
                        self._id, xticks=base_positions, xticklabels=ordered_cats
                    )
                return self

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
                    positions
                    if positions is not None
                    else [float(i + 1) for i in range(len(grp_arrays))]
                )
                add_fn(
                    self._id,
                    grp_arrays,
                    positions=pos,
                    width=float(width),
                    horizontal=horizontal,
                    color=color,
                    edgecolor=edgecolor,
                    alpha=float(alpha),
                    label=label,
                    labels=grp_labels,
                    zorder=zorder,
                    **extra_kwargs,
                )
                if horizontal:
                    self._handle.format_axes(self._id, yticks=pos, yticklabels=grp_labels)
                else:
                    self._handle.format_axes(self._id, xticks=pos, xticklabels=grp_labels)
                return self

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
                    positions
                    if positions is not None
                    else [float(i + 1) for i in range(len(grp_arrays))]
                )
                add_fn(
                    self._id,
                    grp_arrays,
                    positions=pos,
                    width=float(width),
                    horizontal=horizontal,
                    color=color,
                    edgecolor=edgecolor,
                    alpha=float(alpha),
                    label=label,
                    labels=grp_labels,
                    zorder=zorder,
                    **extra_kwargs,
                )
                if horizontal:
                    self._handle.format_axes(self._id, yticks=pos, yticklabels=grp_labels)
                else:
                    self._handle.format_axes(self._id, xticks=pos, xticklabels=grp_labels)
                return self

        # Direct arrays / sequence of arrays
        if dataset is None:
            raise ValueError("dataset or data= must be provided")
        if isinstance(dataset, np.ndarray) and dataset.ndim == 2:
            raw_groups = [dataset[:, i] for i in range(dataset.shape[1])]
        elif is_sequence_of_sequences(dataset):
            raw_groups = [np.asarray(g, dtype=np.float64) for g in dataset]
        else:
            raw_groups = [np.asarray(dataset, dtype=np.float64)]

        pos_list = (
            list(positions)
            if positions is not None
            else [float(i + 1) for i in range(len(raw_groups))]
        )
        add_fn(
            self._id,
            raw_groups,
            positions=pos_list,
            width=float(width),
            horizontal=horizontal,
            color=color,
            edgecolor=edgecolor,
            alpha=float(alpha),
            label=label,
            labels=labels,
            zorder=zorder,
            **extra_kwargs,
        )
        if labels:
            if horizontal:
                self._handle.format_axes(self._id, yticks=pos_list, yticklabels=list(labels))
            else:
                self._handle.format_axes(self._id, xticks=pos_list, xticklabels=list(labels))
        return self

    def boxplot(
        self,
        x: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showfliers: bool = True,
        show_fliers: bool | None = None,
        showmeans: bool = False,
        show_means: bool | None = None,
        data: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        alpha: float = 0.8,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a box-and-whisker plot, supporting `data=` + `hue=`/`by=` dodged grouping."""
        w = width if width is not None else (widths if widths is not None else 0.5)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        sf = show_fliers if show_fliers is not None else showfliers
        sm = show_means if show_means is not None else showmeans
        if y is not None:
            dataset = None
            x_col = x
            y_col = y
        elif data is not None and isinstance(x, str):
            dataset = None
            x_col = None
            y_col = x
        else:
            dataset = x if data is None else None
            x_col = None
            y_col = None

        return self._dist_plot_impl(
            kind="box",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x_col,
            y=y_col,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            alpha=alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={"show_fliers": bool(sf), "show_means": bool(sm)},
        )

    def violinplot(
        self,
        dataset: Any = None,
        positions: Any = None,
        widths: float | None = None,
        vert: bool = True,
        *,
        width: float | None = None,
        horizontal: bool | None = None,
        showmedians: bool = True,
        show_median: bool | None = None,
        show_box: bool = True,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        hue: Any = None,
        by: Any = None,
        color: str | None = None,
        edgecolor: str | None = None,
        alpha: float = 0.75,
        label: str | None = None,
        labels: list[str] | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a KDE violin plot, supporting `data=` + `hue=`/`by=` dodged grouping."""
        w = width if width is not None else (widths if widths is not None else 0.7)
        horiz = bool(horizontal) if horizontal is not None else (not bool(vert))
        smed = show_median if show_median is not None else showmedians

        return self._dist_plot_impl(
            kind="violin",
            dataset=dataset,
            positions=positions,
            width=w,
            horizontal=horiz,
            data=data,
            x=x,
            y=y,
            hue=hue,
            by=by,
            color=color,
            edgecolor=edgecolor,
            alpha=alpha,
            label=label,
            labels=labels,
            zorder=zorder,
            extra_kwargs={"show_box": bool(show_box), "show_median": bool(smed)},
        )

    def fill_between(
        self,
        x: Any,
        y1: Any,
        y2: Any = 0.0,
        *,
        data: Any = None,
        color: str | None = None,
        alpha: float = 0.35,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Fill the area between two curves `(x, y1)` and `(x, y2)`."""
        gx, gy1 = extract_xy(data=data, x=x, y=y1)
        if gx is None or gy1 is None:
            raise ValueError("fill_between() requires x and y1")
        if data is not None and isinstance(y2, str):
            gy2 = extract_1d_values(data=data, key_or_values=y2)
        else:
            gy2 = y2

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y1_num, _, y_dt = to_numeric_or_categorical(gy1)
        self._apply_auto_axis_types(x_cats, None, x_dt, y_dt)

        ew = edgewidth if edgewidth is not None else linewidth
        self._handle.add_fill_between(
            self._id,
            x_num,
            y1_num,
            y2=gy2,
            color=color,
            alpha=float(alpha),
            edgecolor=edgecolor,
            edgewidth=ew,
            label=label,
            zorder=zorder,
        )
        return self

    def errorbar(
        self,
        x: Any,
        y: Any,
        yerr: Any = None,
        xerr: Any = None,
        *,
        data: Any = None,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        capsize: float = 3.0,
        marker: str | None = "o",
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot data points with x and/or y error bars."""
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("errorbar() requires x and y")
        if data is not None and isinstance(xerr, str):
            xerr = extract_1d_values(data=data, key_or_values=xerr)
        if data is not None and isinstance(yerr, str):
            yerr = extract_1d_values(data=data, key_or_values=yerr)

        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        self._handle.add_errorbar(
            self._id,
            x_num,
            y_num,
            xerr=xerr,
            yerr=yerr,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            capsize=float(capsize),
            marker=marker,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def imshow(
        self,
        X: Any,
        *,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        extent: Sequence[float] | None = None,
        origin: str = "upper",
        origin_lower: bool | None = None,
        interpolation: str = "nearest",
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Display a 2D raster image and return a `Mappable`."""
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"imshow() expects a 2D array, got {arr.ndim}D")
        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
        mappable = self._record_mappable(arr, cmap or colormap, vmin, vmax)
        orig_low = (
            bool(origin_lower)
            if origin_lower is not None
            else str(origin).strip().lower() == "lower"
        )
        ext = [float(v) for v in extent] if extent is not None else None
        self._handle.add_image(
            self._id,
            arr,
            extent=ext,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            origin_lower=orig_low,
            interpolation=interpolation,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return mappable

    def pcolormesh(
        self,
        *args: Any,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Plot a 2D pseudocolor grid (`pcolormesh(Z)` or `pcolormesh(X, Y, Z)`) and return a `Mappable`."""
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            nrows, ncols = z.shape
            x_edges = np.arange(ncols + 1, dtype=np.float64)
            y_edges = np.arange(nrows + 1, dtype=np.float64)
        elif len(args) == 3:
            x_raw = np.asarray(args[0], dtype=np.float64)
            y_raw = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            nrows, ncols = z.shape
            x_1d = x_raw[0, :] if x_raw.ndim == 2 else x_raw
            y_1d = y_raw[:, 0] if y_raw.ndim == 2 else y_raw
            x_edges = _centers_to_edges(x_1d) if x_1d.size == ncols else x_1d
            y_edges = _centers_to_edges(y_1d) if y_1d.size == nrows else y_1d
        else:
            raise TypeError("pcolormesh() expects (Z,) or (X, Y, Z)")

        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
        mappable = self._record_mappable(z, cmap or colormap, vmin, vmax)
        self._handle.add_quadmesh(
            self._id,
            x_edges,
            y_edges,
            z,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return mappable

    def _contour_impl(
        self,
        args: tuple[Any, ...],
        filled: bool,
        levels: Any,
        cmap: str | None,
        colormap: str | None,
        vmin: float | None,
        vmax: float | None,
        linewidth: float,
        alpha: float,
        label: str | None,
        zorder: int | None,
    ) -> Mappable:
        if len(args) == 1:
            z = np.asarray(args[0], dtype=np.float64)
            nrows, ncols = z.shape
            x = np.arange(ncols, dtype=np.float64)
            y = np.arange(nrows, dtype=np.float64)
        elif len(args) == 2:
            z = np.asarray(args[0], dtype=np.float64)
            nrows, ncols = z.shape
            x = np.arange(ncols, dtype=np.float64)
            y = np.arange(nrows, dtype=np.float64)
            if levels is None:
                levels = args[1]
        elif len(args) == 3:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
        elif len(args) == 4:
            x = np.asarray(args[0], dtype=np.float64)
            y = np.asarray(args[1], dtype=np.float64)
            z = np.asarray(args[2], dtype=np.float64)
            if levels is None:
                levels = args[3]
        else:
            raise TypeError("contour/contourf() expects (Z,), (X, Y, Z), or (X, Y, Z, levels)")

        mappable = self._record_mappable(z, cmap or colormap, vmin, vmax)
        self._handle.add_contour(
            self._id,
            x,
            y,
            z,
            levels=levels,
            filled=filled,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            linewidth=float(linewidth),
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return mappable

    def contour(
        self,
        *args: Any,
        levels: Any = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        linewidths: float = 1.0,
        linewidth: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Draw contour lines (`contour(Z)` or `contour(X, Y, Z)`), returning a `Mappable`."""
        lw = linewidth if linewidth is not None else linewidths
        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
        return self._contour_impl(
            args=args,
            filled=False,
            levels=levels,
            cmap=cmap,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            linewidth=lw,
            alpha=alpha,
            label=label,
            zorder=zorder,
        )

    def contourf(
        self,
        *args: Any,
        levels: Any = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Draw filled contours (`contourf(Z)` or `contourf(X, Y, Z)`), returning a `Mappable`."""
        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
        return self._contour_impl(
            args=args,
            filled=True,
            levels=levels,
            cmap=cmap,
            colormap=colormap,
            vmin=vmin,
            vmax=vmax,
            linewidth=1.0,
            alpha=alpha,
            label=label,
            zorder=zorder,
        )

    def quiver(
        self,
        *args: Any,
        color: str | None = None,
        c: str | None = None,
        scale: float | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 4.0,
        head_width: float = 3.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Plot a 2D field of arrows (`quiver(U, V)` or `quiver(X, Y, U, V)`)."""
        if len(args) == 2:
            u = np.asarray(args[0], dtype=np.float64)
            v = np.asarray(args[1], dtype=np.float64)
            if u.ndim == 2:
                nrows, ncols = u.shape
                x, y = np.meshgrid(
                    np.arange(ncols, dtype=np.float64),
                    np.arange(nrows, dtype=np.float64),
                )
            else:
                x = np.arange(u.size, dtype=np.float64)
                y = np.zeros_like(x)
        elif len(args) == 4:
            x, y, u, v = args
        else:
            raise TypeError("quiver() expects (U, V) or (X, Y, U, V)")

        self._handle.add_quiver(
            self._id,
            x,
            y,
            u,
            v,
            color=color if color is not None else c,
            scale=scale,
            linewidth=linewidth if linewidth is not None else lw,
            head_length=float(head_length),
            head_width=float(head_width),
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def hexbin(
        self,
        x: Any = None,
        y: Any = None,
        *,
        data: Any = None,
        gridsize: int = 20,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        norm: Any = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable:
        """Draw a 2D hexagonal binning density plot and return a `Mappable`."""
        gx, gy = extract_xy(data=data, x=x, y=y)
        if gx is None or gy is None:
            raise ValueError("hexbin() requires x and y data")
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        vmin, vmax = self._apply_norm_and_bounds(norm, vmin, vmax)
        resolved_cmap = (
            cmap if cmap is not None else (colormap if colormap is not None else self._default_cmap())
        )
        eff_vmin, eff_vmax = self._handle.add_hexbin(
            self._id,
            x_num,
            y_num,
            gridsize=int(gridsize),
            colormap=resolved_cmap,
            vmin=vmin,
            vmax=vmax,
            norm=norm,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        mappable = Mappable(resolved_cmap, eff_vmin, eff_vmax, self._id)
        self._last_mappable = mappable
        return mappable

    def stem(
        self,
        *args: Any,
        data: Any = None,
        x: Any = None,
        y: Any = None,
        bottom: float = 0.0,
        baseline: float | None = None,
        linefmt: str | None = None,
        markerfmt: str | None = None,
        line_color: str | None = None,
        marker_color: str | None = None,
        color: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        markersize: float | None = None,
        ms: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a discrete stem plot (`stem(y)`, `stem(x, y)`, or `data=df, x=..., y=...`)."""
        if len(args) == 1:
            y = args[0]
        elif len(args) == 2:
            x, y = args[0], args[1]
        elif len(args) > 2:
            raise TypeError(f"stem() expected at most 2 positional arguments, got {len(args)}")

        gx, gy = extract_xy(data=data, x=x, y=y)
        if gy is None:
            raise ValueError("stem() requires y data")
        if gx is None:
            gx = np.arange(len(gy), dtype=np.float64)
        x_num, x_cats, x_dt = to_numeric_or_categorical(gx)
        y_num, y_cats, y_dt = to_numeric_or_categorical(gy)
        self._apply_auto_axis_types(x_cats, y_cats, x_dt, y_dt)

        lfmt_col = _parse_mpl_fmt(linefmt)[0] if linefmt else None
        mfmt_col = _parse_mpl_fmt(markerfmt)[0] if markerfmt else None
        lc = line_color if line_color is not None else (color if color is not None else lfmt_col)
        mc = marker_color if marker_color is not None else mfmt_col
        base_val = float(baseline) if baseline is not None else float(bottom)

        self._handle.add_stem(
            self._id,
            x_num,
            y_num,
            baseline=base_val,
            line_color=lc,
            marker_color=mc,
            linewidth=linewidth if linewidth is not None else lw,
            markersize=markersize if markersize is not None else ms,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        return self

    def pie(
        self,
        x: Any,
        *,
        explode: Any = None,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        autopct: str | bool | None = None,
        startangle: float = 90.0,
        start_angle_deg: float | None = None,
        show_pct: bool | None = None,
        alpha: float = 1.0,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a pie chart from wedge `values`."""
        vals = np.asarray(x, dtype=np.float64)
        ang = float(start_angle_deg) if start_angle_deg is not None else float(startangle)
        pct = bool(show_pct) if show_pct is not None else bool(autopct)
        self._handle.add_pie(
            self._id,
            vals,
            labels=list(labels) if labels is not None else None,
            colors=list(colors) if colors is not None else None,
            explode=np.asarray(explode, dtype=np.float64) if explode is not None else None,
            start_angle_deg=ang,
            show_pct=pct,
            alpha=float(alpha),
            zorder=zorder,
        )
        return self

    def streamplot(
        self,
        x: Any,
        y: Any,
        u: Any,
        v: Any,
        *,
        density: float = 1.0,
        linewidth: float | None = None,
        lw: float | None = None,
        color: str | None = None,
        c: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        arrowsize: float | None = None,
        arrow_size: float = 4.0,
        alpha: float = 1.0,
        label: str | None = None,
        zorder: int | None = None,
    ) -> Mappable | Axes:
        """Draw streamlines of a 2D vector field `(u, v)` on grid `(x, y)`."""
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        u_arr = np.asarray(u, dtype=np.float64)
        v_arr = np.asarray(v, dtype=np.float64)
        resolved_cmap = cmap if cmap is not None else colormap
        resolved_color = color if color is not None else c
        resolved_lw = linewidth if linewidth is not None else lw
        resolved_arrow = float(arrowsize) if arrowsize is not None else float(arrow_size)

        self._handle.add_streamplot(
            self._id,
            x_arr,
            y_arr,
            u_arr,
            v_arr,
            density=float(density),
            color=resolved_color,
            colormap=resolved_cmap,
            linewidth=resolved_lw,
            arrow_size=resolved_arrow,
            alpha=float(alpha),
            label=label,
            zorder=zorder,
        )
        if resolved_cmap is not None:
            speed = np.hypot(u_arr, v_arr)
            return self._record_mappable(speed, resolved_cmap, None, None)
        return self

    def stackplot(
        self,
        x: Any,
        *args: Any,
        labels: Sequence[str] | None = None,
        colors: Sequence[str] | None = None,
        baseline: str = "zero",
        alpha: float = 0.85,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        zorder: int | None = None,
    ) -> Axes:
        """Draw a stacked area plot via cumulative `fill_between` layers."""
        if len(args) == 0:
            raise ValueError("stackplot() requires at least one y array")
        if len(args) == 1:
            arr = np.asarray(args[0], dtype=np.float64)
            if arr.ndim == 2:
                ys = [arr[i] for i in range(arr.shape[0])]
            else:
                ys = [np.ravel(arr)]
        else:
            ys = [np.asarray(a, dtype=np.float64).ravel() for a in args]

        x_num, x_cats, x_dt = to_numeric_or_categorical(x)
        self._apply_auto_axis_types(x_cats, None, x_dt, False)

        y_stack = np.vstack(ys)
        n_layers, n_pts = y_stack.shape
        if x_num.size != n_pts:
            raise ValueError(
                f"stackplot() x length ({x_num.size}) != y length ({n_pts})"
            )

        base_mode = baseline.strip().lower()
        if base_mode == "zero":
            first_line = np.zeros(n_pts, dtype=np.float64)
        elif base_mode == "sym":
            first_line = -0.5 * np.sum(y_stack, axis=0)
        elif base_mode == "wiggle":
            total = np.sum(y_stack, axis=0)
            m = n_layers
            weighted = np.zeros(n_pts, dtype=np.float64)
            for i in range(m):
                weighted += (m - i) * y_stack[i]
            first_line = -weighted / (m + 1.0)
        else:
            raise ValueError(f"Unknown stackplot baseline: {baseline!r}")

        cum = first_line.copy()
        lbl_list = list(labels) if labels is not None else [None] * n_layers
        col_list = list(colors) if colors is not None else [None] * n_layers

        for i in range(n_layers):
            next_cum = cum + y_stack[i]
            self._handle.add_fill_between(
                self._id,
                x_num,
                cum,
                y2=next_cum,
                color=col_list[i] if i < len(col_list) else None,
                alpha=float(alpha),
                edgecolor=edgecolor,
                edgewidth=edgewidth,
                label=lbl_list[i] if i < len(lbl_list) else None,
                zorder=zorder,
            )
            cum = next_cum
        return self

    def axhline(
        self,
        y: float = 0.0,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Add a horizontal reference line across the axes."""
        self._handle.add_hline(
            self._id,
            float(y),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            linestyle=linestyle if linestyle is not None else ls,
            alpha=float(alpha),
            label=label,
        )
        return self

    def axvline(
        self,
        x: float = 0.0,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        linestyle: str | None = None,
        ls: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Add a vertical reference line across the axes."""
        self._handle.add_vline(
            self._id,
            float(x),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            linestyle=linestyle if linestyle is not None else ls,
            alpha=float(alpha),
            label=label,
        )
        return self

    def axhspan(
        self,
        ymin: float,
        ymax: float,
        xmin: float = 0.0,
        xmax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a horizontal shaded rectangle across the axes."""
        self._handle.add_hspan(
            self._id,
            float(ymin),
            float(ymax),
            xmin_frac=float(xmin),
            xmax_frac=float(xmax),
            color=color if color is not None else facecolor,
            alpha=float(alpha),
            edgecolor=edgecolor,
            label=label,
        )
        return self

    def axvspan(
        self,
        xmin: float,
        xmax: float,
        ymin: float = 0.0,
        ymax: float = 1.0,
        *,
        color: str | None = None,
        facecolor: str | None = None,
        alpha: float = 0.25,
        edgecolor: str | None = None,
        label: str | None = None,
    ) -> Axes:
        """Add a vertical shaded rectangle across the axes."""
        self._handle.add_vspan(
            self._id,
            float(xmin),
            float(xmax),
            ymin_frac=float(ymin),
            ymax_frac=float(ymax),
            color=color if color is not None else facecolor,
            alpha=float(alpha),
            edgecolor=edgecolor,
            label=label,
        )
        return self

    def add_rect(
        self,
        x_or_xy: float | tuple[float, float],
        y_or_width: float,
        width_or_height: float,
        height: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
    ) -> Axes:
        """Add a rectangle patch (`add_rect((x, y), width, height)` or `add_rect(x, y, width, height)`)."""
        if isinstance(x_or_xy, (tuple, list, np.ndarray)):
            rx, ry = float(x_or_xy[0]), float(x_or_xy[1])
            rw, rh = float(y_or_width), float(width_or_height)
        else:
            if height is None:
                raise TypeError("add_rect(x, y, width, height) requires 4 positional arguments")
            rx, ry = float(x_or_xy), float(y_or_width)
            rw, rh = float(width_or_height), float(height)
        self._handle.add_rect(
            self._id,
            rx,
            ry,
            rw,
            rh,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
        )
        return self

    def add_circle(
        self,
        cx_or_xy: float | tuple[float, float],
        cy_or_radius: float,
        radius: float | None = None,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
    ) -> Axes:
        """Add a circle patch (`add_circle((cx, cy), radius)` or `add_circle(cx, cy, radius)`)."""
        if isinstance(cx_or_xy, (tuple, list, np.ndarray)):
            cx, cy = float(cx_or_xy[0]), float(cx_or_xy[1])
            rad = float(cy_or_radius)
        else:
            if radius is None:
                raise TypeError("add_circle(cx, cy, radius) requires 3 positional arguments")
            cx, cy = float(cx_or_xy), float(cy_or_radius)
            rad = float(radius)
        self._handle.add_circle(
            self._id,
            cx,
            cy,
            rad,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
        )
        return self

    def add_polygon(
        self,
        points: Any,
        *,
        facecolor: str | None = None,
        color: str | None = None,
        edgecolor: str | None = None,
        edgewidth: float | None = None,
        linewidth: float | None = None,
        alpha: float = 1.0,
    ) -> Axes:
        """Add a closed polygon patch from `(N, 2)` coordinates."""
        pts = np.asarray(points, dtype=np.float64)
        self._handle.add_polygon(
            self._id,
            pts,
            facecolor=facecolor if facecolor is not None else color,
            edgecolor=edgecolor,
            edgewidth=edgewidth if edgewidth is not None else linewidth,
            alpha=float(alpha),
        )
        return self

    def text(
        self,
        x: float,
        y: float,
        s: str,
        *,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        ha: str | None = None,
        align: str | None = None,
        transform: str | None = None,
        in_axes_fraction: bool | None = None,
    ) -> Axes:
        """Add text annotation at `(x, y)` in data coordinates or axes fraction (`transform='axes'`)."""
        frac = (
            bool(in_axes_fraction)
            if in_axes_fraction is not None
            else (transform == "axes")
        )
        self._handle.add_annotation(
            self._id,
            str(s),
            float(x),
            float(y),
            color=color,
            font_size=font_size if font_size is not None else fontsize,
            align=align if align is not None else ha,
            in_axes_fraction=frac,
        )
        return self

    def annotate(
        self,
        text: str,
        xy: tuple[float, float],
        xytext: tuple[float, float] | None = None,
        arrowprops: dict[str, Any] | None = None,
        *,
        color: str | None = None,
        fontsize: float | None = None,
        font_size: float | None = None,
        ha: str | None = None,
        align: str | None = None,
        in_axes_fraction: bool = False,
        linewidth: float | None = None,
        lw: float | None = None,
        head_length: float = 6.0,
        head_width: float = 4.0,
    ) -> Axes:
        """Annotate a point `xy` with `text`, emitting an arrow patch if `xytext` or `arrowprops` is provided."""
        fs = font_size if font_size is not None else fontsize
        if xytext is not None or arrowprops is not None:
            props = dict(arrowprops) if arrowprops is not None else {}
            tx, ty = xytext if xytext is not None else xy
            arrow_color = color if color is not None else props.get("color", props.get("edgecolor", props.get("facecolor")))
            arrow_lw = (
                linewidth
                if linewidth is not None
                else (lw if lw is not None else props.get("lw", props.get("linewidth")))
            )
            hl = float(props.get("head_length", props.get("headlength", head_length)))
            hw = float(props.get("head_width", props.get("headwidth", head_width)))
            self._handle.add_arrow(
                self._id,
                float(xy[0]),
                float(xy[1]),
                [float(tx), float(ty)],
                text=str(text) if text else None,
                color=arrow_color,
                linewidth=float(arrow_lw) if arrow_lw is not None else None,
                head_length=hl,
                head_width=hw,
                font_size=float(fs) if fs is not None else None,
            )
            return self

        self._handle.add_annotation(
            self._id,
            str(text),
            float(xy[0]),
            float(xy[1]),
            color=color,
            font_size=fs,
            align=align if align is not None else ha,
            in_axes_fraction=bool(in_axes_fraction),
        )
        return self

    # ------------------------------------------------------------------
    # Twin Axes & Marginal Panels
    # ------------------------------------------------------------------

    def twinx(self) -> Axes:
        """Create or retrieve a twin X axes sharing this axes' X-axis with an independent right Y-axis."""
        twin_id = self._handle.create_twin_x(self._id)
        return Axes(self._figure, self._handle, twin_id)

    def twiny(self) -> Axes:
        """Create or retrieve a twin Y axes sharing this axes' Y-axis with an independent top X-axis."""
        twin_id = self._handle.create_twin_y(self._id)
        return Axes(self._figure, self._handle, twin_id)

    def panel(
        self,
        side: str = "r",
        width: float | None = 0.5,
        pad: float | None = None,
        *,
        loc: str | None = None,
    ) -> Axes:
        """Attach a marginal panel axes on `side` (`'r'`, `'l'`, `'t'`, `'b'`)."""
        resolved_side = loc if loc is not None else side
        panel_id = self._handle.create_panel(
            self._id,
            side=resolved_side,
            width_in=float(width) if width is not None else None,
            pad_pt=float(pad) if pad is not None else None,
        )
        return Axes(self._figure, self._handle, panel_id)

    # ------------------------------------------------------------------
    # 3D Plotting Methods
    # ------------------------------------------------------------------

    def plot_surface(
        self,
        X: Any,
        Y: Any,
        Z: Any,
        *,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        wireframe: bool = False,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable:
        """Plot a 3D surface on `(X, Y, Z)` and return a `Mappable`."""
        self._is_3d = True
        z_arr = np.asarray(Z, dtype=np.float64)
        mappable = self._record_mappable(z_arr, cmap or colormap, vmin, vmax)
        self._handle.add_surface3d(
            self._id,
            X,
            Y,
            z_arr,
            colormap=mappable.colormap,
            vmin=mappable.vmin,
            vmax=mappable.vmax,
            wireframe=bool(wireframe),
            alpha=float(alpha),
            label=label,
        )
        return mappable

    def scatter3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        s: Any = None,
        c: Any = None,
        color: str | None = None,
        cmap: str | None = None,
        colormap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Mappable | Axes:
        """Plot 3D scatter markers."""
        self._is_3d = True
        c_values = None
        resolved_color = color
        if c is not None:
            if isinstance(c, str):
                resolved_color = c
            else:
                c_values = np.asarray(c, dtype=np.float64)

        mappable: Mappable | None = None
        if c_values is not None:
            mappable = self._record_mappable(c_values, cmap or colormap, vmin, vmax)
            use_cmap: str | None = mappable.colormap
            use_vmin = mappable.vmin
            use_vmax = mappable.vmax
        else:
            use_cmap = cmap or colormap
            use_vmin = vmin
            use_vmax = vmax

        self._handle.add_scatter3d(
            self._id,
            x,
            y,
            z,
            sizes=s,
            color=resolved_color,
            c_values=c_values,
            colormap=use_cmap,
            vmin=use_vmin,
            vmax=use_vmax,
            alpha=float(alpha),
            label=label,
        )
        return mappable if mappable is not None else self

    def plot3d(
        self,
        x: Any,
        y: Any,
        z: Any,
        *,
        color: str | None = None,
        c: str | None = None,
        linewidth: float | None = None,
        lw: float | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D polyline."""
        self._is_3d = True
        self._handle.add_line3d(
            self._id,
            x,
            y,
            z,
            color=color if color is not None else c,
            linewidth=linewidth if linewidth is not None else lw,
            alpha=float(alpha),
            label=label,
        )
        return self

    line3d = plot3d

    def plot_trisurf(
        self,
        vertices: Any,
        indices: Any = None,
        *,
        z: Any = None,
        triangles: Any = None,
        vertex_colors: Any = None,
        color: str | None = None,
        face_color: str | None = None,
        alpha: float = 1.0,
        label: str | None = None,
    ) -> Axes:
        """Plot a 3D triangle mesh (`plot_trisurf(vertices, indices)` or `(x, y, z=z, triangles=tris)`)."""
        self._is_3d = True
        if z is not None and triangles is not None:
            x_arr = np.asarray(vertices, dtype=np.float64)
            y_arr = np.asarray(indices, dtype=np.float64)
            z_arr = np.asarray(z, dtype=np.float64)
            verts = np.column_stack([x_arr, y_arr, z_arr])
            tris = triangles
        else:
            verts = vertices
            tris = triangles if triangles is not None else indices
            if tris is None:
                raise ValueError("plot_trisurf/mesh3d requires triangle indices")

        self._handle.add_mesh3d(
            self._id,
            verts,
            tris,
            vertex_colors=vertex_colors,
            face_color=face_color if face_color is not None else color,
            alpha=float(alpha),
            label=label,
        )
        return self

    mesh3d = plot_trisurf

    def view_init(
        self,
        elev: float | None = None,
        azim: float | None = None,
        *,
        distance: float | None = None,
        fov: float | None = None,
        orthographic: bool | None = None,
    ) -> Axes:
        """Configure the 3D camera elevation, azimuth, distance, FOV, and projection."""
        self._is_3d = True
        self._handle.set_camera3d(
            self._id,
            elev=elev,
            azim=azim,
            distance=distance,
            fov=fov,
            orthographic=orthographic,
        )
        return self

    # ------------------------------------------------------------------
    # UltraPlot `format(...)` & Matplotlib Setters
    # ------------------------------------------------------------------

    def format(
        self,
        *,
        title: str | None = None,
        title_align: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        zlim: tuple[float, float] | None = None,
        xscale: Any = None,
        yscale: Any = None,
        zscale: Any = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        spines: Any = None,
        xrotation: float | None = None,
        tick_rotation_x: float | None = None,
        aspect: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        facecolor: str | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: Any = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: Any = None,
        color_norm: Any = None,
    ) -> Axes:
        """Configure axes formatting using UltraPlot-style keyword arguments."""
        gx = xgrid if xgrid is not None else grid
        gy = ygrid if ygrid is not None else grid
        mx = xminor if xminor is not None else minor
        my = yminor if yminor is not None else minor
        ix = invert_x if invert_x is not None else xreverse
        iy = invert_y if invert_y is not None else yreverse
        if ix is not None:
            self._invert_x = bool(ix)
        if iy is not None:
            self._invert_y = bool(iy)
        rot_x = tick_rotation_x if tick_rotation_x is not None else xrotation
        marg_x = xmargin if xmargin is not None else margin
        marg_y = ymargin if ymargin is not None else margin
        resolved_norm = color_norm if color_norm is not None else norm

        self._handle.format_axes(
            self._id,
            title=title,
            title_align=title_align,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            xlim=(float(xlim[0]), float(xlim[1])) if xlim is not None else None,
            ylim=(float(ylim[0]), float(ylim[1])) if ylim is not None else None,
            zlim=(float(zlim[0]), float(zlim[1])) if zlim is not None else None,
            xscale=xscale,
            yscale=yscale,
            zscale=zscale,
            invert_x=ix,
            invert_y=iy,
            aspect=aspect,
            grid_x=gx,
            grid_y=gy,
            minor_ticks_x=mx,
            minor_ticks_y=my,
            spines=spines,
            xticks=xticks,
            yticks=yticks,
            xticklabels=list(xticklabels) if xticklabels is not None else None,
            yticklabels=list(yticklabels) if yticklabels is not None else None,
            tick_rotation_x=float(rot_x) if rot_x is not None else None,
            facecolor=facecolor,
            margin_x=float(marg_x) if marg_x is not None else None,
            margin_y=float(marg_y) if marg_y is not None else None,
            cycle=cycle,
            color_norm=resolved_norm,
        )
        return self

    def set_title(self, label: str, loc: str | None = None, align: str | None = None) -> Axes:
        self._handle.format_axes(self._id, title=label, title_align=align or loc)
        return self

    def set_xlabel(self, xlabel: str) -> Axes:
        self._handle.format_axes(self._id, xlabel=xlabel)
        return self

    def set_ylabel(self, ylabel: str) -> Axes:
        self._handle.format_axes(self._id, ylabel=ylabel)
        return self

    def set_zlabel(self, zlabel: str) -> Axes:
        self._handle.format_axes(self._id, zlabel=zlabel)
        return self

    def set_xlim(self, left: Any = None, right: float | None = None) -> Axes:
        if right is None and isinstance(left, (tuple, list, np.ndarray)):
            lo, hi = float(left[0]), float(left[1])
        else:
            lo, hi = float(left), float(right)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, xlim=(lo, hi))
        return self

    def set_ylim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, ylim=(lo, hi))
        return self

    def set_zlim(self, bottom: Any = None, top: float | None = None) -> Axes:
        if top is None and isinstance(bottom, (tuple, list, np.ndarray)):
            lo, hi = float(bottom[0]), float(bottom[1])
        else:
            lo, hi = float(bottom), float(top)  # type: ignore[arg-type]
        self._handle.format_axes(self._id, zlim=(lo, hi))
        return self

    def set_xscale(self, value: str, **kwargs: Any) -> Axes:
        spec: Any = {"kind": value, **kwargs} if kwargs else value
        self._handle.format_axes(self._id, xscale=spec)
        return self

    def set_yscale(self, value: str, **kwargs: Any) -> Axes:
        spec: Any = {"kind": value, **kwargs} if kwargs else value
        self._handle.format_axes(self._id, yscale=spec)
        return self

    def set_zscale(self, value: str, **kwargs: Any) -> Axes:
        spec: Any = {"kind": value, **kwargs} if kwargs else value
        self._handle.format_axes(self._id, zscale=spec)
        return self

    def grid(self, visible: bool = True, axis: str = "both") -> Axes:
        ax_norm = axis.strip().lower()
        gx = bool(visible) if ax_norm in ("both", "x") else None
        gy = bool(visible) if ax_norm in ("both", "y") else None
        self._handle.format_axes(self._id, grid_x=gx, grid_y=gy)
        return self

    def invert_xaxis(self) -> Axes:
        self._invert_x = not self._invert_x
        self._handle.format_axes(self._id, invert_x=self._invert_x)
        return self

    def invert_yaxis(self) -> Axes:
        self._invert_y = not self._invert_y
        self._handle.format_axes(self._id, invert_y=self._invert_y)
        return self

    def set_aspect(self, aspect: Any) -> Axes:
        self._handle.format_axes(self._id, aspect=aspect)
        return self

    def set_xticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            xticks=ticks,
            xticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_yticks(self, ticks: Any, labels: Sequence[str] | None = None) -> Axes:
        self._handle.format_axes(
            self._id,
            yticks=ticks,
            yticklabels=list(labels) if labels is not None else None,
        )
        return self

    def set_xticklabels(self, labels: Sequence[str]) -> Axes:
        self._handle.format_axes(self._id, xticklabels=list(labels))
        return self

    def set_yticklabels(self, labels: Sequence[str]) -> Axes:
        self._handle.format_axes(self._id, yticklabels=list(labels))
        return self

    def set_facecolor(self, color: str) -> Axes:
        self._handle.format_axes(self._id, facecolor=color)
        return self

    # ------------------------------------------------------------------
    # Guides (Legend & Colorbar)
    # ------------------------------------------------------------------

    def legend(
        self,
        loc: str = "ur",
        *,
        title: str | None = None,
        ncols: int | None = None,
        ncol: int | None = None,
        frameon: bool | None = None,
        fontsize: float | None = None,
    ) -> Axes:
        """Add an axes-level legend."""
        cols = ncols if ncols is not None else ncol
        self._handle.add_legend(
            target_kind="axes",
            axes_id=self._id,
            loc=loc,
            title=title,
            ncols=cols,
            frameon=frameon,
            fontsize=fontsize,
        )
        return self

    def colorbar(
        self,
        mappable: Mappable | None = None,
        *,
        loc: str = "r",
        side: str | None = None,
        cmap: str | None = None,
        vmin: float | None = None,
        vmax: float | None = None,
        label: str | None = None,
        ticks: Any = None,
        width: float | None = None,
        pad: float | None = None,
    ) -> Axes:
        """Add an axes-level colorbar for `mappable` (or the most recent mappable on this axes)."""
        m = mappable if mappable is not None else self._last_mappable
        resolved_cmap = cmap if cmap is not None else (m.colormap if m is not None else self._default_cmap())
        resolved_vmin = float(vmin) if vmin is not None else (m.vmin if m is not None else 0.0)
        resolved_vmax = float(vmax) if vmax is not None else (m.vmax if m is not None else 1.0)
        self._handle.add_colorbar(
            target_kind="axes",
            axes_id=self._id,
            side=side if side is not None else loc,
            colormap=resolved_cmap,
            vmin=resolved_vmin,
            vmax=resolved_vmax,
            label=label,
            ticks=ticks,
            width_pt=width,
            pad_pt=pad,
        )
        return self
