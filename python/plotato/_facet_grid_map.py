"""Mapping methods (map and map_dataframe) for FacetGrid."""

from __future__ import annotations

import logging

from collections.abc import Callable, Sequence
from typing import Any, TYPE_CHECKING, cast

from ._facet_extract import (
    _DATA_BEARING_KWARGS,
    _is_column_key,
    _LazyXarraySubset,
    _to_numeric_plot_array,
)
from ._facet_helpers import (
    _callable_accepts,
    _is_bound_axes_method,
    _is_unbound_axes_method,
)
from ._facet_subsets import (
    _apply_category_ticks,
    _encode_axis_values,
    _global_categories,
)

if TYPE_CHECKING:
    from .facet import FacetGrid


if TYPE_CHECKING:
    from ._typing_hosts import _FacetGridMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FacetGridMapMixin(_MixinBase):
    """Mixin providing methods for ``FacetGrid``."""

    def map(
        self,
        func: str | Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> FacetGrid:
        """Apply a plotting function to every `(facet, hue)` subset.

        Parameters
        ----------
        func : str or callable
            Either an :class:`~plotato.Axes` method name (e.g. ``"scatter"``,
            ``"plot"``, ``"hist"``), an unbound ``Axes`` method (e.g.
            ``Axes.scatter``), or a callable receiving ``(*column_arrays, ...)``
            (and ``ax=ax``, ``color=...``, ``label=...`` if accepted).
        *args : hashable
            Column names to extract from each subset and pass positionally to
            ``func``.
        **kwargs
            Additional keyword arguments forwarded to ``func``.

        Returns
        -------
        FacetGrid
            This grid for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(10)
        >>> x = rng.normal(0.0, 1.0, 60)
        >>> data = {"x": x, "y": 0.8 * x + rng.normal(0.0, 0.3, 60), "panel": ["A"] * 30 + ["B"] * 30}
        >>> g = plt.FacetGrid(data, col="panel").map("scatter", "x", "y", s=18)
        >>> assert len(g.to_svg()) > 0
        """
        if _is_bound_axes_method(func):
            raise TypeError(
                "Pass an Axes method name (e.g. 'scatter') or unbound Axes method "
                "(e.g. Axes.scatter), not a method bound to a single Axes instance."
            )

        func_name = func if isinstance(func, str) else getattr(func, "__name__", None)
        self._validate_hue_conflicts(func_name, kwargs)

        xr_snapshot: tuple[Any, ...] | None = None
        if self._xr_dataset is not None and args:
            xr_snapshot = (
                self._columns,
                self._n_rows,
                self._facet_indices,
                self._hue_indices,
            )

        try:
            if self._xr_dataset is not None and args:
                self._rebind_xarray_columns(args)

            for col_name in args:
                if not _is_column_key(col_name, self._columns):
                    raise KeyError(
                        f"Column {col_name!r} not found in FacetGrid data "
                        f"(available: {list(self._columns.keys())})"
                    )

            self._update_legend_meta(func_name, kwargs)

            hue_iter: Sequence[Any] = (
                self.hue_names if self.hue_var is not None else [None]
            )
            user_has_color = "color" in kwargs or "c" in kwargs
            user_has_label = "label" in kwargs

            # Inspect callable once outside the loop.
            is_str = isinstance(func, str)
            is_unbound_ax = (not is_str) and _is_unbound_axes_method(func)
            if not is_str and not is_unbound_ax:
                if not callable(func):
                    raise TypeError(
                        f"`func` must be a callable or Axes method name, got {type(func).__name__!r}"
                    )
                has_varkw, kw_names, pos_names = _callable_accepts(func)
            else:
                has_varkw, kw_names, pos_names = True, set(), []

            # Align categorical x/y consistently across hues/facets for Axes methods.
            active_idx = self._active_row_indices()
            col_cats: list[list[str] | None] = []
            if is_str or is_unbound_ax:
                for col_name in args:
                    base_arr = (
                        self._columns[col_name][active_idx]
                        if active_idx.size > 0
                        else self._columns[col_name]
                    )
                    col_cats.append(_global_categories(base_arr, dropna=self.dropna))
            else:
                col_cats = [None] * len(args)

            x_cats = col_cats[0] if len(col_cats) >= 1 else None
            y_cats = col_cats[1] if len(col_cats) >= 2 else None

            for facet_key, ax in self.axes_map.items():
                for hue_val in hue_iter:
                    idx = self._subset_indices(facet_key, hue_val)
                    idx = self._drop_missing_indices(idx, args)
                    if idx.size == 0:
                        continue

                    if is_str or is_unbound_ax:
                        col_arrays = [
                            _encode_axis_values(self._columns[col_name][idx], cats)
                            for col_name, cats in zip(args, col_cats)
                        ]
                    else:
                        col_arrays = [self._columns[col_name][idx] for col_name in args]

                    call_kw = dict(kwargs)
                    if self.hue_var is not None:
                        if not user_has_color and (has_varkw or "color" in kw_names):
                            call_kw["color"] = self.palette[hue_val]
                        if not user_has_label and (has_varkw or "label" in kw_names):
                            call_kw["label"] = str(hue_val)

                    if is_str:
                        method = getattr(ax, func)  # type: ignore[arg-type]
                        method(*col_arrays, **call_kw)
                    elif is_unbound_ax:
                        func(ax, *col_arrays, **call_kw)  # type: ignore[operator]
                    else:
                        if pos_names and pos_names[0] == "ax":
                            func(ax, *col_arrays, **call_kw)  # type: ignore[operator]
                        elif has_varkw or "ax" in kw_names:
                            call_kw.setdefault("ax", ax)
                            func(*col_arrays, **call_kw)  # type: ignore[operator]
                        else:
                            func(*col_arrays, **call_kw)  # type: ignore[operator]

                if x_cats is not None or y_cats is not None:
                    _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)
        finally:
            if xr_snapshot is not None:
                (
                    self._columns,
                    self._n_rows,
                    self._facet_indices,
                    self._hue_indices,
                ) = xr_snapshot

        if args:
            x_lbl = str(args[0]) if len(args) >= 1 else None
            y_lbl = str(args[1]) if len(args) >= 2 else None
            self._apply_auto_axis_labels(x_var=x_lbl, y_var=y_lbl)

        return cast("FacetGrid", self)

    def map_dataframe(
        self,
        func: str | Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> FacetGrid:
        """Apply a plotting function to every `(facet, hue)` subset as ``data=subset``.

        Parameters
        ----------
        func : str or callable
            Either an :class:`~plotato.Axes` method name (e.g. ``"scatter"``,
            ``"boxplot"``), an unbound ``Axes`` method, or a callable accepting
            ``data=subset`` (plus ``ax=ax``, ``color=...``, ``label=...`` if
            accepted).
        *args
            Additional positional arguments forwarded to ``func`` (for example
            column names like ``x``, ``y``).
        **kwargs
            Additional keyword arguments forwarded to ``func``.

        Returns
        -------
        FacetGrid
            This grid for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> rng = np.random.default_rng(11)
        >>> x = np.linspace(0.0, 5.0, 30)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]) + rng.normal(0.0, 0.1, 60), "grp": ["A"] * 30 + ["B"] * 30}
        >>> g = plt.FacetGrid(data, col="grp").map_dataframe("plot", x="x", y="y")
        >>> assert len(g.to_svg()) > 0
        """
        if _is_bound_axes_method(func):
            raise TypeError(
                "Pass an Axes method name (e.g. 'scatter') or unbound Axes method "
                "(e.g. Axes.scatter), not a method bound to a single Axes instance."
            )

        func_name = func if isinstance(func, str) else getattr(func, "__name__", None)
        self._validate_hue_conflicts(func_name, kwargs)
        self._update_legend_meta(func_name, kwargs)

        # For xarray.Dataset-backed grids, bind participating columns per-call without
        # mutating the grid's baseline columns so chained map_dataframe calls stay independent.
        use_lazy_xr_callback = False
        xr_snapshot: tuple[Any, ...] | None = None
        if self._xr_dataset is not None:
            xr_snapshot = (
                self._columns,
                self._n_rows,
                self._facet_indices,
                self._hue_indices,
            )

        try:
            if self._xr_dataset is not None:
                ds = self._xr_dataset
                xr_candidates: list[Any] = []
                for a in args:
                    try:
                        if a in ds.data_vars or a in ds.coords:
                            xr_candidates.append(a)
                    except TypeError as _exc:
                        _LOGGER.debug(
                            "_facet_grid_map.map_dataframe: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )
                for k, v in kwargs.items():
                    if k not in _DATA_BEARING_KWARGS:
                        continue
                    try:
                        if v in ds.data_vars or v in ds.coords:
                            xr_candidates.append(v)
                    except TypeError as _exc:
                        _LOGGER.debug(
                            "_facet_grid_map.map_dataframe: suppressed %s: %s",
                            type(_exc).__name__,
                            _exc,
                        )

                if xr_candidates:
                    self._rebind_xarray_columns(xr_candidates, include_same_dims=True)
                elif (isinstance(func, str) or _is_unbound_axes_method(func)) and (
                    args or "x" in kwargs or "y" in kwargs
                ):
                    # Explicit column names were supplied for an Axes method, but none
                    # matched the Dataset — validate so missing names raise KeyError
                    # instead of silently plotting zero rows.
                    avail = [str(k) for k in [*ds.data_vars.keys(), *ds.coords.keys()]]
                    for candidate in (
                        *args,
                        *(kwargs[k] for k in ("x", "y") if k in kwargs),
                    ):
                        if isinstance(candidate, str):
                            raise KeyError(
                                f"Variable or coordinate {candidate!r} not found in xarray Dataset (available: {avail})"
                            )
                elif (
                    self.row_var is None
                    and self.col_var is None
                    and self.hue_var is None
                ):
                    # Ungrouped FacetGrid(ds).map_dataframe(callback): always pass a fresh
                    # lazy per-key Mapping view so accessing any variable (`x`, `y`, `aux`)
                    # works independently of prior calls without cross-dim broadcasting.
                    use_lazy_xr_callback = True

            hue_iter: Sequence[Any] = (
                self.hue_names if self.hue_var is not None else [None]
            )
            user_has_color = "color" in kwargs or "c" in kwargs
            user_has_label = "label" in kwargs

            is_str = isinstance(func, str)
            is_unbound_ax = (not is_str) and _is_unbound_axes_method(func)
            if not is_str and not is_unbound_ax:
                if not callable(func):
                    raise TypeError(
                        f"`func` must be a callable or Axes method name, got {type(func).__name__!r}"
                    )
                has_varkw, kw_names, pos_names = _callable_accepts(func)
            else:
                has_varkw, kw_names, pos_names = True, set(), []

            # Collect column keys passed either positionally or via x=/y= (supports int/hashable keys!).
            pos_cols = [a for a in args if _is_column_key(a, self._columns)]
            kw_cols = [
                kwargs[k]
                for k in ("x", "y")
                if k in kwargs and _is_column_key(kwargs[k], self._columns)
            ]
            filter_cols = list(dict.fromkeys([*pos_cols, *kw_cols]))

            # Identify x and y columns for global categorical alignment on Axes methods.
            x_col = (
                kwargs["x"] if "x" in kwargs else (args[0] if len(args) >= 1 else None)
            )
            y_col = (
                kwargs["y"] if "y" in kwargs else (args[1] if len(args) >= 2 else None)
            )
            if not _is_column_key(x_col, self._columns):
                x_col = None
            if not _is_column_key(y_col, self._columns):
                y_col = None

            active_idx = self._active_row_indices()
            x_cats: list[str] | None = None
            y_cats: list[str] | None = None
            if is_str or is_unbound_ax:
                if x_col is not None:
                    base_x = (
                        self._columns[x_col][active_idx]
                        if active_idx.size > 0
                        else self._columns[x_col]
                    )
                    x_cats = _global_categories(base_x, dropna=self.dropna)
                if y_col is not None:
                    base_y = (
                        self._columns[y_col][active_idx]
                        if active_idx.size > 0
                        else self._columns[y_col]
                    )
                    y_cats = _global_categories(base_y, dropna=self.dropna)

            for facet_key, ax in self.axes_map.items():
                for hue_val in hue_iter:
                    if use_lazy_xr_callback:
                        subset: Any = _LazyXarraySubset(self._xr_dataset)
                    else:
                        idx = self._subset_indices(facet_key, hue_val)
                        if filter_cols:
                            idx = self._drop_missing_indices(idx, filter_cols)
                        if idx.size == 0:
                            continue

                        if is_str or is_unbound_ax:
                            sub_dict = self._slice_dict(idx)
                            if x_col is not None and x_cats is not None:
                                sub_dict[x_col] = _encode_axis_values(
                                    sub_dict[x_col], x_cats
                                )
                            if y_col is not None and y_cats is not None:
                                sub_dict[y_col] = _encode_axis_values(
                                    sub_dict[y_col], y_cats
                                )
                            for fc in filter_cols:
                                if fc in sub_dict and not (
                                    (fc == x_col and x_cats is not None)
                                    or (fc == y_col and y_cats is not None)
                                ):
                                    sub_dict[fc] = _to_numeric_plot_array(sub_dict[fc])
                            subset = sub_dict
                        else:
                            subset = self._slice_dataframe(idx)

                    call_kw = dict(kwargs)
                    if self.hue_var is not None:
                        if not user_has_color and (has_varkw or "color" in kw_names):
                            call_kw["color"] = self.palette[hue_val]
                        if not user_has_label and (has_varkw or "label" in kw_names):
                            call_kw["label"] = str(hue_val)

                    if is_str or is_unbound_ax:
                        # Resolve non-string column keys (e.g. int 0, 1) directly to arrays since
                        # plotato.data._get_column only resolves `str` keys from `data=`.
                        resolved_args = tuple(
                            subset[a]
                            if (not isinstance(a, str) and _is_column_key(a, subset))
                            else a
                            for a in args
                        )
                        for kw_key in ("x", "y"):
                            if (
                                kw_key in call_kw
                                and not isinstance(call_kw[kw_key], str)
                                and _is_column_key(call_kw[kw_key], subset)
                            ):
                                call_kw[kw_key] = subset[call_kw[kw_key]]

                        if is_str:
                            method = getattr(ax, func)  # type: ignore[arg-type]
                            method(*resolved_args, data=subset, **call_kw)
                        else:
                            func(ax, *resolved_args, data=subset, **call_kw)  # type: ignore[operator]
                    else:
                        if pos_names and pos_names[0] == "ax":
                            if len(pos_names) >= 2 and pos_names[1] == "data":
                                func(ax, subset, *args, **call_kw)  # type: ignore[operator]
                            elif has_varkw or "data" in kw_names:
                                call_kw.setdefault("data", subset)
                                func(ax, *args, **call_kw)  # type: ignore[operator]
                            else:
                                func(ax, subset, *args, **call_kw)  # type: ignore[operator]
                        elif pos_names and pos_names[0] == "data":
                            if len(pos_names) >= 2 and pos_names[1] == "ax":
                                func(subset, ax, *args, **call_kw)  # type: ignore[operator]
                            else:
                                if has_varkw or "ax" in kw_names:
                                    call_kw.setdefault("ax", ax)
                                func(subset, *args, **call_kw)  # type: ignore[operator]
                        else:
                            if has_varkw or "ax" in kw_names:
                                call_kw.setdefault("ax", ax)
                            if has_varkw or "data" in kw_names:
                                call_kw.setdefault("data", subset)
                                func(*args, **call_kw)  # type: ignore[operator]
                            else:
                                func(subset, *args, **call_kw)  # type: ignore[operator]

                if x_cats is not None or y_cats is not None:
                    _apply_category_ticks(ax, x_cats=x_cats, y_cats=y_cats)

            x_lbl = str(x_col) if x_col is not None else None
            y_lbl = str(y_col) if y_col is not None else None
        finally:
            if xr_snapshot is not None:
                (
                    self._columns,
                    self._n_rows,
                    self._facet_indices,
                    self._hue_indices,
                ) = xr_snapshot

        self._apply_auto_axis_labels(x_var=x_lbl, y_var=y_lbl)

        return cast("FacetGrid", self)
