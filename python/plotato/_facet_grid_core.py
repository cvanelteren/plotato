"""Core state, subsetting, and property methods for FacetGrid."""

from __future__ import annotations

import logging

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from ._typing import ArrayLike, CycleLike, DataContainer

import numpy as np

from . import colors as _colors
from . import data as _data
from ._bridge import figure_bridge
from ._facet_extract import (
    _LEGEND_KIND_MAP,
    _NA_LABEL,
    _extract_table,
    _extract_xarray_dataset,
    _iter_array_values,
    _missing_mask,
    _to_python_scalar,
    _unwrap_data,
)
from ._facet_helpers import (
    _format_abc_label,
    _index_groups,
    _ordered_unique_levels,
    _resolve_hue_palette,
    _share_is_disabled,
)
from .axes import Axes
from .figure import AxesGrid, Figure, subplots

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_hosts import _FacetGridMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _FacetGridCoreMixin(_MixinBase):
    """Mixin providing methods for ``FacetGrid``."""

    def __init__(
        self,
        data: ArrayLike | DataContainer,
        *,
        row: str | None = None,
        col: str | None = None,
        hue: str | None = None,
        col_wrap: int | None = None,
        row_order: Sequence[Any] | None = None,
        col_order: Sequence[Any] | None = None,
        hue_order: Sequence[Any] | None = None,
        palette: Any = None,
        cycle: CycleLike | None = None,
        share: bool | int | str | None = True,
        sharex: bool | int | str | None = None,
        sharey: bool | int | str | None = None,
        margin_titles: bool = False,
        dropna: bool = True,
        abc: bool | str = False,
        suptitle: str | None = None,
        figsize: tuple[Any, Any] | None = None,
        refwidth: float | str | None = None,
        axwidth: float | str | None = None,
        axheight: float | str | None = None,
        aspect: float | None = None,
        subplot_kw: Mapping[str, object] | None = None,
        gridspec_kw: Mapping[str, object] | None = None,
        _preextracted: tuple[dict[Any, np.ndarray], int, Any] | None = None,
        **figure_kwargs: object,
    ) -> None:
        # Validate col_wrap combinations.
        if col_wrap is not None:
            if row is not None:
                raise ValueError("Cannot use `col_wrap` together with `row`.")
            if col is None:
                raise ValueError("`col_wrap` requires `col` to be specified.")
            if (
                isinstance(col_wrap, bool)
                or not isinstance(col_wrap, int)
                or col_wrap < 1
            ):
                raise ValueError(
                    f"`col_wrap` must be a positive integer, got {col_wrap!r}."
                )

        self._xr_dataset: Any = None
        if _preextracted is not None:
            self._columns, self._n_rows, self._raw_data = _preextracted
            if _data._is_xarray_dataset(self._raw_data):
                self._xr_dataset = self._raw_data
        else:
            raw_unwrapped = _unwrap_data(data)
            required_cols = [c for c in (row, col, hue) if c is not None]
            if _data._is_xarray_dataset(raw_unwrapped):
                self._xr_dataset = raw_unwrapped
                if required_cols:
                    # Include only vars/coords whose dims are a subset of the grouping dims
                    # (so same-dim columns like x/y/size are available to callbacks, while
                    # extra dims like aux(s, j) or extra(s, other) are never broadcast).
                    self._columns, self._n_rows, self._raw_data = (
                        _extract_xarray_dataset(
                            raw_unwrapped, required_cols, exact=False
                        )
                    )
                else:
                    if not raw_unwrapped.data_vars and not raw_unwrapped.coords:
                        raise ValueError(
                            "Cannot facet empty xarray Dataset (0 variables)."
                        )
                    self._columns, self._n_rows, self._raw_data = (
                        {},
                        0,
                        raw_unwrapped,
                    )
            else:
                self._columns, self._n_rows, self._raw_data = _extract_table(
                    data, required_cols=required_cols
                )

        self.row_var: str | None = row
        self.col_var: str | None = col
        self.hue_var: str | None = hue
        self.col_wrap: int | None = col_wrap
        self.margin_titles: bool = bool(margin_titles)
        self.dropna: bool = bool(dropna)
        self._abc: bool | str = abc

        # Determine ordered facet & hue levels.
        self.row_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[row], order=row_order, dropna=self.dropna
            )
            if row is not None
            else []
        )
        self.col_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[col], order=col_order, dropna=self.dropna
            )
            if col is not None
            else []
        )
        self.hue_names: list[Any] = (
            _ordered_unique_levels(
                self._columns[hue], order=hue_order, dropna=self.dropna
            )
            if hue is not None
            else []
        )

        if row is not None and not self.row_names:
            raise ValueError(
                f"Facet column `row={row!r}` has no valid levels after dropna={self.dropna}."
            )
        if col is not None and not self.col_names:
            raise ValueError(
                f"Facet column `col={col!r}` has no valid levels after dropna={self.dropna}."
            )

        # Resolve consistent global hue palette.
        self.palette: dict[Any, str] = _resolve_hue_palette(
            self.hue_names, palette=palette, cycle=cycle
        )

        # Compute grid geometry.
        if row is None and col is None:
            self.nrows, self.ncols = 1, 1
            facet_keys = [(None, None)]
        elif row is None and col is not None:
            n_cols_total = len(self.col_names)
            if col_wrap is not None:
                self.ncols = min(col_wrap, n_cols_total)
                self.nrows = math.ceil(n_cols_total / self.ncols)
            else:
                self.nrows = 1
                self.ncols = n_cols_total
            facet_keys = [(None, c) for c in self.col_names]
        elif row is not None and col is None:
            self.nrows = len(self.row_names)
            self.ncols = 1
            facet_keys = [(r, None) for r in self.row_names]
        else:
            self.nrows = len(self.row_names)
            self.ncols = len(self.col_names)
            facet_keys = [(r, c) for r in self.row_names for c in self.col_names]

        # Build Plotato figure + SubplotGrid.
        sp_kwargs = dict(figure_kwargs)
        if share is not None:
            sp_kwargs["share"] = share
        if sharex is not None:
            sp_kwargs["sharex"] = sharex
        if sharey is not None:
            sp_kwargs["sharey"] = sharey

        if figsize is not None:
            sp_kwargs["figsize"] = figsize
        if refwidth is not None:
            sp_kwargs["refwidth"] = refwidth
        elif axwidth is not None:
            sp_kwargs["axwidth"] = axwidth
        elif figsize is None and "figwidth" not in sp_kwargs:
            # Sensible default panel width for multi-panel grids.
            sp_kwargs["refwidth"] = 2.6 if self.ncols > 1 else 3.4
        if axheight is not None:
            sp_kwargs["axheight"] = axheight
        if aspect is not None:
            sp_kwargs["aspect"] = aspect
        if suptitle is not None:
            sp_kwargs["suptitle"] = suptitle
        if subplot_kw is not None:
            sp_kwargs["subplot_kw"] = subplot_kw
        if gridspec_kw is not None:
            sp_kwargs["gridspec_kw"] = gridspec_kw

        has_unused = len(facet_keys) < (self.nrows * self.ncols)
        if has_unused:
            # Explicitly disable figure-level abc (overriding rc["abc"]) so blank
            # trailing cells never receive panel letters.
            sp_kwargs["abc"] = False
        elif abc:
            sp_kwargs["abc"] = abc

        fig, axs = subplots(self.nrows, self.ncols, squeeze=False, **sp_kwargs)
        self.fig: Figure = fig
        self.axs: AxesGrid = axs

        # On wrapped grids with trailing blank cells, keep x-tick labels visible on
        # active panels above blank cells while preserving explicit share modes (All/Row/Auto).
        eff_sharex = sharex if sharex is not None else share
        if has_unused and not _share_is_disabled(eff_sharex):
            figure_bridge(self.fig).set_share_levels(2, None)

        # Map each facet key to its Axes and grid (r, c) position.
        self.axes_map: dict[tuple[Any, Any], Axes] = {}
        self._facet_coords: dict[tuple[Any, Any], tuple[int, int]] = {}
        self._active_axes: list[Axes] = []
        self._unused_axes: list[Axes] = []

        all_axes = list(axs)
        for idx, ax in enumerate(all_axes):
            r_idx, c_idx = divmod(idx, self.ncols)
            if idx < len(facet_keys):
                key = facet_keys[idx]
                self.axes_map[key] = ax
                self._facet_coords[key] = (r_idx, c_idx)
                self._active_axes.append(ax)
                if abc and has_unused:
                    ax.format(abc=_format_abc_label(abc, idx))
            else:
                ax.format(
                    spines="none", xticks=[], yticks=[], grid=False, gridminor=False
                )
                ax.set_axis_off()
                self._unused_axes.append(ax)

        # Pre-compute row index arrays per (row_val, col_val) facet cell.
        self._facet_indices: dict[tuple[Any, Any], np.ndarray] = (
            self._build_facet_indices()
        )
        self._hue_indices: dict[Any, np.ndarray] = self._build_hue_indices()

        # Legend tracking metadata updated by map()/map_dataframe()/facet().
        self._legend_kind: str = "line"
        self._legend_marker: str | None = None
        self._legend_linestyle: str | None = None
        self._legend_alpha: float = 1.0
        self._legend_color_override: str | None = None
        self._facet_legend_index: int | None = None
        self._queued_facet_legend_key: Any = None
        self._queued_facet_slot: dict[str, Any] | None = None
        self._has_custom_xlabel: bool = False
        self._has_custom_ylabel: bool = False

        # Apply clean default facet titles right away.
        self.set_titles()

    def _build_facet_indices(self) -> dict[tuple[Any, Any], np.ndarray]:
        """Pre-compute integer index arrays for every `(row_val, col_val)` facet."""
        row_groups = (
            _index_groups(self._columns[self.row_var], dropna=self.dropna)
            if self.row_var is not None
            else None
        )
        col_groups = (
            _index_groups(self._columns[self.col_var], dropna=self.dropna)
            if self.col_var is not None
            else None
        )

        # Fast path: single facet
        if row_groups is None and col_groups is None:
            return {(None, None): np.arange(self._n_rows, dtype=np.intp)}

        if row_groups is None and col_groups is not None:
            return {
                (None, c): np.asarray(col_groups.get(c, []), dtype=np.intp)
                for c in self.col_names
            }

        if row_groups is not None and col_groups is None:
            return {
                (r, None): np.asarray(row_groups.get(r, []), dtype=np.intp)
                for r in self.row_names
            }

        assert row_groups is not None and col_groups is not None
        # Single-pass joint grouping for O(N) 2D faceting.
        row_arr = self._columns[self.row_var]  # type: ignore[index]
        col_arr = self._columns[self.col_var]  # type: ignore[index]
        row_miss = _missing_mask(row_arr)
        col_miss = _missing_mask(col_arr)
        valid_rows = set(self.row_names)
        valid_cols = set(self.col_names)
        buckets: dict[tuple[object, object], list[int]] = {
            (r, c): [] for r in self.row_names for c in self.col_names
        }
        for idx, (rv, cv) in enumerate(
            zip(_iter_array_values(row_arr), _iter_array_values(col_arr))
        ):
            if row_miss[idx]:
                if self.dropna:
                    continue
                rk: object = _NA_LABEL
            else:
                rk = _to_python_scalar(rv)
            if col_miss[idx]:
                if self.dropna:
                    continue
                ck: object = _NA_LABEL
            else:
                ck = _to_python_scalar(cv)
            if rk in valid_rows and ck in valid_cols:
                buckets[(rk, ck)].append(idx)
        return {k: np.asarray(v, dtype=np.intp) for k, v in buckets.items()}

    def _build_hue_indices(self) -> dict[Any, np.ndarray]:
        """Pre-compute integer index arrays for every hue level."""
        if self.hue_var is None:
            return {}
        hue_groups = _index_groups(self._columns[self.hue_var], dropna=self.dropna)
        return {
            h: np.asarray(hue_groups.get(h, []), dtype=np.intp) for h in self.hue_names
        }

    def _subset_indices(
        self, facet_key: tuple[object, object], hue_val: object = None
    ) -> np.ndarray:
        """Return sorted row indices belonging to `facet_key` (and optionally `hue_val`)."""
        f_idx = self._facet_indices[facet_key]
        if self.hue_var is None:
            return f_idx
        h_idx = self._hue_indices.get(hue_val)
        if h_idx is None or f_idx.size == 0 or h_idx.size == 0:
            return np.empty(0, dtype=np.intp)
        return np.intersect1d(f_idx, h_idx, assume_unique=True)

    def _active_row_indices(self) -> np.ndarray:
        """Return sorted union of all row indices participating in active facets and hues."""
        hue_iter: Sequence[object] = (
            self.hue_names if self.hue_var is not None else [None]
        )
        parts: list[np.ndarray] = []
        for facet_key in self.axes_map:
            for hue_val in hue_iter:
                idx = self._subset_indices(facet_key, hue_val)
                if idx.size > 0:
                    parts.append(idx)
        if not parts:
            return np.empty(0, dtype=np.intp)
        return np.unique(np.concatenate(parts))

    def _slice_dict(self, indices: np.ndarray) -> dict[Any, np.ndarray]:
        """Return a `{col: 1D array}` dict sliced to `indices`."""
        return {k: v[indices] for k, v in self._columns.items()}

    def _slice_dataframe(self, indices: np.ndarray) -> Any:
        """Return a subset preserving native DataFrame/Table type when cheap, else dict."""
        raw = self._raw_data
        if _data._is_pandas_dataframe(raw):
            return raw.iloc[indices]
        if _data._is_pyarrow_table(raw):
            return raw.take(indices)
        return self._slice_dict(indices)

    def _drop_missing_indices(
        self,
        indices: np.ndarray,
        col_names: Sequence[object],
    ) -> np.ndarray:
        """Filter `indices` to rows with no missing values in `col_names` when `self.dropna` is True."""
        if not self.dropna or indices.size == 0 or not col_names:
            return indices
        keep = np.ones(indices.size, dtype=bool)
        for col in col_names:
            if col in self._columns:
                keep &= ~_missing_mask(self._columns[col][indices])
        return indices[keep]

    @property
    def figure(self) -> Figure:
        """Underlying :class:`plotato.Figure`."""
        return self.fig

    @property
    def axes(self) -> AxesGrid:
        """Underlying :class:`plotato.SubplotGrid` (``AxesGrid``)."""
        return self.axs

    @property
    def axes_dict(self) -> dict[Any, Axes]:
        """Mapping from facet level key to :class:`plotato.Axes`.

        - ``col`` only: ``{col_val: ax}``
        - ``row`` only: ``{row_val: ax}``
        - both ``row`` and ``col``: ``{(row_val, col_val): ax}``
        - neither: ``{None: ax}``
        """
        if self.row_var is not None and self.col_var is not None:
            return dict(self.axes_map)
        if self.col_var is not None:
            return {c: ax for (_, c), ax in self.axes_map.items()}
        if self.row_var is not None:
            return {r: ax for (r, _), ax in self.axes_map.items()}
        return {None: self.axes_map[(None, None)]}

    @property
    def hue_colors(self) -> dict[object, str]:
        """Copy of the active `{hue_level: hex_color}` mapping."""
        return dict(self.palette)

    def facet_data(
        self,
    ) -> Iterator[tuple[tuple[object, object], object, Axes, dict[object, np.ndarray]]]:
        """Iterate over ``(facet_key, hue_val, ax, subset_dict)`` across all active panels.

        Yields
        ------
        tuple of (tuple[Any, Any], Any, Axes, dict[Any, numpy.ndarray])
            Four-tuple ``((row_val, col_val), hue_val, ax, subset)`` for each active
            facet panel and hue level.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 4.0, 20)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "panel": ["A"] * 20 + ["B"] * 20}
        >>> g = plt.FacetGrid(data, col="panel")
        >>> subsets = list(g.facet_data())
        >>> assert len(subsets) == 2
        """
        hue_iter: Sequence[object] = (
            self.hue_names if self.hue_var is not None else [None]
        )
        for facet_key, ax in self.axes_map.items():
            for hue_val in hue_iter:
                idx = self._subset_indices(facet_key, hue_val)
                yield facet_key, hue_val, ax, self._slice_dict(idx)

    def _update_legend_meta(
        self,
        func_name: str | None,
        kwargs: Mapping[str, Any],
    ) -> None:
        """Record legend glyph metadata from plotted kind / kwargs."""
        if func_name:
            mapped = _LEGEND_KIND_MAP.get(func_name.lower())
            if mapped is not None:
                self._legend_kind = mapped
        if "marker" in kwargs and kwargs["marker"] is not None:
            self._legend_marker = str(kwargs["marker"])
        elif self._legend_kind == "scatter" and self._legend_marker is None:
            self._legend_marker = "o"
        if "linestyle" in kwargs and kwargs["linestyle"] is not None:
            self._legend_linestyle = str(kwargs["linestyle"])
        elif "ls" in kwargs and kwargs["ls"] is not None:
            self._legend_linestyle = str(kwargs["ls"])
        if "alpha" in kwargs and kwargs["alpha"] is not None:
            try:
                self._legend_alpha = float(kwargs["alpha"])
            except (TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_facet_grid_core._update_legend_meta: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        explicit_c = kwargs.get("color", kwargs.get("c"))
        if isinstance(explicit_c, str):
            try:
                self._legend_color_override = _colors.to_hex(explicit_c)
            except (TypeError, ValueError):
                self._legend_color_override = None
        else:
            self._legend_color_override = None

    def _apply_auto_axis_labels(
        self,
        x_var: str | None = None,
        y_var: str | None = None,
    ) -> None:
        """Apply default axis labels without clobbering user-supplied custom labels."""
        eff_x = x_var if (x_var is not None and not self._has_custom_xlabel) else None
        eff_y = y_var if (y_var is not None and not self._has_custom_ylabel) else None
        if eff_x is None and eff_y is None:
            return
        prev_x = self._has_custom_xlabel
        prev_y = self._has_custom_ylabel
        self.set_axis_labels(x_var=eff_x, y_var=eff_y, clear_inner=True)
        # Preserve custom-label flags so auto-labels don't masquerade as explicit overrides.
        self._has_custom_xlabel = prev_x
        self._has_custom_ylabel = prev_y

    def _rebind_xarray_columns(
        self,
        requested_cols: Sequence[Any],
        *,
        include_same_dims: bool = True,
    ) -> None:
        """For xarray.Dataset-backed FacetGrids, bind participating columns cleanly.

        When ``include_same_dims=True``, also includes other Dataset variables
        and coordinates whose dimensions are a subset of the participating
        dimensions (so callbacks can inspect sibling columns without ever
        broadcasting unrelated dimensions).
        """
        if self._xr_dataset is None:
            return
        ds = self._xr_dataset
        all_keys = [
            c
            for c in (self.row_var, self.col_var, self.hue_var, *requested_cols)
            if c is not None
        ]
        for col in requested_cols:
            if col not in ds.data_vars and col not in ds.coords:
                avail = [str(k) for k in [*ds.data_vars.keys(), *ds.coords.keys()]]
                raise KeyError(
                    f"Variable or coordinate {col!r} not found in xarray Dataset (available: {avail})"
                )
        if not all_keys:
            self._columns, self._n_rows, _ = _extract_xarray_dataset(
                ds, (), exact=False
            )
        else:
            self._columns, self._n_rows, _ = _extract_xarray_dataset(
                ds, all_keys, exact=not include_same_dims
            )
        self._facet_indices = self._build_facet_indices()
        self._hue_indices = self._build_hue_indices()

    def _validate_hue_conflicts(
        self,
        func_name: str | None,
        kwargs: Mapping[str, object],
    ) -> None:
        """Raise ValueError if `hue` conflicts with `hexbin` or explicit `color`/`c`."""
        if self.hue_var is None:
            return
        if (func_name or "").strip().lower() == "hexbin":
            raise ValueError(
                "FacetGrid with `hue` does not support `hexbin` (bin density is encoded "
                "via colormap); use `col`/`row` faceting instead."
            )
        if "color" in kwargs or "c" in kwargs:
            raise ValueError(
                "Cannot specify explicit `color`/`c` together with `hue`; use `palette` "
                "on FacetGrid to customize hue colors."
            )
