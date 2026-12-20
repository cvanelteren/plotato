"""UltraPlot-compatible `GridSpec` and `SubplotSpec` layout primitives for Plotato."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import Any

import numpy as np


def _normalize_ratios(
    ratios: Sequence[float] | None,
    count: int,
    name: str,
) -> list[float]:
    if ratios is None:
        return [1.0] * count
    vals = [float(v) for v in ratios]
    if len(vals) != count:
        raise ValueError(
            f"{name} length ({len(vals)}) must match grid dimension ({count})"
        )
    if any((not np.isfinite(v)) or v <= 0.0 for v in vals):
        raise ValueError(f"{name} values must be finite and positive, got {vals}")
    return vals


def _normalize_axis_index(key: Any, size: int, axis_name: str) -> slice:
    if isinstance(key, (int, np.integer)):
        idx = int(key)
        if idx < 0:
            idx += size
        if idx < 0 or idx >= size:
            raise IndexError(
                f"GridSpec {axis_name} index {key} out of range for size {size}"
            )
        return slice(idx, idx + 1)
    if isinstance(key, slice):
        start, stop, step = key.indices(size)
        if step != 1:
            raise IndexError(
                f"GridSpec {axis_name} slice {key!r} must have step 1 for contiguous spans"
            )
        if start >= stop:
            raise IndexError(
                f"GridSpec {axis_name} slice {key!r} produces an empty span"
            )
        return slice(start, stop)
    raise TypeError(
        f"GridSpec {axis_name} index must be int or slice, got {type(key).__name__}"
    )


class SubplotSpec:
    """Specifies the row/column span of a subplot within a `GridSpec`."""

    def __init__(
        self,
        gridspec: GridSpec,
        row_slice: slice | int,
        col_slice: slice | int,
    ) -> None:
        if not isinstance(gridspec, GridSpec):
            raise TypeError(
                f"gridspec must be a GridSpec, got {type(gridspec).__name__}"
            )
        self._gridspec = gridspec
        self._row_slice = _normalize_axis_index(row_slice, gridspec.nrows, "row")
        self._col_slice = _normalize_axis_index(col_slice, gridspec.ncols, "col")

    @property
    def gridspec(self) -> GridSpec:
        return self._gridspec

    @property
    def row_slice(self) -> slice:
        return self._row_slice

    @property
    def col_slice(self) -> slice:
        return self._col_slice

    @property
    def rowspan(self) -> range:
        return range(self._row_slice.start, self._row_slice.stop)

    @property
    def colspan(self) -> range:
        return range(self._col_slice.start, self._col_slice.stop)

    @property
    def num1(self) -> int:
        return self._row_slice.start * self._gridspec.ncols + self._col_slice.start

    @property
    def num2(self) -> int:
        return (self._row_slice.stop - 1) * self._gridspec.ncols + (
            self._col_slice.stop - 1
        )

    def get_gridspec(self) -> GridSpec:
        """Return the parent `GridSpec`."""
        return self._gridspec

    def get_geometry(self) -> tuple[int, int, int, int]:
        """Return `(nrows, ncols, num1, num2)` for Matplotlib compatibility."""
        return (self._gridspec.nrows, self._gridspec.ncols, self.num1, self.num2)

    def get_rows_columns(self) -> tuple[int, int, int, int, int, int]:
        """Return `(nrows, ncols, row_start, row_stop_inclusive, col_start, col_stop_inclusive)`."""
        return (
            self._gridspec.nrows,
            self._gridspec.ncols,
            self._row_slice.start,
            self._row_slice.stop - 1,
            self._col_slice.start,
            self._col_slice.stop - 1,
        )

    def to_grid_span(self) -> tuple[int, int, int, int]:
        """Return `(row_start, row_end, col_start, col_end)` with exclusive end indices."""
        return (
            int(self._row_slice.start),
            int(self._row_slice.stop),
            int(self._col_slice.start),
            int(self._col_slice.stop),
        )

    def is_first_row(self) -> bool:
        return self._row_slice.start == 0

    def is_last_row(self) -> bool:
        return self._row_slice.stop == self._gridspec.nrows

    def is_first_col(self) -> bool:
        return self._col_slice.start == 0

    def is_last_col(self) -> bool:
        return self._col_slice.stop == self._gridspec.ncols

    def get_topmost_subplotspec(self) -> SubplotSpec:
        """Return the topmost ancestor `SubplotSpec` if nested via `subgridspec()`."""
        parent = getattr(self._gridspec, "_parent_subplotspec", None)
        if parent is None:
            return self
        return parent.get_topmost_subplotspec()

    def resolve_nested_fraction(self) -> tuple[float, float, float, float]:
        """Compute normalized `(left, bottom, width, height)` inside the topmost root `GridSpec`.

        Walks `_parent_subplotspec` recursively while respecting `width_ratios` and `height_ratios`
        at every nesting level (with row 0 at the top and row `nrows - 1` at the bottom).
        """
        w_ratios = self._gridspec.width_ratios
        h_ratios = self._gridspec.height_ratios
        w_tot = float(sum(w_ratios))
        h_tot = float(sum(h_ratios))

        c0, c1 = int(self._col_slice.start), int(self._col_slice.stop)
        r0, r1 = int(self._row_slice.start), int(self._row_slice.stop)

        local_left = float(sum(w_ratios[:c0])) / w_tot
        local_width = float(sum(w_ratios[c0:c1])) / w_tot
        local_bottom = float(sum(h_ratios[r1:])) / h_tot
        local_height = float(sum(h_ratios[r0:r1])) / h_tot

        parent = getattr(self._gridspec, "_parent_subplotspec", None)
        if parent is None:
            return (local_left, local_bottom, local_width, local_height)

        p_left, p_bottom, p_width, p_height = parent.resolve_nested_fraction()
        return (
            p_left + local_left * p_width,
            p_bottom + local_bottom * p_height,
            local_width * p_width,
            local_height * p_height,
        )

    def subgridspec(self, nrows: int, ncols: int, **kwargs: Any) -> GridSpec:
        """Create a nested `GridSpec` inside this `SubplotSpec`."""
        sub = GridSpec(nrows, ncols, **kwargs)
        sub._parent_subplotspec = self
        return sub

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SubplotSpec):
            return NotImplemented
        return (
            self._gridspec == other._gridspec
            and self._row_slice == other._row_slice
            and self._col_slice == other._col_slice
        )

    def __repr__(self) -> str:
        r0, r1, c0, c1 = self.to_grid_span()
        return (
            f"SubplotSpec(gridspec={self._gridspec!r}, rows={r0}:{r1}, cols={c0}:{c1})"
        )


class GridSpec:
    """UltraPlot-compatible grid specification with ratios, spacing, and slice indexing."""

    def __init__(
        self,
        nrows: int = 1,
        ncols: int = 1,
        *,
        width_ratios: Sequence[float] | None = None,
        wratios: Sequence[float] | None = None,
        height_ratios: Sequence[float] | None = None,
        hratios: Sequence[float] | None = None,
        wspace: Any = None,
        hspace: Any = None,
        space: Any = None,
        left: Any = None,
        right: Any = None,
        top: Any = None,
        bottom: Any = None,
    ) -> None:
        nr = int(nrows)
        nc = int(ncols)
        if nr < 1 or nc < 1:
            raise ValueError(
                f"GridSpec nrows and ncols must be >= 1, got ({nrows}, {ncols})"
            )
        self._nrows = nr
        self._ncols = nc

        if width_ratios is not None and wratios is not None:
            raise ValueError("Cannot specify both width_ratios and wratios")
        if height_ratios is not None and hratios is not None:
            raise ValueError("Cannot specify both height_ratios and hratios")

        self._width_ratios = _normalize_ratios(
            width_ratios if width_ratios is not None else wratios, nc, "width_ratios"
        )
        self._height_ratios = _normalize_ratios(
            height_ratios if height_ratios is not None else hratios, nr, "height_ratios"
        )
        self._wspace = wspace if wspace is not None else space
        self._hspace = hspace if hspace is not None else space
        self._left = left
        self._right = right
        self._top = top
        self._bottom = bottom
        self._parent_subplotspec: SubplotSpec | None = None

    @property
    def nrows(self) -> int:
        return self._nrows

    @property
    def ncols(self) -> int:
        return self._ncols

    @property
    def wratios(self) -> list[float]:
        return list(self._width_ratios)

    @property
    def width_ratios(self) -> list[float]:
        return list(self._width_ratios)

    @property
    def hratios(self) -> list[float]:
        return list(self._height_ratios)

    @property
    def height_ratios(self) -> list[float]:
        return list(self._height_ratios)

    @property
    def wspace(self) -> Any:
        return self._wspace

    @property
    def hspace(self) -> Any:
        return self._hspace

    @property
    def left(self) -> Any:
        return self._left

    @property
    def right(self) -> Any:
        return self._right

    @property
    def top(self) -> Any:
        return self._top

    @property
    def bottom(self) -> Any:
        return self._bottom

    def get_geometry(self) -> tuple[int, int]:
        """Return `(nrows, ncols)`."""
        return (self._nrows, self._ncols)

    def get_width_ratios(self) -> list[float]:
        """Return a copy of the column width ratios."""
        return list(self._width_ratios)

    def get_height_ratios(self) -> list[float]:
        """Return a copy of the row height ratios."""
        return list(self._height_ratios)

    def set_width_ratios(self, width_ratios: Sequence[float] | None) -> None:
        """Update the column width ratios."""
        self._width_ratios = _normalize_ratios(
            width_ratios, self._ncols, "width_ratios"
        )

    def set_height_ratios(self, height_ratios: Sequence[float] | None) -> None:
        """Update the row height ratios."""
        self._height_ratios = _normalize_ratios(
            height_ratios, self._nrows, "height_ratios"
        )

    def subgridspec(self, nrows: int, ncols: int, **kwargs: Any) -> GridSpec:
        """Create a sub-grid specification, defaulting to this GridSpec's spacing if unset."""
        sub_kw = dict(kwargs)
        if (
            "wspace" not in sub_kw
            and "space" not in sub_kw
            and self._wspace is not None
        ):
            sub_kw["wspace"] = self._wspace
        if (
            "hspace" not in sub_kw
            and "space" not in sub_kw
            and self._hspace is not None
        ):
            sub_kw["hspace"] = self._hspace
        sub = GridSpec(nrows, ncols, **sub_kw)
        sub._parent_subplotspec = self._parent_subplotspec
        return sub

    def copy(self, **kwargs: Any) -> GridSpec:
        """Return an independent copy of this `GridSpec`, optionally applying overrides."""
        cloned = GridSpec(
            self._nrows,
            self._ncols,
            width_ratios=self._width_ratios,
            height_ratios=self._height_ratios,
            wspace=self._wspace,
            hspace=self._hspace,
            left=self._left,
            right=self._right,
            top=self._top,
            bottom=self._bottom,
        )
        cloned._parent_subplotspec = self._parent_subplotspec
        if kwargs:
            cloned.update(**kwargs)
        return cloned

    def update(self, **kwargs: Any) -> None:
        """Update grid ratios, spacing, or margin parameters in place."""
        if "width_ratios" in kwargs and "wratios" in kwargs:
            raise ValueError("Cannot specify both width_ratios and wratios")
        if "height_ratios" in kwargs and "hratios" in kwargs:
            raise ValueError("Cannot specify both height_ratios and hratios")

        allowed = {
            "width_ratios",
            "wratios",
            "height_ratios",
            "hratios",
            "wspace",
            "hspace",
            "space",
            "left",
            "right",
            "top",
            "bottom",
        }
        unknown = set(kwargs) - allowed
        if unknown:
            raise TypeError(
                f"Unexpected GridSpec.update() keyword(s): {sorted(unknown)}"
            )

        if "width_ratios" in kwargs:
            self.set_width_ratios(kwargs["width_ratios"])
        elif "wratios" in kwargs:
            self.set_width_ratios(kwargs["wratios"])

        if "height_ratios" in kwargs:
            self.set_height_ratios(kwargs["height_ratios"])
        elif "hratios" in kwargs:
            self.set_height_ratios(kwargs["hratios"])

        if "space" in kwargs:
            sp = kwargs["space"]
            if "wspace" not in kwargs:
                self._wspace = sp
            if "hspace" not in kwargs:
                self._hspace = sp
        if "wspace" in kwargs:
            self._wspace = kwargs["wspace"]
        if "hspace" in kwargs:
            self._hspace = kwargs["hspace"]
        if "left" in kwargs:
            self._left = kwargs["left"]
        if "right" in kwargs:
            self._right = kwargs["right"]
        if "top" in kwargs:
            self._top = kwargs["top"]
        if "bottom" in kwargs:
            self._bottom = kwargs["bottom"]

    def to_subplots_kwargs(self) -> dict[str, Any]:
        """Return keyword arguments suitable for `plotato.subplots(...)`."""
        out: dict[str, Any] = {
            "nrows": self._nrows,
            "ncols": self._ncols,
            "width_ratios": list(self._width_ratios),
            "height_ratios": list(self._height_ratios),
        }
        if self._wspace is not None:
            out["wspace"] = self._wspace
        if self._hspace is not None:
            out["hspace"] = self._hspace
        if self._left is not None:
            out["left"] = self._left
        if self._right is not None:
            out["right"] = self._right
        if self._top is not None:
            out["top"] = self._top
        if self._bottom is not None:
            out["bottom"] = self._bottom
        return out

    def __len__(self) -> int:
        return self._nrows * self._ncols

    def __iter__(self) -> Iterator[SubplotSpec]:
        for r in range(self._nrows):
            for c in range(self._ncols):
                yield SubplotSpec(self, slice(r, r + 1), slice(c, c + 1))

    def __getitem__(self, key: Any) -> SubplotSpec:
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError(
                    f"GridSpec expects 1D flat index or 2D (row, col) index, got {len(key)}D tuple"
                )
            row_sl = _normalize_axis_index(key[0], self._nrows, "row")
            col_sl = _normalize_axis_index(key[1], self._ncols, "col")
            return SubplotSpec(self, row_sl, col_sl)

        total = self._nrows * self._ncols
        if isinstance(key, (int, np.integer)):
            idx = int(key)
            if idx < 0:
                idx += total
            if idx < 0 or idx >= total:
                raise IndexError(
                    f"Flat GridSpec index {key} out of range for ({self._nrows}, {self._ncols}) grid"
                )
            row_i, col_i = divmod(idx, self._ncols)
            return SubplotSpec(self, slice(row_i, row_i + 1), slice(col_i, col_i + 1))

        if isinstance(key, slice):
            start, stop, step = key.indices(total)
            if step != 1:
                raise IndexError(f"Flat GridSpec slice {key!r} must have step 1")
            if start >= stop:
                raise IndexError(f"Flat GridSpec slice {key!r} produces an empty span")
            coords = [divmod(i, self._ncols) for i in range(start, stop)]
            r0 = min(r for r, _ in coords)
            r1 = max(r for r, _ in coords) + 1
            c0 = min(c for _, c in coords)
            c1 = max(c for _, c in coords) + 1
            return SubplotSpec(self, slice(r0, r1), slice(c0, c1))

        raise TypeError(f"Unsupported GridSpec index type: {type(key).__name__}")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, GridSpec):
            return NotImplemented
        return (
            self._nrows == other._nrows
            and self._ncols == other._ncols
            and self._width_ratios == other._width_ratios
            and self._height_ratios == other._height_ratios
            and self._wspace == other._wspace
            and self._hspace == other._hspace
            and self._left == other._left
            and self._right == other._right
            and self._top == other._top
            and self._bottom == other._bottom
        )

    def __repr__(self) -> str:
        return (
            f"GridSpec({self._nrows}, {self._ncols}, "
            f"width_ratios={self._width_ratios!r}, height_ratios={self._height_ratios!r})"
        )


__all__ = ["GridSpec", "SubplotSpec"]
