"""Property accessors, composition operators, and canvas helpers for Plotato Figure."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast


from ._figure_grid import AxesGrid


from .axes import (
    Axes,
    _Affine2D,
)

if TYPE_CHECKING:
    pass
from ._figure_core_proxies import _FigureCanvas

if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureCoreInitMixin(_MixinBase):
    """Property accessors, composition operators, and canvas helpers for Plotato Figure."""

    @property
    def dpi(self) -> float:
        """Figure resolution in dots per inch (Matplotlib compatibility)."""
        return float(self._dpi)

    @dpi.setter
    def dpi(self, value: float) -> None:
        self._dpi = float(value)
        self._handle.set_dpi(self._dpi)

    @property
    def text_mode(self) -> str:
        """Active text interpretation mode (``"mathtext"``, ``"typst"``, or ``"plain"``)."""
        return str(self._handle.get_text_mode())

    @text_mode.setter
    def text_mode(self, mode: str) -> None:
        self.set_text_mode(mode)

    def set_text_mode(self, mode: str) -> Figure:
        """Set text interpretation mode for all text rendered on this figure.

        Parameters
        ----------
        mode : {'mathtext', 'typst', 'plain'}
            Text parser mode: Plotato native LaTeX-like ``"mathtext"``, native
            ``"typst"`` markup, or literal ``"plain"`` strings.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if not isinstance(mode, str):
            raise ValueError(
                f"Invalid text_mode {mode!r}; expected 'mathtext', 'typst', or 'plain'"
            )
        self._handle.set_text_mode(mode)
        self._text_mode_explicit = True
        self._figure_defaults["text_mode"] = self._handle.get_text_mode()
        return cast("Figure", self)

    @property
    def typst_preamble(self) -> str | None:
        """Optional Typst preamble emitted after ``#set page(...)`` and ``#set text(...)``."""
        return self._handle.get_typst_preamble()

    @typst_preamble.setter
    def typst_preamble(self, preamble: str | None) -> None:
        self.set_typst_preamble(preamble)

    def set_typst_preamble(self, preamble: str | None) -> Figure:
        """Set or clear the Typst preamble injected into Typst exports.

        Parameters
        ----------
        preamble : str or None
            Typst macro/package definitions inserted into standalone Typst exports,
            or ``None`` to clear any custom preamble.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if preamble is not None and not isinstance(preamble, str):
            raise ValueError(
                f"Invalid typst_preamble {preamble!r}; expected str or None"
            )
        self._handle.set_typst_preamble(preamble)
        self._typst_preamble_explicit = True
        cur_pre = self._handle.get_typst_preamble()
        if cur_pre is None:
            self._figure_defaults.pop("typst_preamble", None)
        else:
            self._figure_defaults["typst_preamble"] = cur_pre
        return cast("Figure", self)

    @property
    def dpi_scale_trans(self) -> _Affine2D:
        """Inches-to-pixels scale transform for Matplotlib/Seaborn compatibility."""
        return _Affine2D().scale(float(self._dpi))

    def __repr__(self) -> str:
        return f"Figure(grid=({self._nrows}, {self._ncols}), axes={len(self._axes)})"

    @property
    def axes(self) -> list[Axes]:
        """List of active user-facing :class:`Axes` belonging to this figure."""
        out = [
            a
            for a in self._axes
            if not getattr(a, "_is_internal_backing_canvas", False)
            and not (self._implicit_canvas_hidden and a is self._implicit_canvas_ax)
        ]
        seen = {id(a) for a in out}
        for a in self._added_axes:
            if id(a) not in seen:
                seen.add(id(a))
                out.append(a)
        return out

    def get_axes(self) -> list[Axes]:
        """Return the list of active :class:`Axes` belonging to this figure.

        Returns
        -------
        list of Axes
            Active grid and positioned axes on this figure in creation order.
        """
        return self.axes

    @property
    def subplotgrid(self) -> AxesGrid:
        """Return the figure's `AxesGrid` (`SubplotGrid`)."""
        if self._grid is not None:
            return self._grid
        return AxesGrid(self._axes, 1, len(self._axes), figure=cast("Figure", self))

    @property
    def canvas(self) -> _FigureCanvas:
        """Return the lightweight canvas proxy for Matplotlib/UltraPlot compatibility."""
        return self._canvas
