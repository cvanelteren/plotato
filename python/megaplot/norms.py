"""Color normalization classes for MegaPlot."""

from __future__ import annotations

from collections.abc import Sequence


class LogNorm:
    """Logarithmic color normalization mapping positive values to `[0, 1]`."""

    kind: str = "log"

    def __init__(self, vmin: float | None = None, vmax: float | None = None) -> None:
        self.kind = "log"
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None

    def __repr__(self) -> str:
        return f"LogNorm(vmin={self.vmin!r}, vmax={self.vmax!r})"


class TwoSlopeNorm:
    """Diverging two-slope color normalization centered at `vcenter`."""

    kind: str = "twoslope"

    def __init__(
        self,
        vcenter: float = 0.0,
        vmin: float | None = None,
        vmax: float | None = None,
    ) -> None:
        self.kind = "twoslope"
        self.vcenter = float(vcenter)
        self.vmin = float(vmin) if vmin is not None else None
        self.vmax = float(vmax) if vmax is not None else None

    def __repr__(self) -> str:
        return (
            f"TwoSlopeNorm(vcenter={self.vcenter!r}, "
            f"vmin={self.vmin!r}, vmax={self.vmax!r})"
        )


class BoundaryNorm:
    """Discrete interval color normalization over monotonic `boundaries`."""

    kind: str = "boundary"

    def __init__(
        self,
        boundaries: Sequence[float],
        ncolors: int | None = None,
    ) -> None:
        self.kind = "boundary"
        self.boundaries = [float(b) for b in boundaries]
        if len(self.boundaries) < 2:
            raise ValueError("BoundaryNorm requires at least 2 boundary values")
        self.ncolors = int(ncolors) if ncolors is not None else None

    @property
    def vmin(self) -> float:
        return self.boundaries[0]

    @property
    def vmax(self) -> float:
        return self.boundaries[-1]

    def __repr__(self) -> str:
        return f"BoundaryNorm(boundaries={self.boundaries!r})"
