"""Shared TypedDicts, type aliases, and coercion helpers for Circos and cytometry plots."""

from __future__ import annotations

from typing import Literal, TypedDict
from .._typing import ColorLike, ColorSequence, DataContainer, DataKeyOrArray

import numpy as np
from numpy.typing import NDArray

from ._common import coerce_1d_float64, normalize_color_str

CircosTrackKind = Literal["scatter", "bar", "line"]
CytometryPlotMode = Literal["scatter", "hexbin", "overlay_only"]


class LogicleParams(TypedDict, total=False):
    """Parameters for the Parks / Moore / Roederer Logicle biexponential transform.

    Attributes
    ----------
    t : float
        Top-of-scale fluorescence data value (default typically ``262144.0``).
    m : float
        Total asymptotic display width in decades (default typically ``4.5``).
    w : float
        Width of the quasi-linear region around zero in decades (default ``0.5``).
    a : float
        Additional negative decades displayed below zero (default ``0.0``).

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(4)
    >>> x = rng.normal(2500.0, 900.0, size=200)
    >>> y = rng.normal(1800.0, 750.0, size=200)
    >>> poly = [(800.0, 600.0), (4200.0, 600.0), (4200.0, 3400.0), (800.0, 3400.0)]
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.cytometry_gate(
    ...     ax, x, y, poly, logicle={"t": 262144.0, "m": 4.5, "w": 0.5, "a": 0.0}, transform_gate_vertices=True
    ... )
    >>> assert res["total_events"] == 200
    """

    t: float
    m: float
    w: float
    a: float


class CircosArcLayout(TypedDict):
    """Computed angular span for one chromosome sector in a Circos plot.

    Attributes
    ----------
    chrom_idx : int
        Zero-based chromosome index in the normalized input sequence.
    name : str
        Display label of the chromosome or genomic sector.
    length : float
        Genomic length of the sector in base pairs or arbitrary units.
    theta_start : float
        Starting polar angle of the sector arc in radians.
    theta_end : float
        Ending polar angle of the sector arc in radians.

    Examples
    --------
    >>> import plotato as plt
    >>> chroms = [("chr1", 249.0), ("chr2", 243.0), ("chr3", 198.0)]
    >>> fig, ax = plt.subplots(figsize=(5.0, 5.0))
    >>> layout = plt.bio.circos(ax, chroms)
    >>> assert len(layout["arcs"]) == 3 and layout["arcs"][0]["name"] == "chr1"
    """

    chrom_idx: int
    name: str
    length: float
    theta_start: float
    theta_end: float


class CircosLayout(TypedDict):
    """Layout summary dictionary returned by :func:`circos`.

    Attributes
    ----------
    arcs : list of CircosArcLayout
        Per-chromosome angular span metadata in rendering order.
    ribbon_count : int
        Total number of synteny/translocation Bezier ribbons rendered.
    track_point_count : int
        Total number of track data points rendered across all concentric rings.

    Examples
    --------
    >>> import plotato as plt
    >>> chroms = [("chr1", 249.0), ("chr2", 243.0), ("chr3", 198.0)]
    >>> ribbons = [("chr1", 40.0, 80.0, "chr3", 60.0, 105.0)]
    >>> fig, ax = plt.subplots(figsize=(5.0, 5.0))
    >>> layout = plt.bio.circos(ax, chroms, ribbons=ribbons)
    >>> assert layout["ribbon_count"] == 1 and len(layout["arcs"]) == 3
    """

    arcs: list[CircosArcLayout]
    ribbon_count: int
    track_point_count: int


class CytometryGateResult(TypedDict):
    """Summary statistics and boolean membership mask returned by :func:`cytometry_gate`.

    Attributes
    ----------
    total_events : int
        Total count of finite flow-cytometry events evaluated.
    gated_events : int
        Number of events falling inside the polygon gate.
    gated_pct : float
        Percentage of total events captured inside the gate (``100 * gated / total``).
    centroid : tuple of (float, float)
        Geometric ``(x, y)`` centroid of the gate polygon in display coordinates.
    inside_mask : ndarray of bool
        Boolean array of length ``N`` indicating whether each event lies inside the gate.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(6)
    >>> fsc = rng.normal(420.0, 65.0, size=300)
    >>> ssc = rng.normal(180.0, 40.0, size=300)
    >>> gate = [(300.0, 90.0), (560.0, 90.0), (560.0, 270.0), (300.0, 270.0)]
    >>> fig, ax = plt.subplots()
    >>> res = plt.bio.cytometry_gate(ax, fsc, ssc, gate, label="Lymphocytes")
    >>> assert res["total_events"] == 300 and res["inside_mask"].shape == (300,)
    """

    total_events: int
    gated_events: int
    gated_pct: float
    centroid: tuple[float, float]
    inside_mask: NDArray[np.bool_]


def _norm_color(color: ColorLike | ColorSequence | None) -> str | None:
    return normalize_color_str(color, strip_empty=True)


def _norm_float_1d(
    values: DataKeyOrArray, *, data: DataContainer | None = None, name: str = "values"
) -> NDArray[np.float64]:
    return coerce_1d_float64(
        values, data=data, name=name, allow_scalar=True, ravel_nd=True
    )
