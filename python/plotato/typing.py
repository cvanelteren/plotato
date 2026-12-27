"""Public static typing aliases for downstream Plotato code and plugins.

Provides lightweight, zero-heavy-import ``TypeAlias`` definitions and
``TypedDict`` keyword maps re-exported from :mod:`plotato._typing`. Importing
this module loads only the Python standard library so downstream packages can
annotate scientific plotting helpers without pulling in NumPy, Pandas, Polars,
xarray, or Pint at import time.

Notes
-----
All array and container aliases (such as :data:`ArrayLike`,
:data:`DataKeyOrArray`, and :data:`DataContainer`) use duck-typed structural
:class:`typing.Protocol` definitions so NumPy arrays, Pandas Series and
DataFrames, xarray DataArrays and Datasets, Pint Quantities, PyArrow Arrays,
Polars Series and DataFrames, and standard Python sequences type-check cleanly
under both Pyright and Mypy.

Examples
--------
>>> import plotato as plt
>>> from plotato.typing import ArrayLike, ColorLike
>>> def plot_trace(
...     ax: plt.Axes,
...     x: ArrayLike,
...     y: ArrayLike,
...     color: ColorLike = "#2563eb",
... ) -> None:
...     ax.plot(x, y, color=color)
"""

from __future__ import annotations

from ._typing import (
    AbcLoc,
    AlphaLike,
    ArrayLike,
    ArrayLike1D,
    ArrayLike2D,
    AxesExtraFormatKwargs,
    AxesFormatKwargs,
    AxisLimit,
    BackendName,
    BasemapName,
    BoundsLike,
    ColorLike,
    ColormapLike,
    ColorSequence,
    CycleLike,
    DashTuple,
    DataContainer,
    DataKeyOrArray,
    ExtendKind,
    FigureFormatKwargs,
    FormatterLike,
    GeoProjectionName,
    GuidePlacement,
    LabelLike,
    LegendLoc,
    LevelsLike,
    LineStyleLike,
    LineStyleName,
    LocatorLike,
    MarkerLike,
    MarkerName,
    NormLike,
    NumericScalar,
    OrientationKind,
    PanelSide,
    ProjectionName,
    RGBAColor,
    RGBColor,
    ScalarValue,
    ScalebarUnits,
    ScaleLike,
    ScaleName,
    SizeLike,
    StabilityKind,
    StepWhere,
    TickDir,
    TitleLoc,
    TransformLike,
    Unpack,
    UpSetMembershipsLike,
    ViolinPlotExtraKwargs,
    ViolinPlotKwargs,
    ViolinSide,
)

__all__ = [
    "AbcLoc",
    "AlphaLike",
    "ArrayLike",
    "ArrayLike1D",
    "ArrayLike2D",
    "AxesExtraFormatKwargs",
    "AxesFormatKwargs",
    "AxisLimit",
    "BackendName",
    "BasemapName",
    "BoundsLike",
    "ColorLike",
    "ColorSequence",
    "ColormapLike",
    "CycleLike",
    "DashTuple",
    "DataContainer",
    "DataKeyOrArray",
    "ExtendKind",
    "FigureFormatKwargs",
    "FormatterLike",
    "GeoProjectionName",
    "GuidePlacement",
    "LabelLike",
    "LegendLoc",
    "LevelsLike",
    "LineStyleLike",
    "LineStyleName",
    "LocatorLike",
    "MarkerLike",
    "MarkerName",
    "NormLike",
    "NumericScalar",
    "OrientationKind",
    "PanelSide",
    "ProjectionName",
    "RGBAColor",
    "RGBColor",
    "ScalarValue",
    "ScaleLike",
    "ScaleName",
    "ScalebarUnits",
    "SizeLike",
    "StabilityKind",
    "StepWhere",
    "TickDir",
    "TitleLoc",
    "TransformLike",
    "Unpack",
    "UpSetMembershipsLike",
    "ViolinPlotExtraKwargs",
    "ViolinPlotKwargs",
    "ViolinSide",
]
