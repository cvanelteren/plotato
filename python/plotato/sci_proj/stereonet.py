"""Lower-hemisphere stereonets and cubic inverse pole figure (IPF) triangles.

Wraps Plotato's native Rust ``sci_proj::stereonet`` primitives exposed on
``FigureHandle`` with a NumPy-, Pandas-, and Polars-friendly Python API.
"""

from __future__ import annotations

from ._stereonet_planes import (
    ColorLike,
    StereonetKind,
    stereonet_grid,
    stereonet_planes,
)
from ._stereonet_poles import (
    ipf_triangle,
    stereonet_poles,
    stereonet_small_circle,
)

__all__ = [
    "ColorLike",
    "StereonetKind",
    "ipf_triangle",
    "stereonet_grid",
    "stereonet_planes",
    "stereonet_poles",
    "stereonet_small_circle",
]
