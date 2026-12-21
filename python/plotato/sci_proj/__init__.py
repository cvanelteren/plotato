"""Scientific projections and specialized coordinate systems for Plotato.

Re-exports broken-axis layouts, Wulff/Schmidt stereonets and cubic IPF
triangles, Smith impedance charts, Skew-T log-P diagrams, Poincare hyperbolic
disks, and 4-component quaternary tetrahedral diagrams.
"""

from __future__ import annotations

from .broken_axis import (
    AxisSegment,
    BrokenAxes,
    broken_axes,
)
from .poincare import (
    HyperbolicTilingSpec,
    poincare_geodesics,
    poincare_grid,
    poincare_nodes,
)
from .quaternary import (
    barycentric4_to_3d,
    project_quaternary,
    quaternary_frame,
    quaternary_line,
    quaternary_scatter,
)
from .skewt import (
    SkewTSoundingSummary,
    inv_skew_x,
    skew_x,
    skewt_grid,
    skewt_sounding,
)
from .smith import (
    DEFAULT_REACTANCE_ARCS,
    DEFAULT_RESISTANCE_CIRCLES,
    gamma_to_z,
    smith_grid,
    smith_impedance,
    vswr_from_gamma,
    y_to_gamma,
    z_to_gamma,
)
from .stereonet import (
    ColorLike,
    StereonetKind,
    ipf_triangle,
    stereonet_grid,
    stereonet_planes,
    stereonet_poles,
    stereonet_small_circle,
)

__all__ = [
    # Broken axes
    "AxisSegment",
    "BrokenAxes",
    "broken_axes",
    # Poincare hyperbolic disk
    "HyperbolicTilingSpec",
    "poincare_geodesics",
    "poincare_grid",
    "poincare_nodes",
    # Quaternary tetrahedron
    "barycentric4_to_3d",
    "project_quaternary",
    "quaternary_frame",
    "quaternary_line",
    "quaternary_scatter",
    # Skew-T log-P
    "SkewTSoundingSummary",
    "inv_skew_x",
    "skew_x",
    "skewt_grid",
    "skewt_sounding",
    # Smith chart
    "DEFAULT_REACTANCE_ARCS",
    "DEFAULT_RESISTANCE_CIRCLES",
    "gamma_to_z",
    "smith_grid",
    "smith_impedance",
    "vswr_from_gamma",
    "y_to_gamma",
    "z_to_gamma",
    # Stereonet & IPF triangle
    "ColorLike",
    "StereonetKind",
    "ipf_triangle",
    "stereonet_grid",
    "stereonet_planes",
    "stereonet_poles",
    "stereonet_small_circle",
]
