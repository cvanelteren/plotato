"""3D specialized plot helpers for Plotato (`bar3d`, `quiver3d`, `contour3d`, `voxels`).

Each function takes `ax` as its first argument and renders through Plotato's
native 3D primitives (`ax.plot_trisurf`, `ax.plot3d`) with zero Matplotlib dependency.
"""

from __future__ import annotations

from ._plot3d_surface import (
    _BOX_FACES as _BOX_FACES,
)
from ._plot3d_surface import (
    _LIGHT_DIR as _LIGHT_DIR,
)
from ._plot3d_surface import (
    _append_box as _append_box,
)
from ._plot3d_surface import (
    _is_single_color as _is_single_color,
)
from ._plot3d_surface import (
    _record_or_make_mappable as _record_or_make_mappable,
)
from ._plot3d_surface import (
    _shade_rgba as _shade_rgba,
)
from ._plot3d_surface import (
    bar3d as bar3d,
)
from ._plot3d_surface import (
    quiver3d as quiver3d,
)
from ._plot3d_voxels import (
    _marching_squares as _marching_squares,
)
from ._plot3d_voxels import (
    contour3d as contour3d,
)
from ._plot3d_voxels import (
    voxels as voxels,
)

__all__ = [
    "bar3d",
    "quiver3d",
    "contour3d",
    "voxels",
]
