"""4-component quaternary tetrahedral phase and mixture diagram helpers for Plotato.

Wraps Plotato's native Rust quaternary primitives (``add_quaternary_frame``,
``add_quaternary_scatter``, and ``add_quaternary_line``) with pure-NumPy
4-component barycentric projection helpers.
"""

from __future__ import annotations

from ._quaternary_geometry import (
    ArrayLike1D,  # noqa: F401
    ArrayOrColumn,  # noqa: F401
    ColorLike,  # noqa: F401
    barycentric4_to_3d,
    project_quaternary,
    quaternary_frame,
)
from ._quaternary_series import quaternary_line, quaternary_scatter

__all__ = [
    "barycentric4_to_3d",
    "project_quaternary",
    "quaternary_frame",
    "quaternary_line",
    "quaternary_scatter",
]
