# AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.

"""Generated typed Python adapter signatures derived from schema/api_ops.json."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

OP_SCHEMA_VERSION: str = '0.3.0'
GENERATED_OPS: tuple[str, ...] = (
    'plot',
    'scatter',
    'bar',
    'heatmap',
    'histogram',
    'curved_quiver',
    'ternary_scatter',
    'card',
)

def plot(ax: Any, x: Sequence[float], y: Sequence[float], *, label: str | None = None, color: str | None = None, linewidth: float | None = None) -> Any:
    """Draw a 1D line series on an axes."""
    return getattr(ax, 'plot')(x, y, label=label, color=color, linewidth=linewidth)

def scatter(ax: Any, x: Sequence[float], y: Sequence[float], *, label: str | None = None, color: str | None = None, size: float | None = None) -> Any:
    """Draw a 2D scatter series on an axes."""
    return getattr(ax, 'scatter')(x, y, label=label, color=color, size=size)

def bar(ax: Any, x: Sequence[float], height: Sequence[float], *, width: float | None = 0.8, label: str | None = None, color: str | None = None) -> Any:
    """Draw vertical bars at x positions with given heights."""
    return getattr(ax, 'bar')(x, height, width=width, label=label, color=color)

def heatmap(ax: Any, values: Sequence[float], nrows: int, ncols: int, *, cmap: str = 'Fire') -> Any:
    """Draw a 2D colormapped matrix heatmap."""
    return getattr(ax, 'heatmap')(values, nrows, ncols, cmap=cmap)

def histogram(ax: Any, values: Sequence[float], *, bins: int = 20, label: str | None = None) -> Any:
    """Compute and draw a 1D histogram in Rust."""
    return getattr(ax, 'histogram')(values, bins=bins, label=label)

def curved_quiver(ax: Any, x: Sequence[float], y: Sequence[float], u: Sequence[float], v: Sequence[float], *, density: float | None = 1.2, color: str | None = None) -> Any:
    """Draw RK4 streamline-integrated curved vector arrows."""
    return getattr(ax, 'curved_quiver')(x, y, u, v, density=density, color=color)

def ternary_scatter(ax: Any, t: Sequence[float], l: Sequence[float], r: Sequence[float], *, color: str | None = None, size: float | None = None) -> Any:
    """Project barycentric (t, l, r) points onto an equilateral ternary simplex and plot as scatter markers."""
    return getattr(ax, 'ternary_scatter')(t, l, r, color=color, size=size)

def card(ax: Any, x: float, y: float, width: float, height: float, *, title: str | None = None, body: str | None = None, accent: str | None = None) -> Any:
    """Draw a rounded callout card with optional shadow, accent bar, title, and wrapped body."""
    return getattr(ax, 'card')(x, y, width, height, title=title, body=body, accent=accent)

