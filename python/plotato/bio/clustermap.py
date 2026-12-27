"""Hierarchically clustered heatmaps (clustermaps) for Plotato.

Builds publication-ready clustered heatmaps using Plotato's ``GridSpec`` layout
engine, pure-Rust Lance-Williams hierarchical agglomerative clustering
(``hierarchical_cluster_py`` and ``FigureHandle.add_dendrogram``), and
pixel-aligned row and column annotation color tracks.
"""

from __future__ import annotations

from ._clustermap_api import clustermap
from ._clustermap_data import ClusterGrid, hierarchical_cluster

__all__ = [
    "ClusterGrid",
    "clustermap",
    "hierarchical_cluster",
]
