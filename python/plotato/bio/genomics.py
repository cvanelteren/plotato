"""Genomics and omics visualization helpers for Plotato.

Provides NumPy-, Pandas-, and Polars-friendly Python wrappers over the
pure-Rust genomics primitives in ``plotato._plotato`` and ``FigureHandle``:
:func:`manhattan`, :func:`miami`, :func:`dotplot`, :func:`upset`,
:func:`gene_track`, and :func:`seqlogo`.
"""

from __future__ import annotations

from ._genomics_common import UpSetIntersection, UpSetResult
from ._genomics_dotplot import dotplot
from ._genomics_manhattan import manhattan, miami
from ._genomics_tracks import gene_track, seqlogo
from ._genomics_upset import upset

__all__ = [
    "UpSetIntersection",
    "UpSetResult",
    "dotplot",
    "gene_track",
    "manhattan",
    "miami",
    "seqlogo",
    "upset",
]
