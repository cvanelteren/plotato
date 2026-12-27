"""Phylogenetic tree rendering and tip-alignment utilities for Plotato.

Provides a typed Python interface over Plotato's pure-Rust Newick parser and
phylogenetic layout engine (`parse_newick_py` and `FigureHandle.add_phylo_tree`).
"""

from __future__ import annotations

from ._phylogeny_align import align_tip_matrix, align_tip_values
from ._phylogeny_tree import (
    CladeHighlightDict,
    CladeHighlightItem,
    PhyloLayout,
    PhyloNodeDict,
    PhyloTreeDict,
    parse_newick,
    phylo_tree,
)

__all__ = [
    "CladeHighlightDict",
    "CladeHighlightItem",
    "PhyloLayout",
    "PhyloNodeDict",
    "PhyloTreeDict",
    "align_tip_matrix",
    "align_tip_values",
    "parse_newick",
    "phylo_tree",
]
