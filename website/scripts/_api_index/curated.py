"""Curated runnable examples for flagship symbols, merged in their original order."""

from __future__ import annotations

from typing import Any

from .curated_core import CURATED_CORE
from .curated_dynamics import CURATED_DYNAMICS
from .curated_geo import CURATED_GEO
from .curated_types import CURATED_TYPES

# Curated runnable examples for flagship symbols (NetworkX-style copyable tutorials)
CURATED_EXAMPLES: dict[str, dict[str, Any]] = {
    **CURATED_CORE,
    **CURATED_DYNAMICS,
    **CURATED_GEO,
    **CURATED_TYPES,
}
