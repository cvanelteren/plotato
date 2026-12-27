"""Reaction coordinate and potential energy surface (PES) diagrams for Plotato.

Data-aware Python wrapper around Plotato's native Rust ``add_energy_diagram``
primitive so all backends render identical publication-grade profiles.
"""

from __future__ import annotations

from ._energy_diagram import energy_diagram
from ._energy_normalize import (
    ConnectorStyle,
    EnergyBracket,
    EnergyPathway,
    EnergyState,
)

__all__ = [
    "ConnectorStyle",
    "EnergyBracket",
    "EnergyPathway",
    "EnergyState",
    "energy_diagram",
]
