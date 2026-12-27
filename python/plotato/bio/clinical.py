"""Clinical oncology and structural biology plotting wrappers for Plotato.

Provides typed NumPy-, pandas-, and Polars-friendly wrappers around Plotato's
pure-Rust primitives (`add_waterfall`, `add_swimmer`, `add_oncoprint`,
`add_ramachandran`): :func:`waterfall`, :func:`swimmer`, :func:`oncoprint`,
and :func:`ramachandran`.
"""

from __future__ import annotations

from ._clinical_common import (
    OncoPrintResult,
    RamachandranClass,
    RamachandranResult,
    RecistCode,
    SwimmerEventDict,
    SwimmerPatientDict,
    SwimmerResult,
    WaterfallResult,
)
from ._clinical_oncoprint import oncoprint, ramachandran
from ._clinical_swimmer import swimmer
from ._clinical_waterfall import waterfall

__all__ = [
    "OncoPrintResult",
    "RamachandranClass",
    "RamachandranResult",
    "RecistCode",
    "SwimmerEventDict",
    "SwimmerPatientDict",
    "SwimmerResult",
    "WaterfallResult",
    "oncoprint",
    "ramachandran",
    "swimmer",
    "waterfall",
]
