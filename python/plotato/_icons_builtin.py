"""Built-in Apache-2.0 scientific and editorial SVG icon catalog for Plotato.

All icons in this module are original minimal vector artwork authored specifically
for Plotato under the Apache-2.0 license, normalized to a ``24x24`` ``viewBox``
with ``stroke="currentColor"`` and ``fill="none"`` so they tint cleanly with any
color palette and render as true vector paths in SVG and PDF exports.
"""

from __future__ import annotations

_SVG_HEAD = (
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round">'
)
_SVG_TAIL = "</svg>"


def _icon(body: str) -> str:
    return f"{_SVG_HEAD}{body}{_SVG_TAIL}"


BUILTIN_ICONS: dict[str, str] = {
    "sun": _icon(
        '<circle cx="12" cy="12" r="4"/>'
        '<path d="M12 2.5V5 M12 19V21.5 M2.5 12H5 M19 12H21.5 '
        "M5.3 5.3L7.1 7.1 M16.9 16.9L18.7 18.7 M18.7 5.3L16.9 7.1 "
        'M7.1 16.9L5.3 18.7"/>'
    ),
    "moon": _icon('<path d="M20 14.5A8 8 0 1 1 9.5 4a6.4 6.4 0 0 0 10.5 10.5Z"/>'),
    "lightning": _icon(
        '<polygon points="13.5 2 4.5 13.5 11.5 13.5 10.5 22 19.5 10.5 12.5 10.5 13.5 2"/>'
    ),
    "clock": _icon('<circle cx="12" cy="12" r="9"/><path d="M12 7V12L15.5 14"/>'),
    "stopwatch": _icon(
        '<path d="M9.5 2.5H14.5 M12 2.5V5.5 M18.5 7.5L20 6"/>'
        '<circle cx="12" cy="13.5" r="7.5"/>'
        '<path d="M12 13.5L15.5 10.5"/>'
    ),
    "shield": _icon(
        '<path d="M12 2.5L4.5 5.8V11.8C4.5 16.6 7.8 20.1 12 21.5'
        'C16.2 20.1 19.5 16.6 19.5 11.8V5.8L12 2.5Z"/>'
    ),
    "lock": _icon(
        '<rect x="5" y="11" width="14" height="10" rx="2"/>'
        '<path d="M8 11V7.5A4 4 0 0 1 16 7.5V11"/>'
        '<circle cx="12" cy="16" r="1.1" fill="currentColor" stroke="none"/>'
    ),
    "network": _icon(
        '<circle cx="12" cy="12" r="2.2"/>'
        '<circle cx="5" cy="6" r="2"/>'
        '<circle cx="19" cy="6" r="2"/>'
        '<circle cx="5" cy="18" r="2"/>'
        '<circle cx="19" cy="18" r="2"/>'
        '<path d="M6.7 7.4L10.2 10.5 M17.3 7.4L13.8 10.5 '
        'M6.7 16.6L10.2 13.5 M17.3 16.6L13.8 13.5"/>'
    ),
    "nodes": _icon(
        '<circle cx="12" cy="5" r="2.3"/>'
        '<circle cx="5.5" cy="18" r="2.3"/>'
        '<circle cx="18.5" cy="18" r="2.3"/>'
        '<path d="M10.9 7.1L6.6 15.9 M13.1 7.1L17.4 15.9 M7.8 18H16.2"/>'
    ),
    "wind_turbine": _icon(
        '<circle cx="12" cy="10" r="1.6"/>'
        '<path d="M12 11.6V21.5 M8.5 21.5H15.5 '
        "M12 8.4L11.2 2.8C11.1 2.2 12.9 2.2 12.8 2.8L12 8.4 "
        "M13.4 10.8L19.4 13.6C20 13.9 19.1 15.4 18.5 15L13.4 10.8 "
        'M10.6 10.8L4.6 13.6C4 13.9 4.9 15.4 5.5 15L10.6 10.8"/>'
    ),
    "factory": _icon(
        '<path d="M3 20.5V10.5L8.5 14V10.5L14 14V9.5H21V20.5H3Z"/>'
        '<path d="M16.5 9.5V4H19.5V9.5"/>'
        '<path d="M6.5 17H8.5 M11 17H13 M16.5 17H18.5"/>'
    ),
    "leaf": _icon(
        '<path d="M5 19C5 10.5 10.5 4.5 19.5 4.5C19.5 13.5 13.5 19 5 19Z"/>'
        '<path d="M4.5 19.5L14.5 9.5"/>'
    ),
    "droplet": _icon(
        '<path d="M12 2.8C12 2.8 5.5 10.2 5.5 14.5A6.5 6.5 0 0 0 18.5 14.5'
        'C18.5 10.2 12 2.8 12 2.8Z"/>'
    ),
    "flame": _icon(
        '<path d="M12 2.5C14.8 6.2 18.2 9.4 18.2 14A6.2 6.2 0 0 1 5.8 14'
        "C5.8 10.8 7.5 8.2 9.2 6.4C9.1 8.4 10.2 9.6 11.4 9.8"
        'C11 7.2 11.3 4.8 12 2.5Z"/>'
        '<path d="M12 13C13.4 14.5 14.2 15.8 14.2 17A2.2 2.2 0 0 1 9.8 17'
        'C9.8 15.8 10.6 14.5 12 13Z"/>'
    ),
    "thermometer": _icon(
        '<path d="M14.5 14.2V5A2.5 2.5 0 0 0 9.5 5V14.2A4 4 0 1 0 14.5 14.2Z"/>'
        '<circle cx="12" cy="17.3" r="1.4" fill="currentColor" stroke="none"/>'
        '<path d="M12 15.9V9.5"/>'
    ),
    "flask": _icon(
        '<path d="M9 3H15 M10 3V8.5L4.8 18.2A2 2 0 0 0 6.5 21H17.5'
        'A2 2 0 0 0 19.2 18.2L14 8.5V3"/>'
        '<path d="M7.2 15.5H16.8"/>'
    ),
    "dna": _icon(
        '<path d="M7 3C7 7.5 17 8.5 17 12C17 15.5 7 16.5 7 21"/>'
        '<path d="M17 3C17 7.5 7 8.5 7 12C7 15.5 17 16.5 17 21"/>'
        '<path d="M8.4 5.5H15.6 M9.5 9H14.5 M9.5 15H14.5 M8.4 18.5H15.6"/>'
    ),
    "brain": _icon(
        '<path d="M12 4.5V19.5"/>'
        '<path d="M12 5.5C9.8 4 6.5 5.2 6.5 8C4.8 8.6 4.5 11.4 6 12.6'
        'C4.8 14.2 5.6 17 7.8 17.4C8.4 19.2 10.6 19.8 12 18.8"/>'
        '<path d="M12 5.5C14.2 4 17.5 5.2 17.5 8C19.2 8.6 19.5 11.4 18 12.6'
        'C19.2 14.2 18.4 17 16.2 17.4C15.6 19.2 13.4 19.8 12 18.8"/>'
    ),
    "cell": _icon(
        '<ellipse cx="12" cy="12" rx="9" ry="7.2"/>'
        '<circle cx="11" cy="11.5" r="2.8"/>'
        '<circle cx="16.5" cy="13.5" r="1.0" fill="currentColor" stroke="none"/>'
        '<circle cx="7.2" cy="14.2" r="0.9" fill="currentColor" stroke="none"/>'
    ),
    "heart": _icon(
        '<path d="M12 20.4C12 20.4 4 15.2 4 9.2A4.4 4.4 0 0 1 12 6.7'
        'A4.4 4.4 0 0 1 20 9.2C20 15.2 12 20.4 12 20.4Z"/>'
    ),
    "globe": _icon(
        '<circle cx="12" cy="12" r="9"/>'
        '<ellipse cx="12" cy="12" rx="4.2" ry="9"/>'
        '<path d="M3 12H21 M4.5 7.5H19.5 M4.5 16.5H19.5"/>'
    ),
    "cpu": _icon(
        '<rect x="6.5" y="6.5" width="11" height="11" rx="1.5"/>'
        '<rect x="9.5" y="9.5" width="5" height="5" rx="0.5"/>'
        '<path d="M9.5 3.5V6.5 M14.5 3.5V6.5 M9.5 17.5V20.5 M14.5 17.5V20.5 '
        'M3.5 9.5H6.5 M3.5 14.5H6.5 M17.5 9.5H20.5 M17.5 14.5H20.5"/>'
    ),
    "database": _icon(
        '<ellipse cx="12" cy="6" rx="7.5" ry="2.8"/>'
        '<path d="M4.5 6V18C4.5 19.5 7.9 20.8 12 20.8C16.1 20.8 19.5 19.5 19.5 18V6"/>'
        '<path d="M4.5 12C4.5 13.5 7.9 14.8 12 14.8C16.1 14.8 19.5 13.5 19.5 12"/>'
    ),
    "warning": _icon(
        '<path d="M10.7 3.8L2.9 18A1.5 1.5 0 0 0 4.2 20.2H19.8'
        'A1.5 1.5 0 0 0 21.1 18L13.3 3.8A1.5 1.5 0 0 0 10.7 3.8Z"/>'
        '<path d="M12 9.2V13.8"/>'
        '<circle cx="12" cy="17" r="1.0" fill="currentColor" stroke="none"/>'
    ),
    "check": _icon('<path d="M4.5 12.5L9.5 17.5L19.5 6.5"/>'),
    "cross": _icon('<path d="M5.5 5.5L18.5 18.5 M18.5 5.5L5.5 18.5"/>'),
    "eye": _icon(
        '<path d="M2.5 12C5 7.5 8.3 5.5 12 5.5C15.7 5.5 19 7.5 21.5 12'
        'C19 16.5 15.7 18.5 12 18.5C8.3 18.5 5 16.5 2.5 12Z"/>'
        '<circle cx="12" cy="12" r="2.8"/>'
    ),
    "target": _icon(
        '<circle cx="12" cy="12" r="9"/>'
        '<circle cx="12" cy="12" r="5.2"/>'
        '<circle cx="12" cy="12" r="1.6" fill="currentColor" stroke="none"/>'
    ),
    "compass": _icon(
        '<circle cx="12" cy="12" r="9"/>'
        '<polygon points="15.8 8.2 13.4 13.4 8.2 15.8 10.6 10.6 15.8 8.2"/>'
    ),
    "pulse": _icon('<path d="M2.5 12H6.5L9 6L12.5 18L15.5 10L17.5 12H21.5"/>'),
    "gear": _icon(
        '<circle cx="12" cy="12" r="3.2"/>'
        '<path d="M12 3V5.2 M12 18.8V21 M3 12H5.2 M18.8 12H21 '
        "M5.6 5.6L7.2 7.2 M16.8 16.8L18.4 18.4 M18.4 5.6L16.8 7.2 "
        'M7.2 16.8L5.6 18.4"/>'
        '<circle cx="12" cy="12" r="6.8"/>'
    ),
    "chart_up": _icon(
        '<path d="M3.5 3.5V20.5H20.5"/>'
        '<path d="M6.5 15.5L10.8 11.2L14 14L19.5 7.5"/>'
        '<path d="M15.8 7.5H19.5V11.2"/>'
    ),
}
