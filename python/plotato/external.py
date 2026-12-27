"""Optional external Matplotlib / Cartopy / Astropy-WCS / Seaborn axes embedding (Approach A)."""

from __future__ import annotations

from ._external_capture import (
    ExternalSlotPayload,
    _close_mpl_fig,  # noqa: F401
    _extract_svg_body_and_viewbox,  # noqa: F401
    _import_matplotlib,  # noqa: F401
    _namespace_svg_ids,  # noqa: F401
    _prepare_clean_slot,  # noqa: F401
    _render_mpl_rgba,  # noqa: F401
    _render_mpl_svg,  # noqa: F401
    _resolve_fig_dpi,  # noqa: F401
    _slot_box_pt,  # noqa: F401
    _theme_rc_params,  # noqa: F401
    embed_matplotlib,
    from_matplotlib,
    matplotlib_axes_context,
)
from ._external_composite import (
    _find_figure_svg_close_idx,  # noqa: F401
    _find_matching_svg_close,  # noqa: F401
    composite_html,
    composite_rgba,
    composite_svg,
    encode_rgba_to_pdf,
    encode_rgba_to_png,
    inject_external_overlays_into_json,
)

__all__ = [
    "ExternalSlotPayload",
    "composite_html",
    "composite_rgba",
    "composite_svg",
    "embed_matplotlib",
    "encode_rgba_to_pdf",
    "encode_rgba_to_png",
    "from_matplotlib",
    "inject_external_overlays_into_json",
    "matplotlib_axes_context",
]
