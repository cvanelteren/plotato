"""Export, serialization, patching, and notebook display mixin facade for Plotato Figure."""

from __future__ import annotations

from ._figure_export_serde import (
    _SERDE_MARKER_TO_SPEC,
    _list_has_none,
    _restore_nan_1d,
    _restore_nan_2d,
    _split_finite_runs,
    _filter_indices,
    _roundtrip_spec_doc,
    embed_html_runtime_js,
    embed_html_script_tag,
)
from ._figure_export_render import _FigureExportRenderMixin
from ._figure_export_spec import _FigureExportSpecMixin
from ._figure_export_qa import _FigureExportQaMixin
from ._figure_export_text import _FigureExportTextMixin
from ._figure_export_save import _FigureExportSaveMixin
from ._figure_export_repr import _FigureExportReprMixin


class _FigureExportMixin(
    _FigureExportRenderMixin,
    _FigureExportSpecMixin,
    _FigureExportQaMixin,
    _FigureExportTextMixin,
    _FigureExportSaveMixin,
    _FigureExportReprMixin,
):
    """Export, serialization, patching, and notebook display methods for Plotato Figure."""


__all__ = [
    "_SERDE_MARKER_TO_SPEC",
    "_list_has_none",
    "_restore_nan_1d",
    "_restore_nan_2d",
    "_split_finite_runs",
    "_filter_indices",
    "_roundtrip_spec_doc",
    "embed_html_runtime_js",
    "embed_html_script_tag",
    "_FigureExportMixin",
]
