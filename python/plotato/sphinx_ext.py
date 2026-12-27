"""Native Sphinx extension (``.. plotato::``) for Plotato with zero Matplotlib dependency.

Features
--------
- Inline Python snippets or external script files (``.. plotato:: scripts/demo.py``)
  with path-traversal protection and automatic Sphinx dependency tracking.
- Multi-format rendering (``svg``, ``png``, ``pdf``, ``html``/``embed``) supporting
  Sphinx HTML, LaTeX, Typst, and text builders.
- Content-hashed deterministic output filenames and incremental build caching.
- Per-directive ``plotato.rc`` isolation restored in ``finally`` even on exceptions.
- Per-document ``:context:`` namespace persistence (``:context:``, ``:context: reset``,
  ``:context: close-figs``) that never leaks across documents and stays safe for
  parallel Sphinx builds (``parallel_read_safe=True``, ``parallel_write_safe=True``).
- Interactive HTML embeds (``:interactive:``) that emit ``fig.to_embed_html(include_js=False)``
  and load ``plotato.embed_html_runtime_js()`` once per HTML page via
  ``app.add_js_file("plotato-embed-runtime.js")``.

Can be imported cleanly even when ``sphinx`` or ``docutils`` are not installed.
"""

from __future__ import annotations

from ._sphinx_ext_directive import PlotatoDirective as PlotatoDirective
from ._sphinx_ext_directive import _on_build_finished as _on_build_finished
from ._sphinx_ext_directive import _on_builder_inited as _on_builder_inited
from ._sphinx_ext_directive import _on_env_merge_info as _on_env_merge_info
from ._sphinx_ext_directive import _on_env_purge_doc as _on_env_purge_doc
from ._sphinx_ext_directive import _on_html_page_context as _on_html_page_context
from ._sphinx_ext_directive import (
    _resolve_sphinx_output_dir as _resolve_sphinx_output_dir,
)
from ._sphinx_ext_directive import _sphinx_image_uri as _sphinx_image_uri
from ._sphinx_ext_directive import _write_runtime_js_asset as _write_runtime_js_asset
from ._sphinx_ext_directive import setup as setup
from ._sphinx_ext_options import _ALIGN_VALUES as _ALIGN_VALUES
from ._sphinx_ext_options import _CACHE_DIR_NAME as _CACHE_DIR_NAME
from ._sphinx_ext_options import _CACHE_SCHEMA_VERSION as _CACHE_SCHEMA_VERSION
from ._sphinx_ext_options import _EMBED_UID_COUNTER as _EMBED_UID_COUNTER
from ._sphinx_ext_options import _FORMAT_ALIASES as _FORMAT_ALIASES
from ._sphinx_ext_options import _RE_EMBED_UID as _RE_EMBED_UID
from ._sphinx_ext_options import _RE_HTML_ID as _RE_HTML_ID
from ._sphinx_ext_options import _STATIC_FORMATS as _STATIC_FORMATS
from ._sphinx_ext_options import _VALID_FORMATS as _VALID_FORMATS
from ._sphinx_ext_options import DEFAULT_PRE_CODE as DEFAULT_PRE_CODE
from ._sphinx_ext_options import HAS_DOCUTILS as HAS_DOCUTILS
from ._sphinx_ext_options import HAS_SPHINX as HAS_SPHINX
from ._sphinx_ext_options import RUNTIME_JS_FILENAME as RUNTIME_JS_FILENAME
from ._sphinx_ext_options import Directive as Directive
from ._sphinx_ext_options import ExtensionError as ExtensionError
from ._sphinx_ext_options import PlotatoDirectiveError as PlotatoDirectiveError
from ._sphinx_ext_options import PlotatoFigureArtifact as PlotatoFigureArtifact
from ._sphinx_ext_options import PlotatoRenderResult as PlotatoRenderResult
from ._sphinx_ext_options import SphinxDirective as SphinxDirective
from ._sphinx_ext_options import (
    _collect_namespace_figure_ids as _collect_namespace_figure_ids,
)
from ._sphinx_ext_options import _get_figure_module as _get_figure_module
from ._sphinx_ext_options import _get_logger as _get_logger
from ._sphinx_ext_options import _parse_align_option as _parse_align_option
from ._sphinx_ext_options import _parse_bool_flag as _parse_bool_flag
from ._sphinx_ext_options import _parse_context_option as _parse_context_option
from ._sphinx_ext_options import _restore_plotato_state as _restore_plotato_state
from ._sphinx_ext_options import _sanitize_docname as _sanitize_docname
from ._sphinx_ext_options import _snapshot_plotato_state as _snapshot_plotato_state
from ._sphinx_ext_options import _unwrap_figure as _unwrap_figure
from ._sphinx_ext_options import _validate_dpi as _validate_dpi
from ._sphinx_ext_options import addnodes as addnodes
from ._sphinx_ext_options import directives as directives
from ._sphinx_ext_options import execute_plotato_snippet as execute_plotato_snippet
from ._sphinx_ext_options import nodes as nodes
from ._sphinx_ext_options import parse_formats as parse_formats
from ._sphinx_ext_options import resolve_script_path as resolve_script_path
from ._sphinx_ext_options import sphinx as sphinx
from ._sphinx_ext_options import sphinx_logging as sphinx_logging
from ._sphinx_ext_render import _canonical_json as _canonical_json
from ._sphinx_ext_render import _compute_cache_key as _compute_cache_key
from ._sphinx_ext_render import _format_error_message as _format_error_message
from ._sphinx_ext_render import _render_single_format as _render_single_format
from ._sphinx_ext_render import _sanitize_css_dimension as _sanitize_css_dimension
from ._sphinx_ext_render import _uniquify_embed_html as _uniquify_embed_html
from ._sphinx_ext_render import format_sphinx_html_embed as format_sphinx_html_embed
from ._sphinx_ext_render import render_plotato_block as render_plotato_block

__all__ = [
    "DEFAULT_PRE_CODE",
    "HAS_DOCUTILS",
    "HAS_SPHINX",
    "RUNTIME_JS_FILENAME",
    "PlotatoDirective",
    "PlotatoDirectiveError",
    "PlotatoFigureArtifact",
    "PlotatoRenderResult",
    "execute_plotato_snippet",
    "format_sphinx_html_embed",
    "parse_formats",
    "render_plotato_block",
    "resolve_script_path",
    "setup",
]
