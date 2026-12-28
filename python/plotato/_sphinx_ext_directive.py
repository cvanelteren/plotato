"""Sphinx directive implementation and extension setup hooks."""

from __future__ import annotations

import logging

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

from ._sphinx_ext_options import (
    DEFAULT_PRE_CODE,
    HAS_DOCUTILS,
    HAS_SPHINX,
    RUNTIME_JS_FILENAME,
    PlotatoFigureArtifact,
    SphinxDirective,
    _get_logger,
    _parse_align_option,
    _parse_bool_flag,
    _parse_context_option,
    _validate_dpi,
    addnodes,
    directives,
    nodes,
)
from ._sphinx_ext_render import render_plotato_block

_LOGGER = logging.getLogger("plotato")


def _sphinx_image_uri(artifact: PlotatoFigureArtifact, srcdir: Path) -> str:
    """Compute a Sphinx root-relative URI for ``nodes.image`` (wildcard ``.*`` when multi-format)."""
    if not artifact.files:
        raise ValueError("Cannot build Sphinx image URI for artifact with no files.")
    first_path = next(iter(artifact.files.values())).resolve()
    parent_dir = first_path.parent
    src_root = srcdir.resolve()
    if len(artifact.files) > 1:
        target = parent_dir / f"{artifact.stem}.*"
    else:
        target = first_path
    rel = os.path.relpath(target, src_root).replace(os.sep, "/")
    return f"/{rel}"


def _resolve_sphinx_output_dir(app: Any) -> Path:
    configured = getattr(app.config, "plotato_output_dir", None)
    if configured:
        p = Path(configured)
        if not p.is_absolute():
            p = Path(app.outdir) / p
        return p
    doctreedir = getattr(app, "doctreedir", None)
    if doctreedir:
        return Path(doctreedir) / "plotato_images"
    return Path(app.outdir) / "_images"


if HAS_DOCUTILS:

    class PlotatoDirective(SphinxDirective):  # type: ignore[misc]
        """Sphinx directive ``.. plotato:: [script_path]`` rendering Plotato figures."""

        has_content = True
        required_arguments = 0
        optional_arguments = 1
        final_argument_whitespace = True
        option_spec: ClassVar[dict[str, object]] = {
            "include-source": _parse_bool_flag,
            "format": directives.unchanged,
            "dpi": _validate_dpi,
            "caption": directives.unchanged,
            "alt": directives.unchanged,
            "width": directives.unchanged,
            "align": _parse_align_option,
            "class": directives.class_option,
            "context": _parse_context_option,
            "nofigs": directives.flag,
            "interactive": _parse_bool_flag,
        }

        def run(self) -> list[Any]:
            env = self.env
            config = env.config
            docname = env.docname
            srcdir = Path(env.srcdir)
            doc_path = Path(env.doc2path(docname))
            source_file, source_line = self.state_machine.get_source_and_line(
                self.lineno
            )

            script_arg = self.arguments[0].strip() if self.arguments else None
            inline_code = "\n".join(self.content) if self.content else None

            raw_formats = self.options.get("format", config.plotato_formats)
            eff_dpi = self.options.get("dpi", config.plotato_dpi)
            eff_include_source = self.options.get(
                "include-source", bool(config.plotato_include_source)
            )
            eff_interactive = self.options.get(
                "interactive", bool(config.plotato_interactive)
            )
            eff_nofigs = "nofigs" in self.options
            eff_context = self.options.get("context", None)
            caption = self.options.get("caption")
            alt = self.options.get("alt")
            width = self.options.get("width")
            align = self.options.get("align")
            classes = tuple(self.options.get("class", ()))
            fail_on_error = bool(config.plotato_fail_on_error)

            # Per-document transient context store (cleared automatically between docs).
            context_store = env.temp_data.setdefault("_plotato_context_store", {})
            resolved_out = getattr(env, "plotato_resolved_output_dir", None)
            if resolved_out:
                output_dir = Path(resolved_out)
            else:
                output_dir = Path(env.doctreedir) / "plotato_images"

            result = render_plotato_block(
                code=inline_code,
                script_path=script_arg,
                source_dir=srcdir,
                base_dir=doc_path.parent,
                output_dir=output_dir,
                docname=docname,
                formats=raw_formats,
                dpi=eff_dpi,
                pre_code=config.plotato_pre_code,
                rcparams=config.plotato_rcparams,
                interactive=eff_interactive,
                include_source=eff_include_source,
                nofigs=eff_nofigs,
                context=eff_context,
                context_store=context_store,
                alt=alt,
                width=width,
                align=align,
                classes=classes,
                caption=caption,
                source_file=source_file or str(doc_path),
                source_line=source_line,
                fail_on_error=fail_on_error,
                # Sphinx loads the shared runtime JS once via app.add_js_file.
                inline_runtime_js=False,
            )

            if result.script_path is not None:
                env.note_dependency(str(result.script_path))

            out_nodes = []

            if result.include_source and result.source_code:
                lit = nodes.literal_block(result.source_code, result.source_code)
                lit["language"] = "python"
                lit["classes"].append("plotato-source")
                out_nodes.append(lit)

            if not result.ok:
                logger = _get_logger()
                if logger is not None:
                    logger.warning(
                        result.error_message or "Plotato directive failed.",
                        location=(docname, source_line),
                    )
                err_text = result.error_message or "Plotato directive failed."
                warn_node = nodes.warning()
                warn_node += nodes.paragraph(text=err_text)
                if result.error_traceback:
                    tb_block = nodes.literal_block(
                        result.error_traceback, result.error_traceback
                    )
                    tb_block["language"] = "text"
                    warn_node += tb_block
                out_nodes.append(warn_node)
                return out_nodes

            if result.nofigs or not result.artifacts:
                return out_nodes

            if result.interactive:
                interactive_docs: set[str] = getattr(
                    env, "plotato_interactive_docs", set()
                )
                interactive_docs.add(docname)
                setattr(env, "plotato_interactive_docs", interactive_docs)

                html_str = result.html_embed or ""
                raw_html_node = nodes.raw("", html_str, format="html")
                if HAS_SPHINX and addnodes is not None:
                    html_only = addnodes.only(expr="html")
                    html_only += raw_html_node
                    out_nodes.append(html_only)
                else:
                    out_nodes.append(raw_html_node)

                # Static fallback for LaTeX / Typst / text builders
                static_nodes = self._build_image_nodes(
                    result.artifacts,
                    srcdir=srcdir,
                    alt=alt,
                    width=width,
                    align=align,
                    classes=classes,
                    caption=caption,
                )
                if static_nodes:
                    if HAS_SPHINX and addnodes is not None:
                        non_html_only = addnodes.only(expr="not html")
                        non_html_only.extend(static_nodes)
                        out_nodes.append(non_html_only)
                    else:
                        out_nodes.extend(static_nodes)
                elif caption or alt:
                    fallback_parts = [
                        part
                        for part in (
                            str(caption).strip() if caption else "",
                            f"[image: {str(alt).strip()}]" if alt else "",
                        )
                        if part
                    ]
                    fallback_para = nodes.paragraph(text=" ".join(fallback_parts))
                    if HAS_SPHINX and addnodes is not None:
                        non_html_only = addnodes.only(expr="not html")
                        non_html_only += fallback_para
                        out_nodes.append(non_html_only)
                    else:
                        out_nodes.append(fallback_para)
                return out_nodes

            out_nodes.extend(
                self._build_image_nodes(
                    result.artifacts,
                    srcdir=srcdir,
                    alt=alt,
                    width=width,
                    align=align,
                    classes=classes,
                    caption=caption,
                )
            )
            return out_nodes

        def _build_image_nodes(
            self,
            artifacts: Sequence[PlotatoFigureArtifact],
            *,
            srcdir: Path,
            alt: str | None,
            width: str | None,
            align: str | None,
            classes: Sequence[str],
            caption: str | None,
        ) -> list[Any]:
            built: list[object] = []
            for artifact in artifacts:
                if not artifact.files:
                    continue
                uri = _sphinx_image_uri(artifact, srcdir)
                img_kwargs = {"uri": uri}
                if alt is not None:
                    img_kwargs["alt"] = alt
                if width is not None:
                    img_kwargs["width"] = width
                if align is not None and not caption:
                    img_kwargs["align"] = align
                img_node = nodes.image(**img_kwargs)
                if classes and not caption:
                    img_node["classes"].extend(classes)
                if caption:
                    fig_node = nodes.figure("", img_node)
                    if align is not None:
                        fig_node["align"] = align
                    if classes:
                        fig_node["classes"].extend(classes)
                    fig_node["classes"].append("plotato-figure")
                    cap_node = nodes.caption("", str(caption))
                    fig_node += cap_node
                    built.append(fig_node)
                else:
                    built.append(img_node)
            return built

else:  # pragma: no cover - optional dependency

    class PlotatoDirective:  # type: ignore[no-redef]
        """Placeholder when ``docutils`` / ``sphinx`` are not installed."""

        def __init__(self, *args: object, **kwargs: object) -> None:
            raise ImportError(
                "PlotatoDirective requires 'sphinx' and 'docutils' to be installed."
            )


def _write_runtime_js_asset(app: object) -> Path | None:
    """Write ``_static/plotato-embed-runtime.js`` once into the HTML build directory."""
    outdir = getattr(app, "outdir", None)
    if not outdir:
        return None
    static_dir = Path(outdir) / "_static"
    static_dir.mkdir(parents=True, exist_ok=True)
    dest = static_dir / RUNTIME_JS_FILENAME

    from .figure import embed_html_runtime_js

    js_text = embed_html_runtime_js()
    if dest.is_file():
        try:
            if dest.read_text(encoding="utf-8") == js_text:
                return dest
        except OSError as _exc:
            _LOGGER.debug(
                "_sphinx_ext_directive._write_runtime_js_asset: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    dest.write_text(js_text, encoding="utf-8")
    return dest


def _on_builder_inited(app: object) -> None:
    env = getattr(app, "env", None)
    if env is not None:
        env.plotato_resolved_output_dir = str(_resolve_sphinx_output_dir(app))


def _on_env_purge_doc(app: object, env: object, docname: str) -> None:
    del app
    docs = getattr(env, "plotato_interactive_docs", None)
    if isinstance(docs, set):
        docs.discard(docname)


def _on_env_merge_info(
    app: object, env: Any, docnames: Sequence[str], other: Any
) -> None:
    del app, docnames
    other_docs = getattr(other, "plotato_interactive_docs", None)
    if isinstance(other_docs, set) and other_docs:
        current = getattr(env, "plotato_interactive_docs", set())
        current.update(other_docs)
        env.plotato_interactive_docs = current


def _on_html_page_context(
    app: Any,
    pagename: str,
    templatename: str,
    context: dict[str, object],
    doctree: object,
) -> None:
    del templatename, context, doctree
    env = getattr(app, "env", None)
    interactive_docs = getattr(env, "plotato_interactive_docs", None)
    if not interactive_docs:
        return
    builder_name = getattr(getattr(app, "builder", None), "name", "")
    needs_runtime = (pagename in interactive_docs) or (
        builder_name == "singlehtml" and bool(interactive_docs)
    )
    if needs_runtime:
        _write_runtime_js_asset(app)
        app.add_js_file(RUNTIME_JS_FILENAME)


def _on_build_finished(app: object, exception: Exception | None) -> None:
    if exception is not None:
        return
    builder = getattr(app, "builder", None)
    builder_format = getattr(builder, "format", "")
    env = getattr(app, "env", None)
    interactive_docs = getattr(env, "plotato_interactive_docs", None)
    if builder_format == "html" and interactive_docs:
        _write_runtime_js_asset(app)


def setup(app: Any) -> dict[str, object]:
    """Sphinx extension entry point registering ``.. plotato::`` and config values.

    Parameters
    ----------
    app : sphinx.application.Sphinx
        Active Sphinx application instance on which configuration values, directives
        (``plotato`` and ``plotato-plot``), and build lifecycle event hooks are registered.

    Returns
    -------
    dict of str to Any
        Sphinx extension metadata dictionary containing ``version``,
        ``parallel_read_safe``, and ``parallel_write_safe``.
    """
    from . import __version__ as plotato_version

    app.add_config_value("plotato_formats", ["svg", "pdf"], "env")
    app.add_config_value("plotato_dpi", 150, "env")
    app.add_config_value("plotato_include_source", False, "env")
    app.add_config_value("plotato_pre_code", DEFAULT_PRE_CODE, "env")
    app.add_config_value("plotato_rcparams", {}, "env")
    app.add_config_value("plotato_interactive", False, "env")
    app.add_config_value("plotato_fail_on_error", True, "env")
    app.add_config_value("plotato_output_dir", None, "env")

    app.add_directive("plotato", PlotatoDirective)
    app.add_directive("plotato-plot", PlotatoDirective)

    if hasattr(app, "connect"):
        app.connect("builder-inited", _on_builder_inited)
        app.connect("env-purge-doc", _on_env_purge_doc)
        app.connect("env-merge-info", _on_env_merge_info)
        app.connect("html-page-context", _on_html_page_context)
        app.connect("build-finished", _on_build_finished)

    return {
        "version": plotato_version,
        "parallel_read_safe": True,
        "parallel_write_safe": True,
    }
