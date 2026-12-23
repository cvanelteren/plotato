"""Tests for native Sphinx (plotato.sphinx_ext) and Quarto (plotato.quarto) integration."""

from __future__ import annotations

import copy
import json
import re
import struct
from pathlib import Path
from typing import Any

import plotato as plt
import pytest
from plotato import quarto, sphinx_ext
from plotato.sphinx_ext import (
    HAS_SPHINX,
    RUNTIME_JS_FILENAME,
    PlotatoDirectiveError,
    execute_plotato_snippet,
    format_sphinx_html_embed,
    parse_formats,
    render_plotato_block,
    resolve_script_path,
)
from plotato.sphinx_ext import setup as sphinx_setup


@pytest.fixture(autouse=True)
def _clean_quarto_and_rc_state(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Guarantee every test starts and ends with clean, order-independent state."""
    for key in (
        "QUARTO_FIG_WIDTH",
        "QUARTO_FIG_HEIGHT",
        "QUARTO_FIG_DPI",
        "QUARTO_FIG_FORMAT",
    ):
        monkeypatch.delenv(key, raising=False)
    quarto.disable_quarto()
    quarto.reset_quarto_runtime()
    saved_rc = copy.deepcopy(dict(plt.rc))
    saved_explicit = set(plt.rc._explicit)
    saved_nb = plt.get_notebook_format()
    saved_show = plt.get_show_mode()
    saved_backend = plt.get_backend()
    # Initialize deterministic clean defaults for each test regardless of prior test order.
    plt.rc.reset()
    plt.set_notebook_format("auto")
    plt.set_show_mode("auto")
    plt.set_backend("auto")
    try:
        yield
    finally:
        quarto.disable_quarto()
        quarto.reset_quarto_runtime()
        plt.close("all")
        dict.clear(plt.rc)
        dict.update(plt.rc, copy.deepcopy(saved_rc))
        plt.rc._explicit = set(saved_explicit)
        object.__setattr__(plt.rc, "_theme_override_cache", None)
        plt.set_notebook_format(saved_nb)
        plt.set_show_mode(saved_show)
        plt.set_backend(saved_backend)


# ---------------------------------------------------------------------------
# Top-level exports & format / path helpers
# ---------------------------------------------------------------------------


def test_top_level_exports_and_lazy_submodules() -> None:
    assert plt.enable_quarto is quarto.enable_quarto
    assert plt.disable_quarto is quarto.disable_quarto
    assert plt.is_quarto_enabled is quarto.is_quarto_enabled
    assert plt.quarto_embed is quarto.quarto_embed
    assert plt.quarto_figure_options is quarto.quarto_figure_options
    assert plt.reset_quarto_runtime is quarto.reset_quarto_runtime
    assert plt.quarto is quarto
    assert plt.sphinx_ext is sphinx_ext


def test_parse_formats_variants_and_errors() -> None:
    assert parse_formats(None) == ("svg", "pdf")
    assert parse_formats("svg") == ("svg",)
    assert parse_formats("svg, pdf") == ("svg", "pdf")
    assert parse_formats(["svg", "embed", "html", "pdf"]) == ("svg", "html", "pdf")
    assert parse_formats([("png", 200), ("pdf", 150)]) == ("png", "pdf")

    with pytest.raises(ValueError, match="Unknown plotato format"):
        parse_formats("svg,bmp")
    with pytest.raises(ValueError, match="cannot be empty"):
        parse_formats("   ")
    with pytest.raises(TypeError):
        parse_formats(123)  # type: ignore[arg-type]


def test_resolve_script_path_blocks_traversal_and_symlink_escape(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "docs"
    scripts_dir = src_dir / "scripts"
    scripts_dir.mkdir(parents=True)
    ok_script = scripts_dir / "demo.py"
    ok_script.write_text("fig, ax = plt.subplots()\nax.plot([0, 1], [0, 1])\n")

    outside = tmp_path / "secret.py"
    outside.write_text("raise RuntimeError('should never execute')\n")

    assert (
        resolve_script_path("scripts/demo.py", source_dir=src_dir)
        == ok_script.resolve()
    )
    assert (
        resolve_script_path(
            "/scripts/demo.py", source_dir=src_dir, base_dir=scripts_dir
        )
        == ok_script.resolve()
    )

    with pytest.raises(PlotatoDirectiveError, match="escapes"):
        resolve_script_path("../secret.py", source_dir=src_dir)

    symlink_escape = scripts_dir / "evil_link.py"
    symlink_escape.symlink_to(outside)
    with pytest.raises(PlotatoDirectiveError, match="escapes"):
        resolve_script_path("scripts/evil_link.py", source_dir=src_dir)

    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_script_path("scripts/missing.py", source_dir=src_dir)


# ---------------------------------------------------------------------------
# Sphinx core execution, capture, rc isolation, context, caching, HTML embed
# ---------------------------------------------------------------------------


def test_execute_snippet_captures_implicit_explicit_facet_and_multi_figures() -> None:
    # Implicit figure (no `fig` variable)
    figs_imp, _ = execute_plotato_snippet(
        "_, ax = plt.subplots()\nax.plot([0, 1, 2], [0, 1, 0])\n"
    )
    assert len(figs_imp) == 1

    # Explicit FacetGrid assigned to `result`
    figs_facet, _ = execute_plotato_snippet(
        """
data = {"x": [1, 2, 1, 2], "y": [2, 3, 1, 4], "p": ["A", "A", "B", "B"]}
result = plt.facet(data, x="x", y="y", col="p", kind="scatter")
"""
    )
    assert len(figs_facet) == 1
    assert isinstance(figs_facet[0], plt.Figure)

    # Multiple figures in one snippet; closed figure excluded
    figs_multi, _ = execute_plotato_snippet(
        """
f1, ax1 = plt.subplots()
ax1.plot([0, 1], [0, 1])
f2, ax2 = plt.subplots()
ax2.plot([0, 1], [1, 0])
f3, ax3 = plt.subplots()
ax3.plot([0, 1], [0.5, 0.5])
plt.close(f2)
"""
    )
    assert len(figs_multi) == 2


def test_execute_snippet_restores_rc_on_success_and_exception() -> None:
    orig_dpi = plt.rc["dpi"]
    orig_theme = plt.rc["theme"]
    orig_fs = plt.rc["font.size"]

    # Normal execution with rc mutation and rcparams override
    figs, _ = execute_plotato_snippet(
        """
assert plt.rc["font.size"] == 13.0
plt.rc["dpi"] = 275.0
plt.rc["theme"] = "dark"
fig, ax = plt.subplots()
ax.plot([0, 1], [0, 1])
""",
        rcparams={"font.size": 13.0},
    )
    assert len(figs) == 1
    assert plt.rc["dpi"] == orig_dpi
    assert plt.rc["theme"] == orig_theme
    assert plt.rc["font.size"] == orig_fs

    # Raising snippet still restores rc cleanly
    with pytest.raises(RuntimeError, match="boom"):
        execute_plotato_snippet(
            """
plt.rc["dpi"] = 412.0
plt.rc["theme"] = "dark"
raise RuntimeError("boom")
""",
            rcparams={"font.size": 14.0},
        )
    assert plt.rc["dpi"] == orig_dpi
    assert plt.rc["theme"] == orig_theme
    assert plt.rc["font.size"] == orig_fs


def test_render_plotato_block_inline_external_and_multiformat(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    res = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot([0, 1, 2], [1, 2, 1])\n",
        output_dir=out_dir,
        docname="guide/intro",
        formats="svg,png,pdf",
        dpi=110,
        include_source=True,
    )
    assert res.ok
    assert not res.cached
    assert res.include_source
    assert len(res.artifacts) == 1
    art = res.artifacts[0]
    assert art.stem.startswith("plotato_guide_intro_")
    assert set(art.files.keys()) == {"svg", "png", "pdf"}
    assert art.files["svg"].read_text(encoding="utf-8").lstrip().startswith("<svg")
    assert art.files["png"].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert art.files["pdf"].read_bytes()[:4] == b"%PDF"

    # External script execution
    src_dir = tmp_path / "src"
    (src_dir / "scripts").mkdir(parents=True)
    ext_file = src_dir / "scripts" / "wave.py"
    ext_file.write_text(
        "x = np.linspace(0, 3, 20)\nfig, ax = plt.subplots()\nax.plot(x, np.sin(x))\n",
        encoding="utf-8",
    )
    ext_res = render_plotato_block(
        script_path="scripts/wave.py",
        source_dir=src_dir,
        output_dir=out_dir,
        docname="ext_doc",
        formats="svg",
    )
    assert ext_res.ok
    assert ext_res.script_path == ext_file.resolve()
    assert "np.sin(x)" in ext_res.source_code
    assert ext_res.artifacts[0].files["svg"].is_file()

    # Providing both external script and inline code raises error
    with pytest.raises(PlotatoDirectiveError, match="not both"):
        render_plotato_block(
            code="fig, ax = plt.subplots()",
            script_path="scripts/wave.py",
            source_dir=src_dir,
            output_dir=out_dir,
            fail_on_error=True,
        )


def test_render_plotato_block_context_persistence_reset_close_and_doc_isolation(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "out"
    store: dict[str, dict[str, Any]] = {}

    # Block 1: :context: + :nofigs: defines shared variables without emitting images
    r1 = render_plotato_block(
        code="shared_x = np.array([0.0, 1.0, 2.0])\nshared_y = shared_x ** 2\n",
        output_dir=out_dir,
        docname="doc_a",
        formats="svg",
        context=True,
        nofigs=True,
        context_store=store,
    )
    assert r1.ok
    assert r1.nofigs
    assert r1.artifacts == []

    # Block 2: uses shared variables from Block 1
    r2 = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot(shared_x, shared_y)\n",
        output_dir=out_dir,
        docname="doc_a",
        formats="svg",
        context=True,
        context_store=store,
    )
    assert r2.ok
    assert len(r2.artifacts) == 1

    # Block 3: :context: close-figs keeps variables but does not re-emit old fig if no new fig
    r3 = render_plotato_block(
        code="scaled_y = shared_y * 2.0\n",
        output_dir=out_dir,
        docname="doc_a",
        formats="svg",
        context="close-figs",
        context_store=store,
    )
    assert r3.ok
    assert r3.artifacts == []
    assert "scaled_y" in store["doc_a"]["namespace"]

    # Block 4 on doc_b must NOT see doc_a's variables
    r_other_doc = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot(shared_x, shared_y)\n",
        output_dir=out_dir,
        docname="doc_b",
        formats="svg",
        context=True,
        context_store=store,
        fail_on_error=False,
    )
    assert not r_other_doc.ok
    assert "NameError" in (r_other_doc.error_message or "")

    # Block 5: :context: reset clears doc_a's namespace
    r_reset = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot(shared_x, shared_y)\n",
        output_dir=out_dir,
        docname="doc_a",
        formats="svg",
        context="reset",
        context_store=store,
        fail_on_error=False,
    )
    assert not r_reset.ok
    assert "NameError" in (r_reset.error_message or "")


def test_render_plotato_block_incremental_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out_dir = tmp_path / "cache_out"
    code = "fig, ax = plt.subplots()\nax.plot([0, 1, 2], [0, 2, 1])\n"

    calls = 0
    real_exec = sphinx_ext.execute_plotato_snippet

    def _counting_exec(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return real_exec(*args, **kwargs)

    monkeypatch.setattr(sphinx_ext, "execute_plotato_snippet", _counting_exec)

    r1 = render_plotato_block(
        code=code, output_dir=out_dir, docname="cached", formats="png", dpi=100
    )
    assert r1.ok and not r1.cached
    assert calls == 1

    # Identical call -> cache hit without executing snippet!
    r2 = render_plotato_block(
        code=code, output_dir=out_dir, docname="cached", formats="png", dpi=100
    )
    assert r2.ok and r2.cached
    assert r2.cache_key == r1.cache_key
    assert calls == 1

    # Change DPI -> cache miss
    r3 = render_plotato_block(
        code=code, output_dir=out_dir, docname="cached", formats="png", dpi=180
    )
    assert r3.ok and not r3.cached
    assert r3.cache_key != r1.cache_key
    assert calls == 2

    # Change rcparams -> cache miss
    r4 = render_plotato_block(
        code=code,
        output_dir=out_dir,
        docname="cached",
        formats="png",
        dpi=180,
        rcparams={"theme": "dark"},
    )
    assert r4.ok and not r4.cached
    assert r4.cache_key != r3.cache_key
    assert calls == 3

    # Change code -> cache miss
    r5 = render_plotato_block(
        code=code + "ax.set_title('v2')\n",
        output_dir=out_dir,
        docname="cached",
        formats="png",
        dpi=180,
        rcparams={"theme": "dark"},
    )
    assert r5.ok and not r5.cached
    assert calls == 4


def test_render_plotato_block_context_lazy_replay_after_cache_hit(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "ctx_cache"
    b1_code = "val_x = np.array([0, 1, 2])\n"
    b2_code_v1 = "fig, ax = plt.subplots()\nax.plot(val_x, val_x)\n"
    b2_code_v2 = "fig, ax = plt.subplots()\nax.plot(val_x, val_x * 3)\n"

    # Build 1 populates cache for b1 and b2_v1
    store1: dict[str, dict[str, Any]] = {}
    r1 = render_plotato_block(
        code=b1_code,
        output_dir=out_dir,
        docname="tutorial",
        formats="svg",
        context=True,
        nofigs=True,
        context_store=store1,
    )
    r2 = render_plotato_block(
        code=b2_code_v1,
        output_dir=out_dir,
        docname="tutorial",
        formats="svg",
        context=True,
        context_store=store1,
    )
    assert not r1.cached and not r2.cached

    # Build 2: fresh context_store; b1 hits cache (lazy pending), b2 changes -> replays b1 cleanly!
    store2: dict[str, dict[str, Any]] = {}
    r1_hit = render_plotato_block(
        code=b1_code,
        output_dir=out_dir,
        docname="tutorial",
        formats="svg",
        context=True,
        nofigs=True,
        context_store=store2,
    )
    assert r1_hit.cached
    r2_miss = render_plotato_block(
        code=b2_code_v2,
        output_dir=out_dir,
        docname="tutorial",
        formats="svg",
        context=True,
        context_store=store2,
    )
    assert r2_miss.ok and not r2_miss.cached
    assert len(r2_miss.artifacts) == 1


def test_interactive_html_shared_runtime_deduplication(tmp_path: Path) -> None:
    out_dir = tmp_path / "html_out"
    runtime_js = plt.embed_html_runtime_js()
    assert len(runtime_js) > 10_000

    # Block 1: emits shared runtime once
    r1 = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot([0, 1, 2], [0, 1, 0])\n",
        output_dir=out_dir,
        docname="interactive_page",
        formats="html,pdf",
        interactive=True,
        caption="First <interactive> plot",
        alt='Plot "A"',
        width="80%",
        align="center",
        classes=("custom-cls",),
        runtime_emitted=False,
        inline_runtime_js=True,
    )
    assert r1.ok
    assert r1.runtime_emitted
    assert r1.html_embed is not None
    assert r1.html_embed.count('data-plotato-embed-runtime="1"') == 1
    assert runtime_js[:120] in r1.html_embed
    assert "<figcaption>First &lt;interactive&gt; plot</figcaption>" in r1.html_embed
    assert 'aria-label="Plot &quot;A&quot;"' in r1.html_embed
    assert "custom-cls" in r1.html_embed
    assert "pdf" in r1.artifacts[0].files

    # Block 2 on same page: runtime already emitted -> skips 99 KB runtime
    r2 = render_plotato_block(
        code="fig, ax = plt.subplots()\nax.plot([0, 1, 2], [1, 0, 1])\n",
        output_dir=out_dir,
        docname="interactive_page",
        formats="embed",
        interactive=True,
        runtime_emitted=r1.runtime_emitted,
        inline_runtime_js=True,
    )
    assert r2.ok
    assert r2.html_embed is not None
    assert 'data-plotato-embed-runtime="1"' not in r2.html_embed
    assert len(r2.html_embed) < len(runtime_js)
    assert "__plotatoInitEmbed" in r2.html_embed

    # Multi-figure single call to format_sphinx_html_embed includes runtime only once
    f1, ax1 = plt.subplots()
    ax1.plot([0, 1], [0, 1])
    f2, ax2 = plt.subplots()
    ax2.plot([0, 1], [1, 0])
    combined = format_sphinx_html_embed([f1, f2], include_runtime=True, alt="Pair")
    assert combined.count('data-plotato-embed-runtime="1"') == 1
    assert combined.count("__plotatoInitEmbed") >= 2


def test_render_plotato_block_error_reporting_modes(tmp_path: Path) -> None:
    out_dir = tmp_path / "err_out"
    bad_code = "x = 1 / 0\n"

    with pytest.raises(PlotatoDirectiveError) as exc_info:
        render_plotato_block(
            code=bad_code,
            output_dir=out_dir,
            source_file="docs/bad.rst",
            source_line=42,
            fail_on_error=True,
        )
    msg = str(exc_info.value)
    assert "docs/bad.rst:42" in msg
    assert "ZeroDivisionError" in msg

    soft = render_plotato_block(
        code=bad_code,
        output_dir=out_dir,
        source_file="docs/bad.rst",
        source_line=42,
        fail_on_error=False,
    )
    assert not soft.ok
    assert soft.error_message is not None
    assert "docs/bad.rst:42" in soft.error_message
    assert "ZeroDivisionError" in soft.error_message
    assert soft.error_traceback is not None


# ---------------------------------------------------------------------------
# Sphinx setup(app) registration (mock + real sphinx-build)
# ---------------------------------------------------------------------------


def test_sphinx_setup_with_mock_app() -> None:
    class _MockSphinxApp:
        def __init__(self) -> None:
            self.configs: dict[str, tuple[Any, Any]] = {}
            self.directives: dict[str, Any] = {}
            self.events: dict[str, Any] = {}

        def add_config_value(self, name: str, default: Any, rebuild: Any) -> None:
            self.configs[name] = (default, rebuild)

        def add_directive(self, name: str, cls: Any) -> None:
            self.directives[name] = cls

        def connect(self, event: str, handler: Any) -> None:
            self.events[event] = handler

    app = _MockSphinxApp()
    meta = sphinx_setup(app)
    assert meta["version"] == plt.__version__
    assert meta["parallel_read_safe"] is True
    assert meta["parallel_write_safe"] is True

    assert "plotato" in app.directives
    assert "plotato-plot" in app.directives
    for cfg in (
        "plotato_formats",
        "plotato_dpi",
        "plotato_include_source",
        "plotato_pre_code",
        "plotato_rcparams",
        "plotato_interactive",
        "plotato_fail_on_error",
        "plotato_output_dir",
    ):
        assert cfg in app.configs
    assert "html-page-context" in app.events
    assert "env-merge-info" in app.events
    assert "env-purge-doc" in app.events


@pytest.mark.skipif(not HAS_SPHINX, reason="Sphinx is not installed")
def test_real_sphinx_html_latex_and_text_builds(tmp_path: Path) -> None:
    from sphinx.application import Sphinx

    srcdir = tmp_path / "src"
    (srcdir / "scripts").mkdir(parents=True)

    (srcdir / "scripts" / "ext_plot.py").write_text(
        "fig, ax = plt.subplots(figsize=(4, 2.5))\n"
        "ax.plot([0, 1, 2], [0.5, 1.5, 1.0])\n"
        "ax.format(title='External')\n",
        encoding="utf-8",
    )

    (srcdir / "conf.py").write_text(
        'project = "Plotato Test Docs"\n'
        'extensions = ["plotato.sphinx_ext"]\n'
        'plotato_formats = ["svg", "pdf"]\n'
        "plotato_dpi = 120\n",
        encoding="utf-8",
    )

    (srcdir / "index.rst").write_text(
        "Plotato Sphinx Test\n"
        "===================\n\n"
        ".. toctree::\n\n"
        "   interactive\n\n"
        ".. plotato::\n"
        "   :include-source:\n"
        "   :caption: Static sine wave\n"
        "   :alt: Sine wave plot\n"
        "   :width: 75%\n"
        "   :align: center\n"
        "   :class: my-fig\n\n"
        "   x = np.linspace(0, 2 * np.pi, 60)\n"
        "   fig, ax = plt.subplots(figsize=(4.5, 2.8))\n"
        "   ax.plot(x, np.sin(x))\n\n"
        ".. plotato-plot:: scripts/ext_plot.py\n"
        "   :alt: External script plot\n\n"
        ".. plotato::\n"
        "   :context: reset\n"
        "   :nofigs:\n\n"
        "   ctx_x = np.linspace(0, 1, 10)\n\n"
        ".. plotato::\n"
        "   :context:\n\n"
        "   fig, ax = plt.subplots(figsize=(4, 2.5))\n"
        "   ax.plot(ctx_x, ctx_x * 2)\n",
        encoding="utf-8",
    )

    (srcdir / "interactive.rst").write_text(
        "Interactive Page\n"
        "================\n\n"
        ".. plotato::\n"
        "   :interactive:\n"
        "   :format: html,pdf\n"
        "   :caption: First interactive chart\n\n"
        "   fig, ax = plt.subplots(figsize=(4, 2.5))\n"
        "   ax.plot([0, 1, 2], [0, 1, 0])\n\n"
        ".. plotato::\n"
        "   :interactive:\n"
        "   :format: html,pdf\n"
        "   :caption: Second interactive chart\n\n"
        "   fig, ax = plt.subplots(figsize=(4, 2.5))\n"
        "   ax.plot([0, 1, 2], [1, 0, 1])\n",
        encoding="utf-8",
    )

    doctreedir = tmp_path / "doctrees"

    # 1. HTML build
    html_out = tmp_path / "build_html"
    app_html = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(html_out),
        doctreedir=str(doctreedir),
        buildername="html",
        status=None,
        warning=None,
    )
    app_html.build()

    index_html = (html_out / "index.html").read_text(encoding="utf-8")
    assert "Static sine wave" in index_html
    assert "Sine wave plot" in index_html
    assert "plotato-source" in index_html
    assert ".svg" in index_html
    # Static page must NOT load the 99 KB interactive runtime!
    assert RUNTIME_JS_FILENAME not in index_html

    inter_html = (html_out / "interactive.html").read_text(encoding="utf-8")
    # Shared runtime script is referenced ONCE via _static/plotato-embed-runtime.js
    assert inter_html.count(RUNTIME_JS_FILENAME) == 1
    runtime_asset = html_out / "_static" / RUNTIME_JS_FILENAME
    assert runtime_asset.is_file()
    assert runtime_asset.read_text(encoding="utf-8") == plt.embed_html_runtime_js()
    # Both interactive embeds exist without duplicating the 99 KB runtime inline
    assert inter_html.count("__plotatoInitEmbed") >= 2
    assert "First interactive chart" in inter_html
    assert "Second interactive chart" in inter_html
    assert plt.embed_html_runtime_js()[:120] not in inter_html

    # 2. LaTeX build (uses PDF artifacts, no raw HTML in .tex)
    latex_out = tmp_path / "build_latex"
    app_latex = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(latex_out),
        doctreedir=str(tmp_path / "doctrees_latex"),
        buildername="latex",
        status=None,
        warning=None,
    )
    app_latex.build()

    tex_files = list(latex_out.glob("*.tex"))
    assert tex_files
    tex_src = tex_files[0].read_text(encoding="utf-8")
    assert ".pdf" in tex_src
    assert "__plotatoInitEmbed" not in tex_src
    assert list(latex_out.glob("plotato_*.pdf"))

    # 3. Text build
    text_out = tmp_path / "build_text"
    app_text = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(text_out),
        doctreedir=str(tmp_path / "doctrees_text"),
        buildername="text",
        status=None,
        warning=None,
    )
    app_text.build()
    index_txt = (text_out / "index.txt").read_text(encoding="utf-8")
    assert "Static sine wave" in index_txt


@pytest.mark.skipif(not HAS_SPHINX, reason="Sphinx is not installed")
def test_real_sphinx_fail_on_error_true_and_false(tmp_path: Path) -> None:
    from sphinx.application import Sphinx

    srcdir = tmp_path / "src_err"
    srcdir.mkdir()
    (srcdir / "index.rst").write_text(
        "Broken Plot\n"
        "===========\n\n"
        ".. plotato::\n\n"
        "   raise ValueError('broken snippet')\n",
        encoding="utf-8",
    )

    # fail_on_error = True -> raises PlotatoDirectiveError
    (srcdir / "conf.py").write_text(
        'extensions = ["plotato.sphinx_ext"]\nplotato_fail_on_error = True\n',
        encoding="utf-8",
    )
    app_strict = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(tmp_path / "out_strict"),
        doctreedir=str(tmp_path / "dt_strict"),
        buildername="html",
        status=None,
        warning=None,
    )
    with pytest.raises(PlotatoDirectiveError, match="broken snippet"):
        app_strict.build()

    # fail_on_error = False -> succeeds and emits warning node in HTML
    (srcdir / "conf.py").write_text(
        'extensions = ["plotato.sphinx_ext"]\nplotato_fail_on_error = False\n',
        encoding="utf-8",
    )
    out_soft = tmp_path / "out_soft"
    app_soft = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(out_soft),
        doctreedir=str(tmp_path / "dt_soft"),
        buildername="html",
        status=None,
        warning=None,
    )
    app_soft.build()
    html = (out_soft / "index.html").read_text(encoding="utf-8")
    assert "broken snippet" in html


# ---------------------------------------------------------------------------
# Quarto integration & FacetGrid / Figure MIME display tests
# ---------------------------------------------------------------------------


def test_quarto_figure_options_parsing_and_strict_validation() -> None:
    empty = plt.quarto_figure_options(env={})
    assert empty == {
        "width": None,
        "height": None,
        "dpi": None,
        "format": None,
        "figsize": None,
    }

    parsed = plt.quarto_figure_options(
        env={
            "QUARTO_FIG_WIDTH": "6.5",
            "QUARTO_FIG_HEIGHT": "4.0",
            "QUARTO_FIG_DPI": "300",
            "QUARTO_FIG_FORMAT": "png2x",
        }
    )
    assert parsed["width"] == 6.5
    assert parsed["height"] == 4.0
    assert parsed["dpi"] == 300.0
    assert parsed["format"] == "retina"
    assert parsed["figsize"] == (6.5, 4.0)

    # Whitespace-only env vars are treated as unset
    blank = plt.quarto_figure_options(
        env={
            "QUARTO_FIG_WIDTH": "   ",
            "QUARTO_FIG_HEIGHT": "",
            "QUARTO_FIG_DPI": "",
            "QUARTO_FIG_FORMAT": " ",
        }
    )
    assert blank["figsize"] is None and blank["dpi"] is None and blank["format"] is None

    # Strict validation rejects non-numeric, zero, negative, NaN, Inf, and bad formats
    for bad_num in ("abc", "0", "-2.5", "nan", "inf", "-inf"):
        with pytest.raises(ValueError, match="QUARTO_FIG_WIDTH"):
            plt.quarto_figure_options(env={"QUARTO_FIG_WIDTH": bad_num})
        with pytest.raises(ValueError, match="QUARTO_FIG_HEIGHT"):
            plt.quarto_figure_options(env={"QUARTO_FIG_HEIGHT": bad_num})
        with pytest.raises(ValueError, match="QUARTO_FIG_DPI"):
            plt.quarto_figure_options(env={"QUARTO_FIG_DPI": bad_num})

    with pytest.raises(ValueError, match="QUARTO_FIG_FORMAT"):
        plt.quarto_figure_options(env={"QUARTO_FIG_FORMAT": "tiff"})


def test_enable_quarto_env_sizing_journal_and_clean_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    orig_dpi = plt.rc["dpi"]
    orig_nb = plt.get_notebook_format()
    orig_show = plt.get_show_mode()

    monkeypatch.setenv("QUARTO_FIG_WIDTH", "6.2")
    monkeypatch.setenv("QUARTO_FIG_HEIGHT", "3.4")
    monkeypatch.setenv("QUARTO_FIG_DPI", "240")
    monkeypatch.setenv("QUARTO_FIG_FORMAT", "pdf")

    cfg = plt.enable_quarto(journal="nature", columns=2)
    assert cfg["enabled"] is True
    assert cfg["format"] == "pdf"
    assert cfg["dpi"] == 240.0
    assert cfg["figsize"] == (6.2, 3.4)
    assert cfg["journal"] == "nature"
    assert plt.is_quarto_enabled() is True
    assert plt.rc["dpi"] == 240.0
    assert plt.rc["figure.figsize"] == [6.2, 3.4]
    assert plt.get_show_mode() == "inline"

    # New subplots honor Quarto env figsize + DPI and emit PDF in _repr_mimebundle_
    fig, ax = plt.subplots()
    ax.plot([0, 1, 2], [0, 1, 0])
    assert fig.dpi == 240.0
    bundle = fig._repr_mimebundle_()
    assert isinstance(bundle, dict)
    assert "application/pdf" in bundle
    assert bundle["application/pdf"][:4] == b"%PDF"

    # Explicit disable restores prior rc, notebook format, and show mode
    plt.disable_quarto()
    assert plt.is_quarto_enabled() is False
    assert plt.rc["dpi"] == orig_dpi
    assert plt.get_notebook_format() == orig_nb
    assert plt.get_show_mode() == orig_show
    assert not plt.rc.is_explicit("figure.figsize")


def test_enable_quarto_interactive_once_runtime_and_fallbacks() -> None:
    runtime_js = plt.embed_html_runtime_js()
    plt.enable_quarto(interactive=True, include_js_once=True)

    f1, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [0, 1, 0])
    b1 = f1._repr_mimebundle_()
    assert isinstance(b1, dict)
    assert "text/html" in b1
    assert "image/svg+xml" in b1
    assert "image/png" in b1
    assert runtime_js[:120] in b1["text/html"]

    f2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2], [1, 0, 1])
    b2 = f2._repr_mimebundle_()
    assert isinstance(b2, dict)
    assert "text/html" in b2
    assert runtime_js[:120] not in b2["text/html"]
    assert len(b2["text/html"]) < len(runtime_js)

    plt.reset_quarto_runtime()
    b3 = f2._repr_mimebundle_()
    assert isinstance(b3, dict)
    assert runtime_js[:120] in b3["text/html"]


def test_quarto_embed_once_runtime_and_target_mimebundles(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runtime_js = plt.embed_html_runtime_js()
    f1, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [0, 1, 0])
    f2, ax2 = plt.subplots()
    ax2.plot([0, 1, 2], [1, 0, 1])

    e1 = plt.quarto_embed(f1, width="100%", height=360)
    e2 = plt.quarto_embed(f2)

    # Default / HTML target: first emits runtime once, second skips it, SVG + PNG present
    b1 = e1._repr_mimebundle_()
    assert isinstance(b1, dict)
    assert {"text/html", "image/svg+xml", "image/png", "text/plain"} <= set(b1.keys())
    assert runtime_js[:120] in b1["text/html"]
    assert "width: 100%; max-width: 100%; height: 360px;" in b1["text/html"]
    assert b1["image/svg+xml"].lstrip().startswith("<svg")
    assert b1["image/png"][:8] == b"\x89PNG\r\n\x1a\n"

    b2 = e2._repr_mimebundle_()
    assert isinstance(b2, dict)
    assert runtime_js[:120] not in b2["text/html"]
    assert len(b2["text/html"]) < len(runtime_js)

    # Reset re-enables runtime emission
    plt.reset_quarto_runtime()
    h_reset = e2._repr_html_()
    assert runtime_js[:120] in h_reset

    # Explicit include_js overrides
    assert runtime_js[:120] in plt.quarto_embed(f1, include_js=True)._repr_html_()
    assert runtime_js[:120] not in plt.quarto_embed(f1, include_js=False)._repr_html_()

    # PDF target (QUARTO_FIG_FORMAT=pdf): emits application/pdf and omits text/html
    plt.reset_quarto_runtime()
    monkeypatch.setenv("QUARTO_FIG_FORMAT", "pdf")
    b_pdf = e1._repr_mimebundle_()
    assert isinstance(b_pdf, dict)
    assert "application/pdf" in b_pdf
    assert b_pdf["application/pdf"][:4] == b"%PDF"
    assert "text/html" not in b_pdf

    # SVG / Typst target (QUARTO_FIG_FORMAT=svg): emits SVG + PNG and omits text/html
    monkeypatch.setenv("QUARTO_FIG_FORMAT", "svg")
    b_svg = e1._repr_mimebundle_()
    assert isinstance(b_svg, dict)
    assert "image/svg+xml" in b_svg
    assert "text/html" not in b_svg

    # Retina target (QUARTO_FIG_FORMAT=retina): returns (bundle, metadata)
    monkeypatch.setenv("QUARTO_FIG_FORMAT", "retina")
    res_ret = e1._repr_mimebundle_()
    assert isinstance(res_ret, tuple)
    ret_bundle, ret_meta = res_ret
    assert "image/png" in ret_bundle
    assert ret_meta["image/png"]["width"] > 0
    assert ret_meta["image/png"]["height"] > 0

    # Direct repr helpers
    assert e1._repr_svg_().lstrip().startswith("<svg")
    assert e1._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    assert e1._repr_pdf_()[:4] == b"%PDF"

    # Invalid object and invalid CSS dimension raise cleanly
    with pytest.raises(TypeError, match="Figure or FacetGrid"):
        plt.quarto_embed("not a figure")
    with pytest.raises(ValueError, match="Invalid CSS width"):
        plt.quarto_embed(f1, width="100px; background:red")


def test_facet_grid_repr_mimebundle_and_quarto_embed() -> None:
    data = {
        "x": [1, 2, 3, 1, 2, 3],
        "y": [1.0, 2.2, 2.8, 1.5, 2.7, 3.6],
        "panel": ["A", "A", "A", "B", "B", "B"],
        "group": ["c", "t", "c", "c", "t", "t"],
    }
    g = plt.facet(data, x="x", y="y", col="panel", hue="group", kind="scatter")

    assert g._repr_svg_().lstrip().startswith("<svg")
    assert g._repr_png_()[:8] == b"\x89PNG\r\n\x1a\n"
    with plt.rc.context(inlineformat="pdf"):
        assert g._repr_pdf_()[:4] == b"%PDF"
    with plt.rc.context(inlineformat="html"):
        assert "__plotatoInitEmbed" in g._repr_html_()

    bundle = g._repr_mimebundle_()
    assert isinstance(bundle, dict)
    assert "image/svg+xml" in bundle
    assert "image/png" in bundle

    # Filter support
    only_svg = g._repr_mimebundle_(include={"image/svg+xml"})
    assert isinstance(only_svg, dict)
    assert set(only_svg.keys()) == {"image/svg+xml"}

    # FacetGrid works directly with quarto_embed()
    emb = plt.quarto_embed(g)
    emb_bundle = emb._repr_mimebundle_()
    assert isinstance(emb_bundle, dict)
    assert "text/html" in emb_bundle
    assert "image/svg+xml" in emb_bundle


# ---------------------------------------------------------------------------
# Regression tests for QA audit findings
# ---------------------------------------------------------------------------


def test_cached_identical_interactive_directives_have_unique_ids(
    tmp_path: Path,
) -> None:
    opts: dict[str, Any] = {
        "code": "plt.subplots()",
        "formats": "html",
        "docname": "dup_page",
        "output_dir": tmp_path,
    }
    first = render_plotato_block(**opts)
    second = render_plotato_block(**opts)
    assert second.cached
    assert first.html_embed is not None and second.html_embed is not None
    combined = first.html_embed + second.html_embed
    roots = re.findall(r'data-plotato-uid="([^"]+)"', combined)
    assert len(roots) == 2
    assert len(set(roots)) == 2
    all_ids = re.findall(r'\bid="([^"]+)"', combined)
    assert len(all_ids) == len(set(all_ids))


def test_context_close_figs_persists_cold_and_lazy_replay(tmp_path: Path) -> None:
    # Cold run
    cold_store: dict[str, dict[str, Any]] = {}
    opts_cold: dict[str, Any] = {
        "docname": "close_doc",
        "context_store": cold_store,
        "output_dir": tmp_path,
        "formats": "svg",
    }
    assert (
        len(
            render_plotato_block(
                **opts_cold, code="fig, ax = plt.subplots()", context=True
            ).artifacts
        )
        == 1
    )
    assert (
        render_plotato_block(**opts_cold, code="x = 42", context="close-figs").artifacts
        == []
    )
    assert (
        render_plotato_block(**opts_cold, code="assert x == 42", context=True).artifacts
        == []
    )

    # Lazy cache replay run (block 1 & 2 hit cache, block 3 misses cache)
    replay_store: dict[str, dict[str, Any]] = {}
    opts_replay: dict[str, Any] = {
        "docname": "close_doc",
        "context_store": replay_store,
        "output_dir": tmp_path,
        "formats": "svg",
    }
    r1 = render_plotato_block(
        **opts_replay, code="fig, ax = plt.subplots()", context=True
    )
    r2 = render_plotato_block(**opts_replay, code="x = 42", context="close-figs")
    r3 = render_plotato_block(
        **opts_replay, code="assert x == 42  # changed", context=True
    )
    assert r1.cached and r2.cached and not r3.cached
    assert r3.artifacts == []


def test_snippet_and_quarto_isolate_mutable_rc_quarto_and_current_figure() -> None:
    # Mutable rc value inside failing snippet
    plt.rc["figure.figsize"] = [3.0, 2.0]
    with pytest.raises(RuntimeError):
        execute_plotato_snippet(
            "plt.rc['figure.figsize'][0] = 8.0; raise RuntimeError()"
        )
    assert plt.rc["figure.figsize"] == [3.0, 2.0]

    # Mutable rc value while Quarto is enabled -> restored on disable
    plt.enable_quarto()
    plt.rc["figure.figsize"][0] = 7.0
    plt.disable_quarto()
    assert plt.rc["figure.figsize"] == [3.0, 2.0]

    # Quarto activation inside failing snippet does not leak
    with pytest.raises(RuntimeError):
        execute_plotato_snippet(
            "plt.enable_quarto(interactive=True); raise RuntimeError()"
        )
    assert not plt.is_quarto_enabled()

    # Ambient outer figure is never mutated by implicit calls inside snippet
    outer, _ = plt.subplots()
    before = outer.to_json()
    execute_plotato_snippet("plt.legend()")
    assert outer.to_json() == before


@pytest.mark.parametrize("which", ["width", "height"])
def test_quarto_single_dimension_controls_total_figure_size(which: str) -> None:
    plt.rc["figure.figsize"] = [6.0, 3.0]
    plt.enable_quarto(env={f"QUARTO_FIG_{which.upper()}": "5"})
    fig, _ = plt.subplots(1, 2)
    layout = json.loads(fig.layout_json())
    assert layout[f"figure_{which}_pt"] / 72.0 == pytest.approx(5.0, abs=0.05)


@pytest.mark.parametrize("kind", ["figure", "grid"])
@pytest.mark.parametrize(
    "fmt,expected_mime",
    [
        ("png", "image/png"),
        ("retina", "image/png"),
        ("svg", "image/svg+xml"),
        ("pdf", "application/pdf"),
    ],
)
def test_ipython_static_quarto_format_exact_mime_set(
    kind: str, fmt: str, expected_mime: str
) -> None:
    shell = pytest.importorskip(
        "IPython.core.interactiveshell"
    ).InteractiveShell.instance()
    plt.enable_quarto(format=fmt)
    if kind == "grid":
        obj: Any = plt.facet(
            {"x": [1, 2], "y": [2, 4], "g": ["A", "B"]}, x="x", y="y", col="g"
        )
    else:
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1])
        obj = fig
    bundle, _ = shell.display_formatter.format(obj)
    assert set(bundle) == {expected_mime, "text/plain"}


def test_quarto_embed_respects_active_enable_quarto_over_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("QUARTO_FIG_DPI", "80")
    monkeypatch.setenv("QUARTO_FIG_FORMAT", "png")
    plt.enable_quarto(format="pdf", dpi=120)
    fig, _ = plt.subplots(figsize=(3, 2))
    emb = plt.quarto_embed(fig)
    png_bytes = emb._repr_png_()
    assert struct.unpack(">II", png_bytes[16:24]) == (360, 240)
    bundle = emb._repr_mimebundle_()
    assert isinstance(bundle, dict)
    assert "application/pdf" in bundle
    assert "text/html" not in bundle


@pytest.mark.skipif(not HAS_SPHINX, reason="Sphinx is not installed")
def test_sphinx_html_only_emits_text_fallback_caption_and_alt(tmp_path: Path) -> None:
    from sphinx.application import Sphinx

    srcdir = tmp_path / "src_html_only"
    srcdir.mkdir()
    (srcdir / "conf.py").write_text(
        'project = "Fallback"\nextensions = ["plotato.sphinx_ext"]\n',
        encoding="utf-8",
    )
    (srcdir / "index.rst").write_text(
        "Fallback Test\n"
        "=============\n\n"
        ".. plotato::\n"
        "   :format: html\n"
        "   :caption: Interactive only caption\n"
        "   :alt: Interactive alt description\n\n"
        "   plt.subplots()\n",
        encoding="utf-8",
    )
    out_txt = tmp_path / "out_txt"
    app = Sphinx(
        srcdir=str(srcdir),
        confdir=str(srcdir),
        outdir=str(out_txt),
        doctreedir=str(tmp_path / "dt_txt"),
        buildername="text",
        status=None,
        warning=None,
    )
    app.build()
    txt = (out_txt / "index.txt").read_text(encoding="utf-8")
    assert "Interactive only caption" in txt
    assert "Interactive alt description" in txt
