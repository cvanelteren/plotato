"""Wave 2 behavioral coverage tests for codemode schema/inspect/measure, animation encode, and sphinx ext."""

from __future__ import annotations

import base64
import io
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato._animation_encode import (
    _coerce_rgba_frame,
    _is_native_figure,
    _render_native_handle_to_rgba,
    _rgba_to_gif_frame,
    _rgba_to_png_b64,
    _snapshot_native_handle,
    _write_gif_from_rgba,
    _write_gif_from_rgba_pillow,
)
from plotato._codemode_inspect import plotato_inspect
from plotato._codemode_measure import (
    _check_rect_in_canvas,
    _map_axis_value_to_frac,
    _measure_text_pt,
    _positioned_text_rect,
    _projection_name,
    _rect_intersection_area,
    _series_kind,
    _validate_code_ast,
)
from plotato._codemode_schema import (
    _compact_signature,
    _require_bool,
    _require_dict_or_none,
    _require_str_or_none,
    _resolve_exact_symbol,
    plotato_schema,
)
from plotato._sphinx_ext_options import (
    PlotatoDirectiveError,
    _parse_align_option,
    _parse_bool_flag,
    _parse_context_option,
    _sanitize_docname,
    _validate_dpi,
    execute_plotato_snippet,
    parse_formats,
    resolve_script_path,
)
from plotato._sphinx_ext_render import render_plotato_block


@pytest.fixture(autouse=True)
def _restore_current_figure() -> Iterator[None]:
    """Restore Plotato's active current-figure pointer around every Wave 2 test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_codemode_schema_inspect_and_measure() -> None:
    # Strict argument validators
    assert _require_bool(True, "flag") is True
    with pytest.raises(TypeError):
        _require_bool("yes", "flag")
    assert _require_str_or_none(None, "s") is None
    with pytest.raises(TypeError):
        _require_str_or_none(123, "s")
    assert _require_dict_or_none({"a": 1}, "d") == {"a": 1}
    with pytest.raises(TypeError):
        _require_dict_or_none([], "d")

    assert "property" in _compact_signature(property(lambda self: 1))
    assert _resolve_exact_symbol("plt.subplots") is not None
    assert _resolve_exact_symbol("Figure.to_svg") is not None
    assert _resolve_exact_symbol("Axes.plot") is not None
    assert _resolve_exact_symbol("bio.kaplan_meier") is not None
    assert _resolve_exact_symbol("chem.molecule2d") is not None
    assert _resolve_exact_symbol("sci_proj.smith_grid") is not None
    assert _resolve_exact_symbol("subplots") is not None
    assert _resolve_exact_symbol("_private") is None
    assert _resolve_exact_symbol("Axes._hidden") is None

    # Overview, special topics (spec, rc, bio, chem, sci_proj), Rust topics, category topics, search, unknown
    ov = plotato_schema(lang="python")
    assert ov["package"] == "plotato" and len(ov["topics"]) > 5
    sp = plotato_schema(topic="spec")
    assert sp["topic"] == "spec" and "top_level_keys" in sp
    rc_compact = plotato_schema(topic="rc", detail="compact")
    rc_full = plotato_schema(topic="rc", detail="full", limit=10)
    assert rc_compact["total_keys"] > 20 and len(rc_full["keys"]) == 10
    for mod_topic in ("bio", "chem", "sci_proj"):
        sub = plotato_schema(topic=mod_topic, detail="full", limit=5)
        assert sub["topic"] == mod_topic and sub["returned"] > 0
    for cat_topic in ("colormaps", "themes", "backends", "geo", "1d", "series"):
        res_t = plotato_schema(topic=cat_topic, limit=5)
        assert isinstance(res_t, dict)

    sym_full = plotato_schema(topic="Axes.pcolormesh", detail="full")
    assert sym_full["found"] is True and "parameters" in sym_full["symbol"]
    search_res = plotato_schema(search="violin", detail="compact", limit=10)
    assert search_res["total_matches"] > 0
    unknown_res = plotato_schema(topic="nonexistent_topic_xyz")
    assert unknown_res["found"] is False and "available_topics" in unknown_res
    rust_lang = plotato_schema(topic="layers", lang="rust")
    assert isinstance(rust_lang, dict)

    with pytest.raises(ValueError, match="conflicting"):
        plotato_schema(query="a", search="b")
    with pytest.raises(ValueError, match="detail"):
        plotato_schema(detail="verbose")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="limit"):
        plotato_schema(limit=0)

    # plotato_inspect & plotato_measure on a live FigureSpec JSON
    fig, ax = plt.subplots(refwidth=3.2)
    ax.plot([0.0, 1.0, 2.0], [1.0, 3.0, 2.0], label="Signal")
    ax.format(title="QA Check", xlabel="Time ($t$)", ylabel="Amp ($y$)")
    ax.legend(loc="ur")
    spec_json = fig.to_json()

    insp = plotato_inspect(spec_json)
    assert isinstance(insp, dict) and "ok" in insp

    # _codemode_measure helpers
    assert _validate_code_ast("x = 1 + 2") is None
    with pytest.raises(PermissionError, match="blocked"):
        _validate_code_ast("import os\nos.system('ls')")
    assert _rect_intersection_area(
        {"x": 0.0, "y": 0.0, "width": 10.0, "height": 10.0},
        {"x": 5.0, "y": 5.0, "width": 10.0, "height": 10.0},
    ) == pytest.approx(25.0)
    assert (
        _rect_intersection_area(
            {"x": 0.0, "y": 0.0, "width": 2.0, "height": 2.0},
            {"x": 5.0, "y": 5.0, "width": 2.0, "height": 2.0},
        )
        == 0.0
    )
    assert (
        _check_rect_in_canvas(
            {"x": 0.0, "y": 0.0, "width": 10.0, "height": 10.0}, 100.0, 100.0
        )
        is True
    )
    assert (
        _check_rect_in_canvas(
            {"x": -5.0, "y": 0.0, "width": 110.0, "height": 10.0}, 100.0, 100.0
        )
        is False
    )
    w_t, h_t = _measure_text_pt("Hello\nWorld", 10.0)
    assert w_t > 0.0 and h_t > 10.0
    rect_t = _positioned_text_rect(
        {"text": "Label", "x": 50.0, "y": 50.0, "font_size": 10.0, "align": "Center"},
        font_family="DejaVu Sans",
        text_mode="mathtext",
    )
    assert rect_t is not None and rect_t["width"] > 0.0 and rect_t["height"] > 0.0
    rect_rot = _positioned_text_rect(
        {
            "text": "Rotated",
            "x": 50.0,
            "y": 50.0,
            "font_size": 10.0,
            "align": "Left",
            "rotation_deg": 45.0,
        },
        font_family="DejaVu Sans",
        text_mode="mathtext",
    )
    assert rect_rot is not None and rect_rot["width"] > 0.0
    assert (
        _positioned_text_rect(
            {"text": "   "}, font_family="DejaVu Sans", text_mode="mathtext"
        )
        is None
    )
    assert _map_axis_value_to_frac(5.0, 0.0, 10.0, "Linear") == pytest.approx(0.5)
    assert _map_axis_value_to_frac(
        10.0, 1.0, 100.0, {"Log": {"base": 10.0}}
    ) == pytest.approx(0.5)
    assert _projection_name("Cartesian2D") == "Cartesian2D"
    assert _projection_name({"Geo": {"projection": "Robinson"}}) == "Geo"
    assert _series_kind({"Line": {}}) == "Line"


def test_animation_encode_rgba_gif_and_png_b64(tmp_path: Path) -> None:
    from PIL import Image

    fig, ax = plt.subplots(figsize=(2.0, 1.5), dpi=72)
    ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 0.5], color="#2563eb")
    assert _is_native_figure(fig) is True

    snap = _snapshot_native_handle(fig)
    rgba = _render_native_handle_to_rgba(snap, dpi=72.0, fast=True, backend="cpu")
    assert rgba.ndim == 3 and rgba.shape[2] == 4 and rgba.dtype == np.uint8

    # _coerce_rgba_frame from Figure, PIL Image, RGB ndarray, RGBA ndarray, invalid shape
    f_fig = _coerce_rgba_frame(fig, dpi=72.0, fast=True, backend="cpu")
    f_pil = _coerce_rgba_frame(Image.fromarray(rgba, mode="RGBA"), dpi=72.0, fast=True)
    f_rgb = _coerce_rgba_frame(rgba[:, :, :3], dpi=72.0, fast=True)
    assert (
        f_fig.shape[2] == 4 and f_pil.shape == rgba.shape and f_rgb.shape == rgba.shape
    )
    with pytest.raises(ValueError, match="Expected"):
        _coerce_rgba_frame(np.zeros((10, 10), dtype=np.uint8), dpi=72.0, fast=True)

    # _rgba_to_gif_frame and _rgba_to_png_b64
    gif_img = _rgba_to_gif_frame(rgba)
    gif_rgb = _rgba_to_gif_frame(rgba[:, :, :3])
    assert (
        gif_img.size == (rgba.shape[1], rgba.shape[0]) and gif_rgb.size == gif_img.size
    )
    with pytest.raises(ValueError, match="Expected"):
        _rgba_to_gif_frame(np.zeros((4, 4), dtype=np.uint8))

    b64 = _rgba_to_png_b64(rgba)
    decoded = base64.b64decode(b64)
    assert decoded[:8] == b"\x89PNG\r\n\x1a\n"
    with Image.open(io.BytesIO(decoded)) as png_img:
        assert png_img.size == (rgba.shape[1], rgba.shape[0])
        loaded_rgba = np.asarray(png_img.convert("RGBA"), dtype=np.uint8)
        assert np.array_equal(loaded_rgba, rgba)
    with pytest.raises(ValueError, match="Expected"):
        _rgba_to_png_b64(np.zeros((4, 4), dtype=np.uint8))

    # Native Rust GIF writer & Pillow GIF writer + validation errors
    f2 = np.clip(rgba.astype(np.int16) - 10, 0, 255).astype(np.uint8)
    gif_rust = _write_gif_from_rgba([rgba, f2], tmp_path / "rust.gif", fps=10, loop=0)
    assert gif_rust.exists() and gif_rust.read_bytes()[:6] in (b"GIF87a", b"GIF89a")
    gif_pil = _write_gif_from_rgba_pillow(
        [rgba, f2], tmp_path / "pil.gif", fps=10, loop=2
    )
    assert gif_pil.exists() and gif_pil.read_bytes()[:6] in (b"GIF87a", b"GIF89a")

    with pytest.raises(ValueError, match="fps"):
        _write_gif_from_rgba([rgba], tmp_path / "bad.gif", fps=0)
    with pytest.raises(ValueError, match="0 frames"):
        _write_gif_from_rgba([], tmp_path / "empty.gif", fps=10)
    with pytest.raises(ValueError, match="fps"):
        _write_gif_from_rgba_pillow([rgba], tmp_path / "bad2.gif", fps=-1)
    with pytest.raises(ValueError, match="0 frames"):
        _write_gif_from_rgba_pillow([], tmp_path / "empty2.gif", fps=10)


def test_sphinx_ext_options_snippet_and_render_block(tmp_path: Path) -> None:
    assert _sanitize_docname("/guides/my plot.rst") == "guides_my_plot_rst"
    assert parse_formats(None) == ("svg", "pdf")
    assert parse_formats("svg, png interactive") == ("svg", "png", "html")
    assert parse_formats([("svg", 120), "pdf"]) == ("svg", "pdf")
    with pytest.raises(ValueError, match="Unknown plotato format"):
        parse_formats("bmp")
    with pytest.raises(ValueError, match="cannot be empty"):
        parse_formats("   ")
    with pytest.raises(TypeError, match="str or sequence"):
        parse_formats(123)  # type: ignore[arg-type]

    assert _validate_dpi(150) == 150.0
    with pytest.raises(TypeError):
        _validate_dpi(True)
    with pytest.raises(ValueError):
        _validate_dpi(-10)

    assert _parse_bool_flag(None) is True
    assert _parse_bool_flag("yes") is True
    assert _parse_bool_flag("false") is False
    with pytest.raises(ValueError):
        _parse_bool_flag("maybe")

    assert _parse_context_option(None) == "keep"
    assert _parse_context_option("reset") == "reset"
    assert _parse_context_option("close_figs") == "close-figs"
    with pytest.raises(ValueError):
        _parse_context_option("bogus")

    assert _parse_align_option("center") == "center"
    with pytest.raises(ValueError):
        _parse_align_option("diagonal")

    # resolve_script_path valid, missing, directory, and traversal escape
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    script_f = docs_dir / "demo.py"
    script_f.write_text(
        "fig, ax = plt.subplots()\nax.plot([0, 1], [0, 1])\n", encoding="utf-8"
    )
    assert resolve_script_path("demo.py", source_dir=docs_dir) == script_f.resolve()
    assert resolve_script_path("/demo.py", source_dir=docs_dir) == script_f.resolve()
    with pytest.raises(PlotatoDirectiveError, match="escapes"):
        resolve_script_path("../outside.py", source_dir=docs_dir)
    with pytest.raises(FileNotFoundError):
        resolve_script_path("missing.py", source_dir=docs_dir)
    subdir = docs_dir / "sub"
    subdir.mkdir()
    with pytest.raises(PlotatoDirectiveError, match="not a file"):
        resolve_script_path("sub", source_dir=docs_dir)

    # execute_plotato_snippet isolation, context persistence, close_previous_figs, plt.close()
    code1 = (
        "fig, ax = plt.subplots(refwidth=2.5)\nax.plot([0, 1], [0, 2])\nfig.show()\n"
    )
    figs1, ns = execute_plotato_snippet(code1, rcparams={"font.size": 11.0})
    assert len(figs1) == 1
    figs2, ns = execute_plotato_snippet("ax.plot([0, 1], [2, 0])\n", namespace=ns)
    assert len(figs2) == 1
    figs3, ns = execute_plotato_snippet(
        "x = 42\n", namespace=ns, close_previous_figs=True
    )
    assert len(figs3) == 0
    figs4, _ = execute_plotato_snippet("fig, ax = plt.subplots()\nplt.close(fig)\n")
    assert len(figs4) == 0

    # render_plotato_block fresh render, cache hit, interactive html embed, and error capture
    out_dir = tmp_path / "out"
    res1 = render_plotato_block(
        code1,
        output_dir=out_dir,
        docname="guide/intro",
        formats=("svg", "png"),
        dpi=96.0,
    )
    assert res1.ok is True and res1.cached is False and len(res1.artifacts) == 1
    assert "svg" in res1.artifacts[0].files and res1.artifacts[0].files["svg"].exists()
    assert "png" in res1.artifacts[0].files and res1.artifacts[0].files["png"].exists()

    # Second identical call hits disk cache
    res2 = render_plotato_block(
        code1,
        output_dir=out_dir,
        docname="guide/intro",
        formats=("svg", "png"),
        dpi=96.0,
    )
    assert res2.ok is True and res2.cached is True

    # Interactive HTML embed render
    res_int = render_plotato_block(
        code1,
        output_dir=out_dir,
        docname="guide/inter",
        formats=("svg", "html"),
        interactive=True,
    )
    assert res_int.ok is True and res_int.interactive is True

    # Error handling when fail_on_error=False vs True
    res_err = render_plotato_block(
        "raise RuntimeError('boom')",
        output_dir=out_dir,
        docname="guide/err",
        formats=("svg",),
        fail_on_error=False,
    )
    assert res_err.ok is False and "boom" in (res_err.error_message or "")
    with pytest.raises(PlotatoDirectiveError):
        render_plotato_block(
            "raise RuntimeError('boom2')",
            output_dir=out_dir,
            docname="guide/err2",
            formats=("svg",),
            fail_on_error=True,
        )
