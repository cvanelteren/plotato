"""Tests for Plotato v0.4.0 notebook MIME display and `%plotato` IPython magic."""

from __future__ import annotations

import struct
import sys
import types
from collections.abc import Iterator

import numpy as np
import pytest

import plotato as mp
from plotato.magic import (
    handle_plotato_magic,
    load_ipython_extension,
    try_auto_register_magic,
)


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    return struct.unpack(">II", png_bytes[16:24])


@pytest.fixture(autouse=True)
def _restore_display_and_rc_state() -> Iterator[None]:
    """Ensure every test starts and ends with clean rc/display/backend state."""
    had_inlineformat = "inlineformat" in mp.rc
    prev_inlineformat = mp.rc.get("inlineformat")
    had_explicit_dpi = mp.rc.is_explicit("dpi")
    prev_dpi = mp.rc["dpi"]
    prev_show_mode = mp.get_show_mode()
    prev_nb_fmt = mp.get_notebook_format()
    prev_backend = mp.get_backend()

    mp.rc.pop("inlineformat", None)
    mp.rc.reset()
    mp.set_show_mode("auto")
    mp.set_notebook_format("auto")
    mp.set_backend("auto")
    try:
        yield
    finally:
        mp.rc.reset()
        if had_inlineformat:
            mp.rc["inlineformat"] = prev_inlineformat
        if had_explicit_dpi:
            mp.rc["dpi"] = prev_dpi
        mp.set_show_mode(prev_show_mode)
        mp.set_notebook_format(prev_nb_fmt)
        mp.set_backend(prev_backend)


def _sample_figure(
    size_in: tuple[float, float] = (4.0, 3.0), dpi: float | None = None
) -> mp.Figure:
    kw = {"size_in": size_in}
    if dpi is not None:
        kw["dpi"] = dpi
    fig, ax = mp.subplots(1, 1, **kw)
    x = np.linspace(0.0, 6.28, 40)
    ax.plot(x, np.sin(x), label="sin(x)")
    ax.format(xlabel="x", ylabel="y", title="Notebook Test")
    return fig


def test_repr_svg_png_html_consistency() -> None:
    fig = _sample_figure(size_in=(4.0, 3.0))

    svg = fig._repr_svg_()
    assert isinstance(svg, str)
    assert svg.startswith("<svg ")
    assert svg == fig.to_svg()

    png = fig._repr_png_()
    assert isinstance(png, bytes)
    assert _png_dimensions(png) == (600, 450)
    assert png == fig.to_png(dpi=150.0)

    mp.rc["dpi"] = 100.0
    png_100 = fig._repr_png_()
    assert _png_dimensions(png_100) == (400, 300)

    assert fig._repr_html_() is None
    mp.rc["inlineformat"] = "html"
    html = fig._repr_html_()
    assert isinstance(html, str)
    assert html.lstrip().startswith('<div class="plotato-embed"')
    assert "<!doctype" not in html.lower()
    assert "<html" not in html.lower()
    assert 'data-mp-root="1"' in html
    assert html.rstrip().endswith("</div>")


def test_repr_mimebundle_svg_png_html_modes() -> None:
    fig = _sample_figure(size_in=(3.0, 2.0))

    # Default (no rc['inlineformat'] set): offers SVG, PNG, and text/plain
    default_bundle = fig._repr_mimebundle_()
    assert isinstance(default_bundle, dict)
    assert "image/svg+xml" in default_bundle
    assert default_bundle["image/svg+xml"].startswith("<svg ")
    assert default_bundle["text/plain"] == repr(fig)

    # Explicit "svg"
    mp.rc["inlineformat"] = "svg"
    b_svg = fig._repr_mimebundle_()
    assert isinstance(b_svg, dict)
    assert set(b_svg.keys()) == {"image/svg+xml", "text/plain"}
    assert b_svg["image/svg+xml"] == fig._repr_svg_()
    assert b_svg["text/plain"] == repr(fig)

    # Explicit "png"
    mp.rc["inlineformat"] = "png"
    b_png = fig._repr_mimebundle_()
    assert isinstance(b_png, dict)
    assert set(b_png.keys()) == {"image/png", "text/plain"}
    assert _png_dimensions(b_png["image/png"]) == (450, 300)
    assert b_png["text/plain"] == repr(fig)

    # Explicit "html", "wasm", and "interactive" aliases
    for html_fmt in ("html", "wasm", "interactive"):
        mp.rc["inlineformat"] = html_fmt
        b_html = fig._repr_mimebundle_()
        assert isinstance(b_html, dict)
        assert set(b_html.keys()) == {"text/html", "text/plain"}
        assert b_html["text/html"].lstrip().startswith('<div class="plotato-embed"')
        assert "<!doctype" not in b_html["text/html"].lower()
        assert b_html["text/plain"] == repr(fig)


@pytest.mark.parametrize("fmt", ["retina", "png2x"])
def test_repr_mimebundle_retina_and_png2x(fmt: str) -> None:
    fig = _sample_figure(size_in=(4.0, 3.0))
    mp.rc["inlineformat"] = fmt

    # Default 150 DPI -> 2x render = 300 DPI (1200x900), metadata = 1x logical (600x450)
    res = fig._repr_mimebundle_()
    assert isinstance(res, tuple) and len(res) == 2
    bundle, metadata = res
    assert set(bundle.keys()) == {"image/png", "text/plain"}
    assert bundle["text/plain"] == repr(fig)
    assert _png_dimensions(bundle["image/png"]) == (1200, 900)
    assert metadata == {"image/png": {"width": 600, "height": 450}}

    # Optional dpi argument overrides rc/figure dpi
    bundle_100, meta_100 = fig._repr_mimebundle_(dpi=100.0)
    assert _png_dimensions(bundle_100["image/png"]) == (800, 600)
    assert meta_100 == {"image/png": {"width": 400, "height": 300}}

    # rc["dpi"] is also honored when dpi arg is omitted
    mp.rc["dpi"] = 120.0
    bundle_120, meta_120 = fig._repr_mimebundle_()
    assert _png_dimensions(bundle_120["image/png"]) == (960, 720)
    assert meta_120 == {"image/png": {"width": 480, "height": 360}}


def test_repr_mimebundle_figure_dpi_without_rc_override() -> None:
    fig = _sample_figure(size_in=(2.0, 2.0), dpi=100.0)
    mp.rc["inlineformat"] = "retina"
    bundle, metadata = fig._repr_mimebundle_()
    assert _png_dimensions(bundle["image/png"]) == (400, 400)
    assert metadata == {"image/png": {"width": 200, "height": 200}}


def test_repr_mimebundle_include_and_exclude_spec() -> None:
    fig = _sample_figure(size_in=(3.0, 2.0))
    mp.rc["inlineformat"] = "svg"

    assert set(fig._repr_mimebundle_(include={"image/svg+xml"}).keys()) == {
        "image/svg+xml"
    }
    assert set(fig._repr_mimebundle_(include="text/plain").keys()) == {"text/plain"}
    assert set(fig._repr_mimebundle_(exclude={"text/plain"}).keys()) == {
        "image/svg+xml"
    }
    # exclude takes precedence over include per IPython spec
    assert set(
        fig._repr_mimebundle_(
            include=["image/svg+xml", "text/plain"],
            exclude=["image/svg+xml"],
        ).keys()
    ) == {"text/plain"}

    # Retina respects include/exclude and keeps metadata keys a subset of bundle keys
    mp.rc["inlineformat"] = "retina"
    b_txt, m_txt = fig._repr_mimebundle_(exclude={"image/png"})
    assert set(b_txt.keys()) == {"text/plain"}
    assert m_txt == {}

    b_only_png, m_only_png = fig._repr_mimebundle_(include={"image/png"})
    assert set(b_only_png.keys()) == {"image/png"}
    assert set(m_only_png.keys()) == {"image/png"}

    # Verify invalid inlineformat raises cleanly
    mp.rc["inlineformat"] = "bogus_format"
    with pytest.raises(ValueError, match="inlineformat"):
        fig._repr_mimebundle_()


@pytest.mark.parametrize(
    "fmt, expected",
    [
        ("auto", {"image/svg+xml", "image/png"}),
        ("retina", {"image/png"}),
        ("png", {"image/png"}),
        ("svg", {"image/svg+xml"}),
        ("html", {"text/html"}),
    ],
)
def test_ipython_respects_selected_formats(fmt: str, expected: set[str]) -> None:
    formatter = pytest.importorskip("IPython.core.formatters").DisplayFormatter()
    mp.rc["inlineformat"] = fmt
    fig = _sample_figure()
    data, _ = formatter.format(fig)
    assert set(data) == expected | {"text/plain"}
    if fmt == "auto":
        requested, _ = formatter.format(fig, include=["text/html"])
        assert set(requested) == {"text/html"}


def test_figure_result_respects_png_mode() -> None:
    formatter = pytest.importorskip("IPython.core.formatters").DisplayFormatter()
    mp.rc["inlineformat"] = "png"
    result = mp.upset([1, 2, 3], set_names=["A", "B"])
    data, _ = formatter.format(result)
    assert set(data) == {"image/png", "text/plain"}


def test_inline_show_publishes_once(monkeypatch: pytest.MonkeyPatch) -> None:
    ipython = pytest.importorskip("IPython.core.interactiveshell")
    shell = ipython.InteractiveShell.instance()
    fig = _sample_figure()
    events = []
    monkeypatch.setitem(shell.user_ns, "plotato_test_figure", fig)
    monkeypatch.setattr(
        shell.display_pub, "publish", lambda data, **kw: events.append(set(data))
    )
    monkeypatch.setattr(
        shell.displayhook,
        "write_format_data",
        lambda data, *args: events.append(set(data)),
    )
    mp.set_show_mode("inline")
    result = shell.run_cell("plotato_test_figure.show()", store_history=False)
    assert result.success
    assert events == [{"image/svg+xml", "image/png", "text/plain"}]


def test_ipython_display_formatter_integration() -> None:
    formatters = pytest.importorskip("IPython.core.formatters")
    formatter = formatters.DisplayFormatter()
    fig = _sample_figure(size_in=(3.0, 2.0))

    mp.rc["inlineformat"] = "retina"
    data, md = formatter.format(fig)
    assert "image/png" in data
    assert _png_dimensions(data["image/png"]) == (900, 600)
    assert md.get("image/png") == {"width": 450, "height": 300}

    mp.rc["inlineformat"] = "html"
    data_html, _ = formatter.format(fig)
    assert data_html["text/html"].lstrip().startswith('<div class="plotato-embed"')
    assert "<!doctype" not in data_html["text/html"].lower()


def test_magic_mode_switching_and_status(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Status with no args or "status" does not mutate state
    out_empty = handle_plotato_magic("")
    assert "backend='auto'" in out_empty
    assert "inlineformat=" in out_empty
    assert mp.get_show_mode() == "auto"

    out_status = handle_plotato_magic("status")
    assert out_status == out_empty
    captured = capsys.readouterr().out
    assert "Plotato display:" in captured

    # %plotato inline / svg -> rc['inlineformat'] = 'svg', disables auto-window
    for cmd in ("inline", "svg"):
        mp.set_show_mode("auto")
        handle_plotato_magic(cmd)
        assert mp.rc["inlineformat"] == "svg"
        assert mp.get_show_mode() == "inline"

    # %plotato png -> rc['inlineformat'] = 'png', disables auto-window
    handle_plotato_magic("png")
    assert mp.rc["inlineformat"] == "png"
    assert mp.get_show_mode() == "inline"

    # %plotato retina -> rc['inlineformat'] = 'retina', disables auto-window
    handle_plotato_magic("retina")
    assert mp.rc["inlineformat"] == "retina"
    assert mp.get_show_mode() == "inline"

    # %plotato html / interactive -> rc['inlineformat'] = 'html', disables auto-window
    for cmd in ("html", "interactive"):
        handle_plotato_magic(cmd)
        assert mp.rc["inlineformat"] == "html"
        assert mp.get_show_mode() == "inline"

    # Status reflects current inlineformat and backend
    handle_plotato_magic("wgpu-fast")
    status_after = handle_plotato_magic("status")
    assert "inlineformat='html'" in status_after
    assert "backend='wgpu-fast'" in status_after
    assert "show_mode='inline'" in status_after

    # Verify auto-window is disabled in inline modes even outside a ZMQ kernel
    launched: list[tuple[str, str | None]] = []
    import plotato.viewer as viewer_mod

    monkeypatch.setattr(
        viewer_mod,
        "launch_detached_window",
        lambda spec_json, title=None, **_kw: launched.append((spec_json, title)),
    )
    fake_ipython = types.ModuleType("IPython")
    fake_ipython.get_ipython = lambda: None  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)

    fig = _sample_figure(size_in=(2.5, 2.0))
    fig.show()
    assert launched == []

    # %plotato gpui / window re-enables GPUI interactive window mode
    for cmd in ("gpui", "window"):
        handle_plotato_magic("inline")
        handle_plotato_magic(cmd)
        assert mp.get_show_mode() == "gpui"

    fig.show(title="Window Mode", block=False)
    assert len(launched) == 1
    assert launched[0][1] == "Window Mode"

    # Unknown magic token raises ValueError
    with pytest.raises(ValueError, match="Unknown %plotato option"):
        handle_plotato_magic("unknown_display_option")


def test_magic_extension_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    registered: dict[str, object] = {}

    class _FakeShell:
        def register_magic_function(
            self, fn: object, magic_kind: str = "line", magic_name: str = ""
        ) -> None:
            registered[f"{magic_kind}:{magic_name}"] = fn

    shell = _FakeShell()
    load_ipython_extension(shell)
    assert registered["line:plotato"] is handle_plotato_magic

    registered.clear()
    fake_ipython = types.ModuleType("IPython")
    fake_ipython.get_ipython = lambda: shell  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "IPython", fake_ipython)
    assert try_auto_register_magic() is True
    assert registered["line:plotato"] is handle_plotato_magic
