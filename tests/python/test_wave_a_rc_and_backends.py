"""Tests for Wave A expanded rc catalog, synchronized rc views, user rc loading, and pluggable backends."""

from __future__ import annotations

import json
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plotato as mp
from plotato import backends
from plotato.rc import RcConfigurator, load_user_rc, rc, rc_matplotlib, rc_ultraplot


@pytest.fixture(autouse=True)
def _clean_rc_and_backend() -> Any:
    """Restore rc and active backend state around each test."""
    prev_backend = backends.get_backend()
    rc.reset()
    backends.set_backend("wgpu")
    rc._explicit.discard("backend")
    try:
        yield
    finally:
        rc.reset()
        if prev_backend in backends.list_backends():
            backends.set_backend(prev_backend)
        else:
            backends.set_backend("wgpu")
        rc._explicit.discard("backend")


def _make_sample_figure() -> mp.Figure:
    fig, ax = mp.subplots(1, 1, size_in=(3.0, 2.0))
    x = np.linspace(0.0, 2.0 * np.pi, 32)
    ax.plot(x, np.sin(x), label="sin")
    ax.format(xlabel="x", ylabel="y", title="Wave A Test")
    return fig


# ---------------------------------------------------------------------------
# 1. Expanded rc catalog & backward compatibility
# ---------------------------------------------------------------------------


def test_rc_catalog_exceeds_450_authentic_keys() -> None:
    assert len(rc) >= 450
    assert len(rc.defaults) >= 450

    expected_categories = [
        # Axes & 3D axes
        "axes.edgecolor",
        "axes.linewidth",
        "axes.spines.top",
        "axes.autolimit_mode",
        "axes.alpha",
        "axes3d.grid",
        # Ticks
        "tick.len",
        "tick.dir",
        "tick.width",
        "xtick.labelsize",
        "xtick.major.size",
        "xtick.minor.visible",
        "ytick.labelsize",
        "ytick.major.size",
        "ytick.minor.visible",
        # Grids
        "grid",
        "grid.alpha",
        "grid.color",
        "grid.width",
        "grid.style",
        "gridminor",
        "gridminor.alpha",
        "gridminor.width",
        # Lines & patches
        "linewidth",
        "lines.linestyle",
        "lines.marker",
        "lines.antialiased",
        "patch.linewidth",
        "patch.facecolor",
        # Fonts & mathtext
        "font.family",
        "font.size",
        "font.sans-serif",
        "font.monospace",
        "mathtext.fontset",
        "mathtext.default",
        # Legend & colorbar
        "legend.frameon",
        "legend.fontsize",
        "legend.columnspacing",
        "colorbar.width",
        "colorbar.pad",
        "colorbar.extend",
        "colorbar.frameon",
        # Figure, savefig & subplots
        "figure.facecolor",
        "figure.figsize",
        "figure.titlesize",
        "savefig.dpi",
        "savefig.format",
        "savefig.transparent",
        "subplots.innerpad",
        "subplots.outerpad",
        "subplots.share",
        # Titles, abc, geo, polar, plot types, meta, cycle, cmap, backend, inlineformat
        "title.size",
        "title.pad",
        "abc",
        "abcloc",
        "abc.size",
        "geo.extent",
        "geo.round",
        "polaraxes.grid",
        "image.cmap",
        "image.interpolation",
        "contour.algorithm",
        "contour.corner_mask",
        "boxplot.notch",
        "boxplot.showfliers",
        "errorbar.capsize",
        "hist.bins",
        "scatter.marker",
        "date.autoformatter.day",
        "meta.color",
        "meta.linewidth",
        "cycle",
        "cmap",
        "cmap.diverging",
        "backend",
        "inlineformat",
    ]
    missing = [k for k in expected_categories if k not in rc]
    assert missing == [], f"Missing expected rc keys: {missing}"


def test_rc_preserves_plotato_shipped_defaults() -> None:
    assert rc["theme"] == "ultraplot"
    assert rc["dpi"] == 150.0
    assert rc["font.size"] == 9.0
    assert rc["cmap"] == "Fire"
    assert rc["cycle"] == "colorblind"
    assert rc["grid"] is True
    assert rc["abc"] is False
    assert rc["abcloc"] == "l"
    assert rc["linewidth"] == 1.5
    assert rc["facecolor"] == "#FFFFFF"
    assert rc["refwidth"] == 2.7
    assert rc["backend"] == "wgpu"
    assert rc["inlineformat"] is None


def test_rc_propagation_between_unified_and_per_axis_keys() -> None:
    rc["tick.dir"] = "in"
    assert rc["xtick.direction"] == "in"
    assert rc["ytick.direction"] == "in"

    rc["tick.labelcolor"] = "#123456"
    assert rc["xtick.labelcolor"] == "#123456"
    assert rc["ytick.labelcolor"] == "#123456"

    rc["grid.width"] = 1.25
    assert rc["grid.linewidth"] == pytest.approx(1.25)

    rc["grid.linestyle"] = "--"
    assert rc["grid.style"] == "--"


# ---------------------------------------------------------------------------
# 2. Synchronized rc_matplotlib and rc_ultraplot views
# ---------------------------------------------------------------------------


def test_rc_matplotlib_and_rc_ultraplot_views_live_sync() -> None:
    assert isinstance(rc_matplotlib, MutableMapping)
    assert isinstance(rc_ultraplot, MutableMapping)
    assert len(rc_matplotlib) >= 300
    assert len(rc_ultraplot) >= 350
    assert rc.rc_matplotlib is rc_matplotlib
    assert rc.rc_ultraplot is rc_ultraplot

    # Domain isolation
    assert "abc" in rc_ultraplot
    assert "abc" not in rc_matplotlib
    assert "axes.spines.top" in rc_matplotlib
    assert "axes.spines.top" not in rc_ultraplot

    with pytest.raises(KeyError):
        _ = rc_matplotlib["abc"]
    with pytest.raises(KeyError):
        _ = rc_ultraplot["axes.spines.top"]

    # Mutate rc_matplotlib -> reflects in rc and rc_ultraplot
    rc_matplotlib["font.size"] = 13.5
    assert rc["font.size"] == 13.5

    rc_matplotlib["axes.titlesize"] = 16.0
    assert rc["title.size"] == 16.0
    assert rc_ultraplot["title.size"] == 16.0

    rc_matplotlib["axes.grid"] = False
    assert rc["grid"] is False
    assert rc_ultraplot["grid"] is False

    # Mutate rc_ultraplot -> reflects in rc and rc_matplotlib
    rc_ultraplot["title.size"] = 11.5
    assert rc["title.size"] == 11.5
    assert rc_matplotlib["axes.titlesize"] == 11.5

    rc_ultraplot["abc"] = "(a)"
    assert rc["abc"] == "(a)"

    # Mutate rc directly -> reflects in both views
    rc["facecolor"] = "#F7F7F7"
    assert rc_matplotlib["axes.facecolor"] == "#F7F7F7"

    # Context manager keeps views synchronized and restores on exit
    with rc.context({"font.size": 18.0, "abc": False}):
        assert rc_matplotlib["font.size"] == 18.0
        assert rc_ultraplot["abc"] is False
    assert rc_matplotlib["font.size"] == 13.5
    assert rc_ultraplot["abc"] == "(a)"

    # Helper methods on views
    assert "top" in rc_matplotlib.category("axes.spines")
    assert rc_ultraplot.find("abc") == "(a)"
    assert rc_matplotlib.find("abc") is None
    assert rc_matplotlib.fill({"fs": "font.size", "ignored": "abc"}) == {"fs": 13.5}


# ---------------------------------------------------------------------------
# 3. load_user_rc() and PLOTATO_NO_RC=1
# ---------------------------------------------------------------------------


def test_load_user_rc_precedence_and_resilience(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PLOTATO_NO_RC", raising=False)
    home = tmp_path / "home"
    cwd = tmp_path / "project"
    home.mkdir()
    cwd.mkdir()

    # Absent files -> returns [] without error
    cfg = RcConfigurator()
    assert load_user_rc(cfg, home_dir=home, cwd=cwd) == []

    # Create all four files with increasing precedence + unknown keys + comments
    (home / ".ultraplotrc").write_text(
        "# home ultraplot\nfont.size: 10.5\ncmap: Viridis\nunknown.home.key: 123\n",
        encoding="utf-8",
    )
    (home / ".plotatorc").write_text(
        "font.size: 11.5\ngrid.alpha: 0.25\n",
        encoding="utf-8",
    )
    (cwd / "ultraplotrc").write_text(
        "cmap: Plasma\nunknown_local_key: hello\n",
        encoding="utf-8",
    )
    (cwd / "plotatorc").write_text(
        "grid.alpha: 0.42\nmalformed line without colon\n",
        encoding="utf-8",
    )

    loaded = load_user_rc(cfg, home_dir=home, cwd=cwd)
    assert loaded == [
        home / ".ultraplotrc",
        home / ".plotatorc",
        cwd / "ultraplotrc",
        cwd / "plotatorc",
    ]
    assert cfg["font.size"] == 11.5
    assert cfg["cmap"] == "Plasma"
    assert cfg["grid.alpha"] == 0.42

    # PLOTATO_NO_RC=1 skips loading completely
    monkeypatch.setenv("PLOTATO_NO_RC", "1")
    cfg_no_rc = RcConfigurator()
    assert load_user_rc(cfg_no_rc, home_dir=home, cwd=cwd) == []
    assert cfg_no_rc["font.size"] == 9.0
    assert cfg_no_rc["cmap"] == "Fire"


# ---------------------------------------------------------------------------
# 4. to_theme_override() completeness & Rust Theme compatibility
# ---------------------------------------------------------------------------


def test_to_theme_override_maps_all_supported_styling_keys() -> None:
    assert rc.to_theme_override() == {}

    with rc.context(
        {
            "font.size": 11.0,
            "font.family": ["DejaVu Sans", "sans-serif"],
            "title.size": 13.0,
            "label.size": 10.5,
            "tick.labelsize": 9.5,
            "tick.len": 5.0,
            "tick.minor": False,
            "tick.dir": "in",
            "axes.linewidth": 1.1,
            "axes.edgecolor": "#222222",
            "axes.facecolor": "#FAFAFA",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.bottom": True,
            "axes.spines.left": True,
            "figure.facecolor": "#F0F0F0",
            "grid": True,
            "grid.color": "#333333",
            "grid.alpha": 0.2,
            "grid.width": 0.9,
            "gridminor": True,
            "gridminor.alpha": 0.08,
            "lines.linewidth": 2.2,
            "legend.frameon": False,
            "legend.fontsize": 8.0,
            "colorbar.width": "0.25in",
            "colorbar.pad": 1.5,
            "cycle": "ggplot",
            "cmap": "Viridis",
            "cmap.diverging": "RdBu",
        }
    ):
        ov = rc.to_theme_override()
        assert ov["font_size"] == pytest.approx(11.0)
        assert ov["font_family"] == "DejaVu Sans, sans-serif"
        assert ov["title_size"] == pytest.approx(13.0)
        assert ov["label_size"] == pytest.approx(10.5)
        assert ov["tick_label_size"] == pytest.approx(9.5)
        assert ov["tick_major_size"] == pytest.approx(5.0)
        assert ov["tick_minor_visible"] is False
        assert ov["tick_direction"] == "in"
        assert ov["axes_linewidth"] == pytest.approx(1.1)
        assert ov["axes_edgecolor"] == "#222222"
        assert ov["axes_facecolor"] == "#FAFAFA"
        assert ov["spines_top"] is False
        assert ov["spines_right"] is False
        assert ov["spines_bottom"] is True
        assert ov["spines_left"] is True
        assert ov["figure_facecolor"] == "#F0F0F0"
        assert ov["axes_grid"] is True
        assert ov["grid_color"] == "#333333"
        assert ov["grid_alpha"] == pytest.approx(0.2)
        assert ov["grid_linewidth"] == pytest.approx(0.9)
        assert ov["axes_grid_minor"] is True
        assert ov["grid_minor_alpha"] == pytest.approx(0.08)
        assert ov["line_width"] == pytest.approx(2.2)
        assert ov["legend_frameon"] is False
        assert ov["legend_font_size"] == pytest.approx(8.0)
        assert ov["colorbar_width_pt"] == pytest.approx(18.0)
        assert ov["colorbar_pad_em"] == pytest.approx(1.5)
        assert isinstance(ov["cycle"], str) and len(ov["cycle"]) > 0
        assert isinstance(ov["cmap_sequential"], str)
        assert isinstance(ov["cmap_diverging"], str)

        # Verify Rust FigureHandle accepts every emitted override key without error
        fig = _make_sample_figure()
        spec = json.loads(fig.to_json())
        assert spec["theme_override"]["font_size"] == pytest.approx(11.0)
        assert spec["theme_override"]["grid_linewidth"] == pytest.approx(0.9)
        svg = fig.to_svg()
        assert svg.startswith("<svg ")

    assert rc.to_theme_override() == {}


# ---------------------------------------------------------------------------
# 5. Pluggable backend registry & dispatcher
# ---------------------------------------------------------------------------


def test_builtin_backends_specs_and_switching() -> None:
    expected = [
        "wgpu",
        "cpu",
        "svg",
        "pdf",
        "typst",
        "html",
        "wasm",
        "gpui",
        "matplotlib",
    ]
    registered = backends.list_backends()
    for name in expected:
        assert name in registered

    assert backends.get_backend() == "wgpu"
    assert rc["backend"] == "wgpu"

    cpu_spec = backends.get_backend_spec("cpu")
    assert cpu_spec.name == "cpu"
    assert cpu_spec.mime_type == "image/png"
    assert cpu_spec.file_ext == ".png"
    assert cpu_spec.interactive is False
    for alias in ("cpu-raster", "tiny-skia", "skia"):
        assert backends.get_backend_spec(alias).name == "cpu"

    wgpu_spec = backends.get_backend_spec()
    assert isinstance(wgpu_spec, backends.BackendSpec)
    assert wgpu_spec.name == "wgpu"
    assert wgpu_spec.mime_type == "image/png"
    assert wgpu_spec.file_ext == ".png"
    assert wgpu_spec.interactive is False

    gpui_spec = backends.get_backend_spec("gpui")
    assert gpui_spec.interactive is True
    assert gpui_spec.file_ext is None

    # Switching updates rc["backend"] and resolves aliases
    assert backends.set_backend("typ") == "typst"
    assert backends.get_backend() == "typst"
    assert rc["backend"] == "typst"

    # backend_context restores even on exception
    with backends.backend_context("svg") as active:
        assert active == "svg"
        assert backends.get_backend() == "svg"
        assert rc["backend"] == "svg"
    assert backends.get_backend() == "typst"

    with pytest.raises(RuntimeError):
        with backends.backend_context("pdf"):
            assert backends.get_backend() == "pdf"
            raise RuntimeError("boom")
    assert backends.get_backend() == "typst"

    # Invalid backend raises ValueError
    with pytest.raises(ValueError, match="Unknown backend"):
        backends.set_backend("nonexistent_backend")


def test_register_unregister_and_render_custom_backend() -> None:
    calls: list[tuple[Any, dict[str, Any]]] = []

    def _custom_renderer(fig: Any, **kwargs: Any) -> str:
        calls.append((fig, kwargs))
        return f"custom:{type(fig).__name__}:{kwargs.get('tag', '')}"

    spec = backends.register_backend(
        "ascii",
        _custom_renderer,
        mime_type="text/plain",
        file_ext=".txt",
        interactive=False,
        description="ASCII art test renderer",
    )
    assert spec.name == "ascii"
    assert "ascii" in backends.list_backends()
    assert backends.get_backend_spec("ascii") == spec

    fig = _make_sample_figure()
    out = backends.render_figure(fig, backend="ascii", tag="ok")
    assert out == "custom:Figure:ok"
    assert len(calls) == 1

    # Unregistering active custom backend falls back cleanly to wgpu
    backends.set_backend("ascii")
    assert backends.get_backend() == "ascii"
    backends.unregister_backend("ascii")
    assert "ascii" not in backends.list_backends()
    assert backends.get_backend() == "wgpu"
    assert rc["backend"] == "wgpu"

    with pytest.raises(ValueError, match="Unknown backend"):
        backends.unregister_backend("ascii")


def test_render_figure_across_all_builtin_backends() -> None:
    fig = _make_sample_figure()

    png_bytes = backends.render_figure(fig, backend="wgpu")
    assert isinstance(png_bytes, bytes)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    cpu_png_bytes = backends.render_figure(fig, backend="cpu")
    assert isinstance(cpu_png_bytes, bytes)
    assert cpu_png_bytes[:8] == b"\x89PNG\r\n\x1a\n"

    svg_str = backends.render_figure(fig, backend="svg")
    assert isinstance(svg_str, str)
    assert "<svg " in svg_str

    pdf_bytes = backends.render_figure(fig, backend="pdf")
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")

    typst_str = backends.render_figure(fig, backend="typst")
    assert isinstance(typst_str, str)
    assert len(typst_str) > 0

    html_str = backends.render_figure(fig, backend="html")
    assert isinstance(html_str, str)
    assert "<html" in html_str.lower()

    wasm_str = backends.render_figure(fig, backend="wasm")
    assert isinstance(wasm_str, str)
    assert "<html" in wasm_str.lower()

    mpl_png = backends.render_figure(fig, backend="matplotlib")
    assert isinstance(mpl_png, bytes)
    assert mpl_png[:8] == b"\x89PNG\r\n\x1a\n"

    mpl_svg = backends.render_figure(fig, backend="matplotlib", format="svg")
    assert isinstance(mpl_svg, str)
    assert "<svg" in mpl_svg

    # GPUI dispatch passes window=True to fig.show
    shown: list[dict[str, Any]] = []

    class _DummyGpuiFig:
        def show(self, **kwargs: Any) -> str:
            shown.append(kwargs)
            return "gpui-ok"

    assert (
        backends.render_figure(_DummyGpuiFig(), backend="gpui", title="Preview")
        == "gpui-ok"
    )
    assert shown == [{"window": True, "title": "Preview"}]
