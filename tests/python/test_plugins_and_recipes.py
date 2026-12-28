"""End-to-end tests for Python DisplayList, PlotRecipe, and unified plotato.plugins."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import plotato as plt
import pytest
from plotato import (
    BasePlotRecipe,
    BaseScale,
    CoordSpace,
    DisplayList,
    DisplayRect,
    FillStyle,
    PlotRecipe,
    PluginAPI,
    PluginLoadResult,
    PowerScale,
    RecipeContext,
    StrokeStyle,
    TextStyle,
)
from plotato import plugins as _plugins_mod


class _PhasePortraitGlyphRecipe(BasePlotRecipe):
    """Multi-primitive scientific recipe exercising every DisplayList command."""

    label = "Phase Glyph"
    zorder = 4

    def __init__(self, phase_deg: float = 20.0) -> None:
        self.phase_deg = float(phase_deg)

    def legend_color(self, ctx: RecipeContext) -> str:
        return ctx.cycle_color(0)

    def emit(self, ctx: RecipeContext) -> DisplayList:
        dl = DisplayList()
        primary = ctx.cycle_color(0)
        accent = "#dc2626"
        ink = "#111827"

        # 1. AxesFraction RGBA8 raster inset
        inset_rgba = np.zeros((4, 4, 4), dtype=np.uint8)
        for r in range(4):
            for c in range(4):
                inset_rgba[r, c] = [220 - r * 15, 232 - c * 12, 248, 160]
        with dl.group(id="inset_backdrop", zorder=-2, clip_on=True):
            dl.raster(
                DisplayRect(0.04, 0.04, 0.24, 0.24),
                inset_rgba,
                alpha=0.9,
                interpolation="nearest",
                space=CoordSpace.AXES_FRACTION,
            )

        # 2. Data-space RGBA8 raster patch
        tile_rgba = np.array(
            [
                [[230, 170, 50, 230], [50, 170, 230, 230]],
                [[50, 170, 230, 230], [230, 170, 50, 230]],
            ],
            dtype=np.uint8,
        )
        dl.raster(DisplayRect(0.5, 0.5, 1.8, 1.8), tile_rgba, space="data")

        # 3. Polygon with interior hole and diagonal hatch
        dl.polygon(
            [[0.6, 5.4], [3.6, 5.4], [3.6, 8.6], [0.6, 8.6]],
            holes=[[[1.4, 6.2], [2.8, 6.2], [2.8, 7.8], [1.4, 7.8]]],
            fill=FillStyle(color="#0ea5e9", alpha=0.6, hatch="/"),
            stroke=StrokeStyle(color=ink, width_pt=1.0),
        )

        # 4. PointsOffsetFromData glyph group (circle, solid+annular wedges, arc, text)
        anchor = CoordSpace.points_offset(5.0, 5.0)
        p0 = self.phase_deg
        with dl.group(id="phase_glyph", zorder=5, clip_on=True):
            dl.circle(
                0.0,
                0.0,
                20.0,
                facecolor="#ffffff",
                edgecolor=ink,
                linewidth=1.3,
                space=anchor,
            )
            dl.wedge(0.0, 0.0, 20.0, p0, p0 + 90.0, facecolor=accent, space=anchor)
            dl.wedge(
                0.0,
                0.0,
                20.0,
                p0 + 180.0,
                p0 + 270.0,
                inner_radius=6.0,
                facecolor=accent,
                edgecolor=ink,
                linewidth=0.7,
                alpha=0.85,
                space=anchor,
            )
            dl.arc(
                0.0,
                0.0,
                26.0,
                p0 - 30.0,
                p0 + 30.0,
                stroke=StrokeStyle(
                    color=primary, width_pt=1.2, cap="round", join="round"
                ),
                space=anchor,
            )
            dl.text(
                0.0,
                30.0,
                "Phase 20",
                style=TextStyle(font_size_pt=8.5, color=ink, bold=True, va="bottom"),
                space=anchor,
            )

        # 5. Dashed polyline with NaN pen-up break
        dl.polyline(
            [[1.0, 2.5], [3.8, 4.1], [np.nan, np.nan], [6.2, 5.9], [9.2, 7.7]],
            stroke=StrokeStyle(color=primary, width_pt=1.5, dashes=(5.0, 3.0)),
        )

        # 6. Clipped rectangle + AxesFraction label
        with dl.clip(DisplayRect(6.5, 1.0, 2.5, 2.4)):
            dl.rect(6.0, 0.5, 3.5, 3.5, facecolor=accent, edgecolor=ink, alpha=0.45)
        dl.text(
            0.95,
            0.92,
            "Plugin Parity",
            fontsize=8.0,
            color=ink,
            italic=True,
            ha="right",
            va="top",
            space="axes_fraction",
        )

        dl.bounds_override((0.0, 10.0), (0.0, 10.0))
        return dl


@pytest.fixture(autouse=True)
def _clean_plugin_registries() -> Any:
    """Restore plugin registries after each test to prevent cross-test leakage."""
    orig_loaded = dict(_plugins_mod._LOADED_GROUPS)
    yield
    for name in list(_plugins_mod._RECIPE_REGISTRY):
        plt.unregister_recipe(name)
    for name in list(_plugins_mod._CUSTOM_SCALE_NAMES):
        plt.unregister_scale(name)
    for name in list(_plugins_mod._PROJECTION_REGISTRY):
        plt.unregister_projection(name)
    for name in list(_plugins_mod._CONTROL_REGISTRY):
        plt.unregister_control(name)
    from plotato.colors import _CUSTOM_CMAPS

    for name in list(_plugins_mod._CUSTOM_COLORMAP_NAMES):
        _CUSTOM_CMAPS.pop(name, None)
    _plugins_mod._CUSTOM_COLORMAP_NAMES.clear()
    _plugins_mod._LOADED_GROUPS.clear()
    _plugins_mod._LOADED_GROUPS.update(orig_loaded)


def test_custom_recipe_renders_across_all_six_output_targets(tmp_path: Path) -> None:
    """Custom DisplayList PlotRecipe renders across SVG, PDF, Typst, PNG, 300-DPI TIFF, and HTML."""
    from PIL import Image

    plt.register_recipe(
        "phase_portrait_glyph", _PhasePortraitGlyphRecipe, overwrite=True
    )
    plt.register_control(
        "range_knob",
        js_factory='function(container, ctrl, api) { container.setAttribute("data-knob", ctrl.id); }',
        overwrite=True,
    )

    fig, ax = plt.subplots(figsize=(5.6, 4.2))
    handle = ax.plot_recipe("phase_portrait_glyph", phase_deg=20.0)
    assert handle.label == "Phase Glyph"
    ax.format(
        title="Recipe 6-Target Parity",
        xlabel="Coordinate ($x$)",
        ylabel="Coordinate ($y$)",
    )
    ax.legend(loc="ur")
    fig.add_custom_control(
        "gain_knob",
        "range_knob",
        label="Gain",
        value=1.25,
        config={"min": 0.0, "max": 4.0, "step": 0.25},
    )

    # 1. SVG
    svg = fig.to_svg()
    assert svg.startswith("<svg") and svg.strip().endswith("</svg>")
    assert "<circle " in svg
    assert "<image " in svg
    assert "dl-clip-" in svg
    assert 'data-dl-group="phase_glyph"' in svg
    assert "Phase 20" in svg
    assert "Plugin Parity" in svg

    # 2. PDF
    pdf = fig.to_pdf()
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1_000

    # 3. Typst
    typst = fig.to_typst()
    assert "#set page(" in typst
    assert "Phase 20" in typst
    assert "Plugin Parity" in typst

    # 4. PNG (150 DPI)
    png_bytes = fig.to_png(dpi=150)
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    png_img = np.asarray(Image.open(io.BytesIO(png_bytes)).convert("RGBA"))
    assert png_img.shape[0] > 200 and png_img.shape[1] > 200
    colored_px = int(np.sum(np.any(png_img[:, :, :3] < 245, axis=-1)))
    assert colored_px > (png_img.shape[0] * png_img.shape[1]) // 50

    # 5. TIFF (300 DPI)
    tiff_path = tmp_path / "recipe_output.tiff"
    fig.save(tiff_path, dpi=300)
    tiff_raw = tiff_path.read_bytes()
    assert tiff_raw[:4] in (b"II*\x00", b"MM\x00*")
    with Image.open(tiff_path) as tif:
        dpi_info = tif.info.get("dpi", (0, 0))
        assert abs(float(dpi_info[0]) - 300.0) < 1.5
        tif_arr = np.asarray(tif.convert("RGBA"))
    assert (
        int(np.sum(np.any(tif_arr[:, :, :3] < 245, axis=-1)))
        > (tif_arr.shape[0] * tif_arr.shape[1]) // 50
    )

    # 6. Interactive HTML + embed fragment with custom control JS plugin registration
    html = fig.to_html()
    assert html.startswith("<!doctype html>")
    assert "<svg" in html
    assert "Phase 20" in html
    assert 'window.__plotatoRegisterControl("range_knob"' in html
    assert '"plugin_kind":"range_knob"' in html or '"plugin_kind": "range_knob"' in html

    embed = fig.to_embed_html()
    assert '<div class="plotato-embed"' in embed
    assert 'window.__plotatoRegisterControl("range_knob"' in embed
    spec = fig.interactive_spec()
    assert spec is not None
    assert any(
        c.get("kind") == "custom" and c.get("plugin_kind") == "range_knob"
        for c in spec.get("controls", [])
    )


def test_zero_copy_raster_fast_path_and_callable_recipe() -> None:
    """Single-raster DisplayList uses zero-copy PyReadonlyArray3 fast path; callables work."""
    rgba = np.zeros((12, 16, 4), dtype=np.uint8)
    rgba[:, :, 0] = 40
    rgba[:, :, 1] = 140
    rgba[:, :, 2] = 220
    rgba[:, :, 3] = 255

    dl = DisplayList().raster(
        DisplayRect(1.0, 2.0, 4.0, 3.0), rgba, interpolation="nearest"
    )
    assert dl._fast_raster is not None

    fig, ax = plt.subplots()
    ax.add_display_list(dl, label="Fast Raster", legend_color="#288cdc")
    ax.add_recipe(
        lambda ctx: DisplayList().rect(0.5, 0.5, 2.0, 1.5, facecolor=ctx.cycle_color()),
        label="Lambda Recipe",
    )
    svg = fig.to_svg()
    assert "<image " in svg
    assert isinstance(_PhasePortraitGlyphRecipe(), PlotRecipe)


def test_display_list_validation_rejects_invalid_specs() -> None:
    """Both Python validate() and Rust add_display_list_json reject invalid DisplayLists."""
    # Unbalanced PopClip
    bad_pop = DisplayList().pop_clip()
    with pytest.raises(ValueError, match="PopClip"):
        bad_pop.validate()

    # Unclosed PushClip
    bad_push = DisplayList().push_clip(DisplayRect(0.0, 0.0, 2.0, 2.0))
    with pytest.raises(ValueError, match="PushClip"):
        bad_push.validate()

    # Negative circle radius
    bad_circle = DisplayList().circle(1.0, 1.0, -3.0, facecolor="#2563eb")
    with pytest.raises(ValueError, match="radius"):
        bad_circle.validate()

    # Non-finite rect
    bad_rect = DisplayList().rect(float("nan"), 0.0, 1.0, 1.0, facecolor="#2563eb")
    with pytest.raises(ValueError, match="finite"):
        bad_rect.validate()

    # Direct Rust-side validation rejects unbalanced clip & raster length mismatch
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="PopClip"):
        fig._handle.add_display_list_json(ax._id, json.dumps({"commands": ["PopClip"]}))

    bad_raster_payload = json.dumps(
        {
            "commands": [
                {
                    "Raster": {
                        "rect": {"x": 0.0, "y": 0.0, "width": 1.0, "height": 1.0},
                        "width": 2,
                        "height": 2,
                        "rgba": [255, 0, 0, 255],
                    }
                }
            ]
        }
    )
    with pytest.raises(ValueError, match="rgba"):
        fig._handle.add_display_list_json(ax._id, bad_raster_payload)


def test_custom_scale_projection_colormap_and_list_plugins() -> None:
    """Unified register_{scale,projection,colormap,control,recipe} wire cleanly into Plotato."""

    class SqrtCustomScale(BaseScale):
        name = "sqrt_custom"

        def to_plotato_spec(self) -> dict[str, Any]:
            return PowerScale(0.5).to_plotato_spec()

    plt.register_scale("sqrt_custom", SqrtCustomScale)
    assert "sqrt_custom" in plt.list_scales()
    assert isinstance(plt.Scale("sqrt_custom"), SqrtCustomScale)
    with pytest.raises(ValueError, match="already registered"):
        plt.register_scale("sqrt_custom", SqrtCustomScale)

    called: dict[str, Any] = {}

    def _smith_custom(ax: Any, **proj_kw: Any) -> None:
        called["proj_kw"] = dict(proj_kw)
        ax.format(xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), title="Custom Smith")

    plt.register_projection("smith_custom", _smith_custom, aspect=1.0)
    assert "smith_custom" in plt.list_projections()

    plt.register_colormap("aurora_custom", ["#081c15", "#1b4332", "#40916c", "#d8f3dc"])
    cmap = plt.Colormap("aurora_custom")
    assert cmap.base_name == "aurora_custom"

    fig, ax = plt.subplots(proj="smith_custom")
    assert "proj_kw" in called
    ax.format(xscale="sqrt_custom")
    grid = np.linspace(0.0, 1.0, 16).reshape(4, 4)
    ax.imshow(grid, cmap="aurora_custom")
    svg = fig.to_svg()
    assert "Custom Smith" in svg

    summary = plt.list_plugins()
    assert "sqrt_custom" in summary["scales"]
    assert "smith_custom" in summary["projections"]
    assert "aurora_custom" in summary["colormaps"]


def test_lazy_entry_points_discovery_and_zero_cold_start_overhead(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fresh `import plotato` does zero entry_point scans; first cache miss triggers lazy load."""
    # 1. Prove zero cold-start entry_points scan on fresh `import plotato`
    probe = (
        "import importlib.metadata as m\n"
        "def _boom(*a, **kw): raise AssertionError('entry_points called during import!')\n"
        "m.entry_points = _boom\n"
        "import plotato\n"
        "assert hasattr(plotato, 'load_plugins')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Fresh import scanned entry_points: {proc.stderr}"

    # 2. Mock importlib.metadata.entry_points with callable, module, and failing plugins
    _plugins_mod._LOADED_GROUPS.clear()

    def _ep_register(api: PluginAPI) -> None:
        api.register_recipe(
            "ep_box_recipe",
            lambda: DisplayList().rect(0.5, 0.5, 3.0, 2.0, facecolor="#10b981"),
            overwrite=True,
        )
        api.register_scale("ep_cube_scale", lambda: PowerScale(3.0), overwrite=True)
        api.register_projection(
            "ep_custom_proj",
            lambda ax, **kw: ax.format(title="EP Projection"),
            overwrite=True,
        )
        api.register_colormap(
            "ep_aurora", ["#1e1b4b", "#4f46e5", "#a5b4fc"], overwrite=True
        )
        api.register_control(
            "ep_widget",
            js_factory="function(el, c, api) { el.dataset.ep = c.id; }",
            overwrite=True,
        )

    mod_plugin = types.SimpleNamespace(
        register_plotato_plugin=lambda api: api.register_recipe(
            "ep_mod_recipe",
            lambda: DisplayList().circle(2.0, 2.0, 1.0, facecolor="#f59e0b"),
            overwrite=True,
        )
    )

    class _FakeEntryPoint:
        def __init__(self, name: str, value: str, loader: Any) -> None:
            self.name = name
            self.value = value
            self._loader = loader

        def load(self) -> Any:
            return self._loader()

    scan_calls = 0

    def _fake_entry_points(*, group: str = "") -> list[Any]:
        nonlocal scan_calls
        scan_calls += 1
        if group != "plotato.plugins":
            return []
        return [
            _FakeEntryPoint("good_fn", "fake_pkg:register", lambda: _ep_register),
            _FakeEntryPoint("good_mod", "fake_mod", lambda: mod_plugin),
            _FakeEntryPoint(
                "broken_plugin",
                "broken:init",
                lambda: (_ for _ in ()).throw(RuntimeError("boom from plugin")),
            ),
        ]

    monkeypatch.setattr(
        _plugins_mod.importlib.metadata, "entry_points", _fake_entry_points
    )

    # Cache miss on plot_recipe triggers lazy discovery exactly once
    _fig, ax = plt.subplots()
    ax.plot_recipe("ep_box_recipe")
    assert scan_calls == 1

    # Subsequent lookups reuse cached plugin discovery without rescanning
    ax.plot_recipe("ep_mod_recipe")
    assert isinstance(plt.Scale("ep_cube_scale"), PowerScale)
    assert plt.Colormap("ep_aurora").base_name == "ep_aurora"
    fig2, _ax2 = plt.subplots(proj="ep_custom_proj")
    assert "EP Projection" in fig2.to_svg()
    assert scan_calls == 1

    # Explicit load_plugins returns isolated PluginLoadResult records including broken plugin
    res = plt.load_plugins()
    assert (
        isinstance(res["good_fn"], PluginLoadResult) and res["good_fn"].loaded is True
    )
    assert res["good_mod"].loaded is True
    assert res["broken_plugin"].loaded is False
    assert (
        res["broken_plugin"].error is not None
        and "boom from plugin" in res["broken_plugin"].error
    )

    # Force reload triggers a fresh scan
    plt.load_plugins(force=True)
    assert scan_calls == 2
