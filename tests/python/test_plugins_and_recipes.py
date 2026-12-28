"""End-to-end tests for Python DisplayList, PlotRecipe, and unified plotato.plugins."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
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


def test_register_recipe_class_instantiates_zero_arg_and_parameterized() -> None:
    """Bug 1: PlotRecipe subclasses passed as classes instantiate cleanly via plot_recipe/add_recipe."""

    class ZeroArgBand(BasePlotRecipe):
        label = "Zero-Arg Band"

        def emit(self, ctx: RecipeContext) -> DisplayList:
            return DisplayList().rect(0.0, 1.0, 4.0, 2.0, facecolor=ctx.cycle_color())

    class DuckTypedBand:
        label = "Duck Band"

        def __init__(self, height: float = 1.5) -> None:
            self.height = float(height)

        def emit(self, ctx: RecipeContext) -> DisplayList:
            return DisplayList().rect(
                0.0, 0.0, 3.0, self.height, facecolor=ctx.cycle_color()
            )

    plt.register_recipe("zero_arg_band", ZeroArgBand)
    plt.register_recipe("duck_band", DuckTypedBand)

    fig, ax = plt.subplots()
    h1 = ax.plot_recipe("zero_arg_band")
    h2 = ax.plot_recipe("duck_band")
    h3 = ax.plot_recipe("duck_band", 2.5)
    h4 = ax.add_recipe(ZeroArgBand)
    assert h1.label == "Zero-Arg Band"
    assert h2.label == "Duck Band"
    assert h3.label == "Duck Band"
    assert h4.label == "Zero-Arg Band"
    assert "<svg" in fig.to_svg()


def test_plot_recipe_coerces_numpy_and_float_zorder() -> None:
    """Bug 2: numpy integral and float zorder values are preserved instead of dropped to 0."""
    plt.register_recipe(
        "zbox",
        lambda: DisplayList().rect(0.5, 0.5, 2.0, 1.5, facecolor="#2563eb"),
    )
    fig, ax = plt.subplots()
    ax.plot_recipe("zbox", zorder=np.int64(7))
    ax.plot_recipe("zbox", zorder=9.0)
    ax.add_display_list(
        DisplayList().rect(1.0, 1.0, 1.0, 1.0, facecolor="#dc2626"),
        zorder=np.int32(11),
    )

    spec = json.loads(fig.to_json())
    series = spec["axes"][0]["series"]
    zorders = [s["DisplayList"]["zorder"] for s in series]
    assert zorders == [7, 9, 11]

    with pytest.raises(TypeError, match="bool"):
        ax.plot_recipe("zbox", zorder=True)
    with pytest.raises(ValueError, match="finite"):
        ax.plot_recipe("zbox", zorder=float("nan"))


def test_load_plugins_concurrent_threads_run_entry_point_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 3: concurrent threads calling load_plugins() execute each entry point exactly once."""
    group = "plotato.plugins.concurrent_test"
    _plugins_mod._LOADED_GROUPS.pop(group, None)
    _plugins_mod._GROUP_REGISTRATIONS.pop(group, None)

    invocations = 0

    def _register(api: PluginAPI) -> None:
        nonlocal invocations
        time.sleep(0.02)
        invocations += 1
        # Default overwrite=False would fail if executed more than once concurrently
        api.register_recipe(
            "concurrent_box",
            lambda: DisplayList().rect(0.0, 0.0, 2.0, 2.0, facecolor="#0ea5e9"),
        )

    class _EP:
        name = "thread_safe_plugin"
        value = "thread_pkg:register"

        def load(self) -> Any:
            return _register

    monkeypatch.setattr(
        _plugins_mod.importlib.metadata,
        "entry_points",
        lambda *, group="": (
            [_EP()] if group == "plotato.plugins.concurrent_test" else []
        ),
    )

    barrier = threading.Barrier(4)

    def _worker() -> dict[str, PluginLoadResult]:
        barrier.wait()
        return plt.load_plugins(group=group)

    with ThreadPoolExecutor(max_workers=4) as pool:
        outcomes = list(pool.map(lambda _: _worker(), range(4)))

    assert invocations == 1
    for res in outcomes:
        assert res["thread_safe_plugin"].loaded is True
        assert res["thread_safe_plugin"].error is None
    _plugins_mod._LOADED_GROUPS.pop(group, None)
    _plugins_mod._GROUP_REGISTRATIONS.pop(group, None)


def test_load_plugins_force_reload_succeeds_with_default_overwrite_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bug 4: load_plugins(force=True) cleans tracked entries so default overwrite=False reloads succeed."""
    group = "plotato.plugins.force_test"
    _plugins_mod._LOADED_GROUPS.pop(group, None)
    _plugins_mod._GROUP_REGISTRATIONS.pop(group, None)

    loads = 0

    def _register(api: PluginAPI) -> None:
        nonlocal loads
        loads += 1
        api.register_recipe(
            "force_rec",
            lambda: DisplayList().rect(0.0, 0.0, 1.0, 1.0, facecolor="#10b981"),
        )
        api.register_scale("force_scale", lambda: PowerScale(2.0))
        api.register_projection("force_proj", lambda ax, **kw: None)
        api.register_colormap("force_cmap", ["#111827", "#f9fafb"])
        api.register_control("force_ctrl", js_factory="function(el, c, api) {}")
        api.register_backend("force_backend", lambda fig, **kw: b"ok")

    class _EP:
        name = "force_plugin"
        value = "force_pkg:register"

        def load(self) -> Any:
            return _register

    monkeypatch.setattr(
        _plugins_mod.importlib.metadata,
        "entry_points",
        lambda *, group="": [_EP()] if group == "plotato.plugins.force_test" else [],
    )

    first = plt.load_plugins(group=group)
    assert first["force_plugin"].loaded is True
    second = plt.load_plugins(group=group, force=True)
    assert second["force_plugin"].loaded is True
    assert second["force_plugin"].error is None
    assert loads == 2

    # PluginAPI.register_backend defaults to overwrite=False like all other register_* methods
    with pytest.raises(ValueError, match="already registered"):
        PluginAPI().register_backend("force_backend", lambda fig, **kw: b"dup")

    _plugins_mod._unregister_group_registrations(group)
    _plugins_mod._LOADED_GROUPS.pop(group, None)


def test_custom_control_py_evaluator_and_case_insensitive_script_escape() -> None:
    """py_evaluator runs via Figure/widget dispatch and </SCRIPT> is escaped case-insensitively."""
    from plotato.widget import HeadlessPlotatoWidget

    plt.register_control(
        "scaled_dial",
        js_factory='function(el, c, api) { el.dataset.tag = "</SCRIPT></ScRiPt></script>"; }',
        py_evaluator=lambda val, cfg: float(val) * float(cfg.get("scale", 1.0)),
    )
    evaluated_direct = plt.plugins.evaluate_custom_control(
        "scaled_dial", 2.5, {"scale": 4.0}
    )
    assert evaluated_direct == 10.0

    fig, ax = plt.subplots()
    ax.plot([0.0, 2.5, 5.0], [1.0, 3.0, 2.0])
    seen: list[object] = []
    fig.add_custom_control(
        "gain",
        "scaled_dial",
        label="Gain",
        value=1.0,
        config={"scale": 10.0},
        on_change=lambda v: seen.append(v),
    )
    assert fig.evaluate_custom_control("gain", 3.0) == 30.0

    widget = HeadlessPlotatoWidget(fig)
    widget.dispatch_event("plotato:control", {"control_id": "gain", "value": 2.5})
    assert seen == [25.0]

    # Also works when on_change is omitted (py_evaluator invoked directly on widget event)
    side_effects: list[tuple[object, object]] = []
    plt.register_control(
        "side_effect_dial",
        py_evaluator=lambda val, cfg: side_effects.append((val, dict(cfg))) or val,
    )
    fig2, ax2 = plt.subplots()
    ax2.plot([0.0, 2.5, 5.0], [2.0, 1.0, 3.0])
    fig2.add_custom_control("offset", "side_effect_dial", value=0.0, config={"k": 5})
    widget2 = HeadlessPlotatoWidget(fig2)
    widget2.dispatch_event("plotato:control", {"control_id": "offset", "value": 7.0})
    assert side_effects == [(7.0, {"k": 5})]

    # Case-insensitive </script> escaping in both standalone HTML and embed HTML
    for html_out in (fig.to_html(), fig.to_embed_html()):
        assert "</SCRIPT>" not in html_out
        assert "</ScRiPt>" not in html_out
        assert "<\\/SCRIPT>" in html_out
        assert "<\\/ScRiPt>" in html_out
        assert "<\\/script>" in html_out


def test_unregister_colormap_and_failed_plugin_diagnostics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """unregister_colormap removes custom colormaps cleanly; failed plugins surface on unknown recipe."""
    assert "unregister_colormap" in plt.__all__
    plt.register_colormap("transient_aurora", ["#0b132b", "#5bc0be", "#f0f9e8"])
    assert "transient_aurora" in plt.list_plugins()["colormaps"]
    assert plt.unregister_colormap("transient_aurora") is True
    assert plt.unregister_colormap("transient_aurora") is False
    assert "transient_aurora" not in plt.list_plugins()["colormaps"]

    _plugins_mod._LOADED_GROUPS.clear()

    class _BrokenEP:
        name = "broken_dep_plugin"
        value = "broken_dep:register"

        def load(self) -> Any:
            raise ImportError("No module named 'missing_dep'")

    monkeypatch.setattr(
        _plugins_mod.importlib.metadata,
        "entry_points",
        lambda *, group="": [_BrokenEP()] if group == "plotato.plugins" else [],
    )

    _fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="broken_dep_plugin.*missing_dep"):
        ax.plot_recipe("never_registered_recipe")


def test_builtin_collision_policy_uniform_across_plugins() -> None:
    """register_colormap, register_projection, and register_scale reject built-ins unless overwrite=True."""
    # 1. Colormaps reject built-ins when overwrite=False; allow override with overwrite=True
    with pytest.raises(ValueError, match="already registered"):
        plt.register_colormap("viridis", ["#000000", "#ffffff"])
    plt.register_colormap("viridis", ["#112233", "#abcdef"], overwrite=True)
    try:
        assert plt.to_hex(plt.Colormap("viridis").sample_rgba(0.0)).lower() == "#112233"
    finally:
        assert plt.unregister_colormap("viridis") is True

    # 2. Projections reject built-ins (2D/3D/polar/geo aliases) when overwrite=False; allow override with overwrite=True
    for builtin_proj in ("polar", "robinson", "2d", "3d"):
        with pytest.raises(ValueError, match="already registered"):
            plt.register_projection(builtin_proj, lambda ax, **kw: None)
    called: list[str] = []
    plt.register_projection(
        "polar",
        lambda ax, **kw: called.append("custom_polar"),
        overwrite=True,
    )
    try:
        fig, _ax = plt.subplots(proj="polar")
        assert called == ["custom_polar"]
        assert "<svg" in fig.to_svg()
    finally:
        assert plt.unregister_projection("polar") is True

    # 3. Scales reject built-ins AND Rust scale aliases/presets when overwrite=False
    for builtin_scale in ("log", "log10", "log2", "ln", "loge", "sqrt"):
        with pytest.raises(ValueError, match="already registered"):
            plt.register_scale(builtin_scale, lambda: plt.PowerScale(0.5))


def test_unified_zorder_coercion_accepts_floats_across_plot_methods() -> None:
    """Float zorder (e.g. 2.5, 2.9) is uniformly rounded across imshow, bar, contour, and recipes."""
    fig, axs = plt.subplots(2, 2, figsize=(6.0, 5.0))
    grid = np.arange(16, dtype=float).reshape(4, 4)
    axs[0, 0].imshow(grid, zorder=2.5)
    axs[0, 1].bar([0, 1, 2], [1.0, 2.0, 1.5], zorder=2.9)
    axs[1, 0].contour(grid, zorder=2.5)
    axs[1, 0].contourf(grid, zorder=1.9)
    axs[1, 1].pcolormesh(grid, zorder=2.5)
    axs[1, 1].tripcolor([0.0, 1.0, 0.5], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0], zorder=2.5)
    axs[1, 1].tricontour([0.0, 1.0, 0.5], [0.0, 0.0, 1.0], [1.0, 2.0, 3.0], zorder=2.5)
    assert "<svg" in fig.to_svg()

    spec = json.loads(fig.to_json())
    bar_zorders = [
        s["Bar"]["zorder"] for s in spec["axes"][1]["series"] if "Bar" in s
    ]
    assert bar_zorders == [3]

    with pytest.raises(TypeError, match="bool"):
        axs[0, 0].imshow(grid, zorder=True)
    with pytest.raises(ValueError, match="finite"):
        axs[0, 1].bar([0, 1], [1.0, 2.0], zorder=float("nan"))
