"""Comprehensive tests for native 4-language patchwork figure composition (`compose`, `|`, `/`, `spacer`)."""

from __future__ import annotations

import json
import math

import numpy as np
import plotato as plt
import pytest
from plotato.codemode import plotato_inspect, plotato_schema
from plotato.compose import ComposeGroup, Spacer


def _make_line_fig(
    title: str,
    label: str = "Signal",
    color: str = "#1f77b4",
    *,
    with_legend: bool = False,
    y_offset: float = 0.0,
) -> plt.Figure:
    fig, ax = plt.subplots()
    x = np.linspace(0.0, 2.0 * math.pi, 40)
    ax.plot(x, np.sin(x) + y_offset, label=label, color=color)
    ax.format(title=title, xlabel="Time ($t$)", ylabel="Amplitude ($y$)")
    if with_legend:
        ax.legend(loc="upper right")
    return fig


def test_operators_mixed_projections_non_destructive_and_inspect() -> None:
    """Compose Cartesian + Geo + 3D + Polar via `|` and `/` and verify non-destructiveness + inspect."""
    # Cartesian
    fig_cart = _make_line_fig("Cartesian", label="Wave", with_legend=True)

    # Geo
    fig_geo, ax_geo = plt.subplots(proj="robinson")
    ax_geo.format(coast=True, title="Geo Map")

    # 3D
    fig_3d, ax_3d = plt.subplots(proj="3d")
    t = np.linspace(0.0, 4.0 * math.pi, 50)
    ax_3d.plot3d(np.cos(t), np.sin(t), t / (4.0 * math.pi))
    ax_3d.format(title="3D Helix")

    # Polar
    fig_polar, ax_polar = plt.subplots(proj="polar")
    theta = np.linspace(0.0, 2.0 * math.pi, 60)
    ax_polar.plot(theta, 1.0 + 0.3 * np.cos(3.0 * theta), color="#d62728")
    ax_polar.format(title="Polar Rose")

    # Snapshot inputs before composition
    cart_svg_before = fig_cart.to_svg()
    geo_svg_before = fig_geo.to_svg()
    d3_svg_before = fig_3d.to_svg()
    polar_svg_before = fig_polar.to_svg()

    plate = (fig_cart | fig_geo) / (fig_3d | fig_polar)

    # Inputs must remain completely untouched
    assert fig_cart.to_svg() == cart_svg_before
    assert fig_geo.to_svg() == geo_svg_before
    assert fig_3d.to_svg() == d3_svg_before
    assert fig_polar.to_svg() == polar_svg_before

    # Resulting plate has 2x2 grid with 4 distinct axes and preserved 3D metadata
    assert len(plate.axes) == 4
    assert plate.axes[2]._is_3d is True
    assert plate.axes[0]._is_3d is False

    # Inspect via real Rust layout solver: zero overlap, status ok
    report = plotato_inspect(plate)
    assert report["status"] == "ok", f"unexpected inspect warnings: {report}"
    assert len(report["axes"]) == 4
    assert not any("overlap" in str(w).lower() for w in report.get("warnings", []))

    # Export across SVG, CPU PNG, PDF, WGPU PNG
    svg = plate.to_svg()
    assert svg.startswith("<svg ")
    assert "Cartesian" in svg
    assert "Geo Map" in svg
    assert "3D Helix" in svg
    assert "Polar Rose" in svg

    png_cpu = plate.to_png(dpi=96, backend="cpu")
    assert png_cpu[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_cpu) > 1000

    png_wgpu = plate.to_png(dpi=96, backend="wgpu-fast")
    assert png_wgpu[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_wgpu) > 1000

    pdf = plate.to_pdf()
    assert pdf.startswith(b"%PDF-")
    assert len(pdf) > 1000

    # JSON round-trip
    raw_json = plate.to_json()
    restored = plt.Figure.from_json(raw_json)
    assert restored.to_svg() == svg


def test_nested_lcm_unification_and_jagged_rows() -> None:
    """Verify `(a | (b / c)) / (d | e | f)` exact 3x6 LCM grid and jagged `compose([[a, b], [c]])`."""
    figs = [_make_line_fig(f"P{i}", label=f"S{i}", y_offset=0.2 * i) for i in range(6)]
    a, b, c, d, e, f = figs

    nested = (a | (b / c)) / (d | e | f)
    spec = json.loads(nested.to_json())
    assert spec["grid"]["nrows"] == 3
    assert spec["grid"]["ncols"] == 6
    assert len(spec["axes"]) == 6
    cells = [
        (
            ax["cell"]["row"],
            ax["cell"]["col"],
            ax["cell"]["rowspan"],
            ax["cell"]["colspan"],
        )
        for ax in spec["axes"]
    ]
    assert cells == [
        (0, 0, 2, 3),
        (0, 3, 1, 3),
        (1, 3, 1, 3),
        (2, 0, 1, 2),
        (2, 2, 1, 2),
        (2, 4, 1, 2),
    ]
    report = plotato_inspect(nested)
    assert report["status"] == "ok", f"nested inspect warnings: {report}"

    # Jagged rows: row 0 has 2 figs, row 1 has 1 full-width spanning fig
    jagged = plt.compose(
        [[a, b], [c]],
        width_ratios=[1.0, 2.0],
        height_ratios=[1.0, 1.3],
        abc="(a)",
        abcloc="ul",
        suptitle="Jagged Plate",
        wspace="10pt",
        hspace="12pt",
    )
    jspec = json.loads(jagged.to_json())
    assert jspec["grid"]["nrows"] == 2
    assert jspec["grid"]["ncols"] == 2
    assert jspec["axes"][2]["cell"] == {
        "row": 1,
        "col": 0,
        "rowspan": 1,
        "colspan": 2,
    }
    assert jspec["suptitle"] == "Jagged Plate"
    assert jspec["abc"]["style"] == "(a)"
    wr = jspec["grid"]["width_ratios"]
    assert pytest.approx(wr[1] / wr[0], rel=1e-6) == 2.0
    hr = jspec["grid"]["height_ratios"]
    assert pytest.approx(hr[1] / hr[0], rel=1e-6) == 1.3
    svg = jagged.to_svg()
    assert "Jagged Plate" in svg
    assert "(a)" in svg
    assert "(c)" in svg


def test_spacers_and_none_in_operators_and_compose() -> None:
    """Verify `plt.spacer()`, `Spacer()`, and `None` create empty cells cleanly."""
    fa = _make_line_fig("Left")
    fb = _make_line_fig("Right")

    sp = plt.spacer()
    assert isinstance(sp, Spacer)

    p1 = (sp | fa) / (fb | None)
    spec1 = json.loads(p1.to_json())
    assert spec1["grid"]["nrows"] == 2
    assert spec1["grid"]["ncols"] == 2
    assert len(spec1["axes"]) == 2
    assert spec1["axes"][0]["cell"]["col"] == 1
    assert spec1["axes"][1]["cell"]["col"] == 0
    assert plotato_inspect(p1)["status"] == "ok"

    p2 = plt.compose([fa, plt.spacer(), fb], width_ratios=[2.0, 0.5, 1.0])
    spec2 = json.loads(p2.to_json())
    assert spec2["grid"]["ncols"] == 3
    assert len(spec2["axes"]) == 2
    assert spec2["axes"][0]["cell"]["col"] == 0
    assert spec2["axes"][1]["cell"]["col"] == 2
    assert plotato_inspect(p2)["status"] == "ok"

    # ComposeGroup explicit tree
    grp = ComposeGroup("v", [ComposeGroup("h", [fa, None], ratios=[2.0, 1.0]), fb])
    p3 = plt.compose(grp, suptitle="Explicit Group")
    assert len(p3.axes) == 2
    assert "Explicit Group" in p3.to_svg()


def test_collect_legends_deduplication_and_guide_flushing() -> None:
    """Verify `collect_legends` deduplicates `(label, color, kind)` and flushes deferred guides."""
    f1, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [1, 2, 1.5], label="Model", color="#1f77b4")
    ax1.plot([0, 1, 2], [0.5, 1.1, 0.9], label="Obs", color="#2ca02c")
    ax1.legend(loc="upper right")

    f2, ax2 = plt.subplots()
    # Duplicate "Model" with same color + kind, plus new "Control"
    ax2.plot([0, 1, 2], [2, 1, 2.5], label="Model", color="#1f77b4")
    ax2.plot([0, 1, 2], [1.2, 1.4, 1.8], label="Control", color="#d62728")
    ax2.legend(loc="upper left")

    # Compose WITHOUT manually rendering f1/f2 first: guide queues must be flushed automatically!
    plate = plt.compose(
        [f1, f2],
        collect_legends="b",
        abc="A",
        suptitle="Unified Legend Plate",
    )
    spec = json.loads(plate.to_json())
    legend_guides = [g["Legend"] for g in spec["guides"] if "Legend" in g]
    assert len(legend_guides) == 1
    leg = legend_guides[0]
    assert leg["target"] == "Figure"
    assert leg["loc"] == "OuterBottom"
    labels = [e["label"] for e in leg["entries"]]
    assert labels == ["Model", "Obs", "Control"]

    report = plotato_inspect(plate)
    assert report["status"] == "ok", f"collect_legends inspect warnings: {report}"


def test_custom_colormap_collision_renaming_and_dedup() -> None:
    """Two child figures defining different LUTs under the same custom colormap name must both render accurately."""
    z = np.arange(9, dtype=float).reshape(3, 3)

    f1, ax1 = plt.subplots()
    f1._handle.register_colormap("my_brand", [[0, 0, 0, 255], [255, 0, 0, 255]])
    ax1.imshow(z, cmap="my_brand")
    ax1.colorbar(loc="r", label="Red scale")
    ax1.format(title="Red Brand")

    f2, ax2 = plt.subplots()
    f2._handle.register_colormap("my_brand", [[0, 0, 0, 255], [0, 0, 255, 255]])
    ax2.imshow(z, cmap="my_brand")
    ax2.colorbar(loc="r", label="Blue scale")
    ax2.format(title="Blue Brand")

    plate = f1 | f2
    spec = json.loads(plate.to_json())
    assert "my_brand" in spec["custom_colormaps"]
    renamed_keys = [k for k in spec["custom_colormaps"] if k.startswith("my_brand__p")]
    assert len(renamed_keys) == 1
    renamed = renamed_keys[0]
    assert spec["custom_colormaps"]["my_brand"] == [[0, 0, 0, 255], [255, 0, 0, 255]]
    assert spec["custom_colormaps"][renamed] == [[0, 0, 0, 255], [0, 0, 255, 255]]

    # Second axes image and colorbar reference the renamed colormap
    img2 = spec["axes"][1]["series"][0]["Image"]
    assert img2["colormap"] == renamed
    cb2 = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g][1]
    assert cb2["colormap"] == renamed

    svg = plate.to_svg()
    assert svg.startswith("<svg ")
    assert "Red Brand" in svg
    assert "Blue Brand" in svg


def test_journal_preset_typst_and_figure_annotations() -> None:
    """Verify `apply_journal`, Typst mode + preamble merging, and figure annotation remapping."""
    fa = _make_line_fig("Top")
    fa.text(0.5, 0.5, "TopNote")
    fb = _make_line_fig("Bottom")
    fb.text(0.5, 0.5, "BotNote")

    plate = plt.compose([[fa], [fb]], abc="(a)", suptitle="Nature Plate")
    plate.apply_journal("nature", columns=2)
    spec = json.loads(plate.to_json())
    assert spec["dpi"] == 300.0
    assert spec["size_in"] is not None
    # TopNote at child (0.5, 0.5) -> composed (0.5, 0.75); BotNote -> (0.5, 0.25)
    anns = {a["text"]: (a["x"], a["y"]) for a in spec["annotations"]}
    assert pytest.approx(anns["TopNote"], abs=1e-6) == (0.5, 0.75)
    assert pytest.approx(anns["BotNote"], abs=1e-6) == (0.5, 0.25)

    svg = plate.to_svg()
    assert "TopNote" in svg and "BotNote" in svg

    # Typst mode + preamble merging
    ft1, at1 = plt.subplots(text_mode="typst", typst_preamble="#let alpha_k = 1")
    at1.plot([0, 1], [0, 1])
    at1.format(title="$alpha_k$")
    ft2, at2 = plt.subplots(text_mode="typst", typst_preamble="#let beta_k = 2")
    at2.plot([0, 1], [1, 0])
    at2.format(title="$beta_k$")

    tplate = ft1 | ft2
    assert tplate.text_mode == "typst"
    assert tplate.typst_preamble == "#let alpha_k = 1\n#let beta_k = 2"
    typ = tplate.to_typst()
    assert "#let alpha_k = 1" in typ
    assert "#let beta_k = 2" in typ


def test_error_cases_and_codemode_schema() -> None:
    """Verify clean ValueErrors on invalid layouts, bad ratios, and text_mode conflicts."""
    fa = _make_line_fig("A")
    fb = _make_line_fig("B")

    with pytest.raises(ValueError):
        plt.compose([])
    with pytest.raises(ValueError):
        plt.compose([[]])
    with pytest.raises(ValueError):
        plt.compose([plt.spacer(), None])
    with pytest.raises(ValueError):
        plt.compose([fa, fb], width_ratios=[1.0])
    with pytest.raises(ValueError):
        plt.compose([fa, fb], width_ratios=[1.0, 0.0])
    with pytest.raises(ValueError):
        plt.compose([fa, fb], width_ratios=[1.0, -2.0])
    with pytest.raises(ValueError):
        plt.compose([fa, fb], width_ratios=[1.0, float("nan")])
    with pytest.raises(ValueError):
        plt.compose([[fa], [fb]], height_ratios=[1.0, float("inf")])

    # Conflicting text_mode (`typst` vs `mathtext`)
    ft, _ = plt.subplots(text_mode="typst")
    with pytest.raises(ValueError, match="incompatible text_mode"):
        _ = fa | ft

    # CodeMode schema exposes `plt.compose` under `figure` topic
    schema = plotato_schema(topic="figure")
    symbol_names = [s["symbol"] for s in schema.get("symbols", [])]
    assert "plt.compose" in symbol_names
    assert "plt.spacer" in symbol_names


def test_fancy_arrow_sync_preserved_on_compose() -> None:
    """Verify FancyArrowPatch geometry is synced before composition without mutating inputs."""
    f1, ax1 = plt.subplots()
    ax1.plot([0, 1, 2], [0, 1, 0.5])
    ax1.add_patch(
        plt.FancyArrowPatch(
            (0.2, 0.2),
            (1.6, 0.8),
            arrowstyle="->",
            connectionstyle="arc3,rad=0.2",
            color="#d62728",
            linewidth=1.6,
        )
    )
    f2 = _make_line_fig("Companion")
    plate = f1 | f2
    spec = json.loads(plate.to_json())
    # Synced FancyArrowPatch emits geometry into series/patches on axes 0
    ax0 = spec["axes"][0]
    assert len(ax0["series"]) > 1 or len(ax0["patches"]) > 0
    assert plotato_inspect(plate)["status"] == "ok"


def test_qa_regressions_ratios_colormaps_queued_guides_arrows_themes_sharing_legends() -> (
    None
):
    """Permanent regressions for every release blocker and issue from the QA audit."""
    import re

    a = _make_line_fig("A", label="A")
    b = _make_line_fig("B", label="B")

    # 1. Extreme positive ratios raise ValueError cleanly (no PanicException, no overlap)
    for r in ([1.0, 1e-12], [1e-12, 1.0]):
        with pytest.raises(ValueError, match="collapse"):
            plt.compose([[a, b], [a]], width_ratios=r)
        with pytest.raises(ValueError, match="collapse"):
            plt.compose(ComposeGroup("h", [ComposeGroup("v", [a, b], ratios=r), a]))

    # 2. Custom colormap named "Viridis" does not shadow sibling built-in "Viridis",
    #    and compose([red, blue, blue]) deduplicates to 2 LUTs
    z = np.arange(4, dtype=float).reshape(2, 2)

    def _img(red: int | None = None, name: str = "Viridis") -> plt.Figure:
        f, ax = plt.subplots()
        if red is not None:
            f._handle.register_colormap(
                name, [[0, 0, 0, 255], [red, 0, 255 - red, 255]]
            )
        ax.imshow(z, cmap=name)
        return f

    def _rasters(f: plt.Figure) -> list[str]:
        return re.findall(r'base64,([^"]+)', f.to_svg())

    builtin_v = _img()
    custom_v = _img(255)
    assert _rasters(builtin_v) != _rasters(custom_v)
    assert _rasters(builtin_v | custom_v) == _rasters(builtin_v) + _rasters(custom_v)
    assert _rasters(custom_v | builtin_v) == _rasters(custom_v) + _rasters(builtin_v)

    red = _img(255, "brand")
    blue = _img(0, "brand")
    spec3 = json.loads(plt.compose([red, blue, blue]).to_json())
    assert len(spec3["custom_colormaps"]) == 2

    # 3. Non-destructive composition preserves live source _guide_queue merging
    def _queued(insert_compose: bool) -> list[list[str]]:
        f, ax = plt.subplots()
        h = ax.plot([0, 1], [0, 1])
        ax.legend([h], ["before"], queue=True)
        if insert_compose:
            _ = f | b
        ax.legend([h], ["after"], queue=True)
        s = json.loads(f.to_json())
        return [[e["label"] for e in g["Legend"]["entries"]] for g in s["guides"]]

    assert _queued(True) == _queued(False) == [["before", "after"]]

    # 4. Live FancyArrowPatch and curved annotate geometry both update on plate resize
    for kind in ("fancy", "custom"):
        f, ax = plt.subplots(figsize=(4, 4))
        ax.plot([0, 1], [0, 1])
        props = {"arrowstyle": "->", "connectionstyle": "arc3,rad=0.2"}
        if kind == "fancy":
            ax.add_patch(plt.FancyArrowPatch((0.2, 0.2), (0.8, 0.8), **props))
        else:
            ax.annotate("Arrow", (0.8, 0.8), (0.2, 0.2), arrowprops=props)
        g = f | b
        old_ax0 = json.loads(g.to_json())["axes"][0]
        old_geom = (old_ax0["series"], old_ax0["patches"])
        g.set_size_inches(15, 2)
        new_ax0 = json.loads(g.to_json())["axes"][0]
        new_geom = (new_ax0["series"], new_ax0["patches"])
        assert new_geom != old_geom, (
            f"{kind} arrow geometry must update on plate resize"
        )

    # Panel metadata preserved on composed axes
    fp, axp = plt.subplots()
    axp.plot([0, 1], [0, 1])
    axp.panel("r")
    assert len((fp | fp).axes[0]._panel_dict["right"]) == 1

    # 5. Mixed light & dark child themes preserve dark interior & legible outer text contrast
    f_dark, ax_dark = plt.subplots(theme="dark")
    ax_dark.plot([0, 1], [0, 1])
    ax_dark.format(title="DARKTITLE", xlabel="DARKLABEL")
    mixed_svg = (a | f_dark).to_svg()
    assert "#181b20" in mixed_svg  # dark plot box preserved
    dark_title_tags = re.findall(r"<text[^>]+>DARKTITLE", mixed_svg)
    assert dark_title_tags and "#f2f4f7" not in dark_title_tags[0]

    # 6. Child internal shared x-limits preserved & Python share_x / share_y supported
    f_shared, axs_shared = plt.subplots(2, 1, sharex=True)
    axs_shared[0].plot([0, 1], [0, 1])
    axs_shared[1].plot([100, 200], [0, 1])
    src_bounds = [
        ax["x_bounds"] for ax in json.loads(f_shared._handle.layout_json())["axes"][:2]
    ]
    comp_bounds = [
        ax["x_bounds"]
        for ax in json.loads((f_shared | a)._handle.layout_json())["axes"][:2]
    ]
    assert comp_bounds == src_bounds

    p_sx = plt.compose([a, b], share_x=True, share_y=True)
    sx_spec = json.loads(p_sx.to_json())
    assert sx_spec["grid"]["share_x"] == "Auto"
    assert sx_spec["grid"]["share_y"] == "Auto"

    # 7. Legend collection consistency: mixed explicit+implicit AND distinct marker sizes
    def _styled_line(lbl: str, leg: bool, sz: float) -> plt.Figure:
        f, ax = plt.subplots()
        ax.plot([0, 1], [0, 1], label=lbl, color="red", marker="s", markersize=sz)
        if leg:
            ax.legend()
        return f

    g_mix = plt.compose(
        [_styled_line("A", True, 6), _styled_line("B", False, 6)], collect_legends=True
    )
    mix_entries = json.loads(g_mix.to_json())["guides"][0]["Legend"]["entries"]
    assert [(e["label"], e["markersize"]) for e in mix_entries] == [
        ("A", 6.0),
        ("B", 6.0),
    ]

    g_sz = plt.compose(
        [_styled_line("A", True, 3), _styled_line("A", True, 12)], collect_legends=True
    )
    sz_entries = json.loads(g_sz.to_json())["guides"][0]["Legend"]["entries"]
    assert [(e["label"], e["markersize"]) for e in sz_entries] == [
        ("A", 3.0),
        ("A", 12.0),
    ]

    # 8. Ratio validation on ALL shapes + ComposeGroup.compose() + spacing em/pt units
    with pytest.raises(ValueError):
        plt.compose(a, width_ratios=[0])
    with pytest.raises(ValueError):
        plt.compose([a, b], height_ratios=[-1])
    with pytest.raises(ValueError):
        ComposeGroup("h", [a, b], ratios=[1.0, 0.0])

    g_grp = ComposeGroup("h", [a, b], ratios=[2.0, 1.0]).compose(suptitle="ViaMethod")
    assert "ViaMethod" in g_grp.to_svg()
    assert json.loads(plt.compose([a, b], wspace="10pt").to_json())["grid"][
        "wspace_pt"
    ] == pytest.approx(10.0)
    assert json.loads(plt.compose([a, b], wspace=2).to_json())["grid"][
        "wspace_pt"
    ] == pytest.approx(18.0)


def test_qa_r2_shared_bounds_nested_arrows_suffixed_cmaps_and_inner_legend_contrast() -> (
    None
):
    """Permanent regressions for all Round 2 QA findings."""
    import re

    a, _ = plt.subplots()

    def _bounds(f: plt.Figure, k: str) -> list[list[float]]:
        return [
            ax[f"{k}_bounds"] for ax in json.loads(f._handle.layout_json())["axes"][:2]
        ]

    # 1. Exact shared bounds across all 12 series/scale/twin/explicit cases + shared-y bars
    for name in (
        "line",
        "twin",
        "explicit",
        "constant",
        "bar",
        "margin",
        "logit",
        "symlog",
        "stem",
        "scatter",
        "hist",
        "im",
    ):
        f, axs = plt.subplots(2, 1, sharex=True)
        for i, ax in enumerate(axs):
            x = [i * 4, i * 4 + 1]
            if name == "constant":
                ax.plot([1, 1], [0, 1])
            elif name == "bar":
                ax.bar(x, [0, 1])
            elif name == "hist":
                ax.hist(x)
            elif name == "stem":
                ax.stem(x, [0, 1])
            elif name == "scatter":
                ax.scatter(x, [0, 1])
            elif name == "im":
                ax.imshow(np.ones((2, 2)), extent=[*x, 0, 1])
            elif name == "logit":
                ax.plot([0.01 + i * 0.1, 0.6 + i * 0.35], [0, 1])
                ax.format(xscale="logit")
            else:
                ax.plot(x, [0, 1])
                if name == "twin" and i == 0:
                    ax.twinx().plot([100, 200], [1, 2])
                if name == "explicit":
                    ax.format(xlim=tuple(x))
                if name == "margin":
                    ax.format(xmargin=0.1 + i * 0.2)
                if name == "symlog":
                    ax.format(xscale="symlog")
        assert _bounds(f, "x") == _bounds(f | a, "x"), f"shared-x drift for {name}"

    fb, axsb = plt.subplots(1, 2, sharey=True)
    for i, ax in enumerate(axsb):
        ax.bar([1, 2], [1, 10 * (i + 1)])
    assert _bounds(fb, "y") == _bounds(fb | a, "y")

    # 2. Nested FancyArrowPatch resizing on main, panel, inset, and twin + panel parent/side
    for host in ("main", "panel", "inset", "twin"):
        f, ax = plt.subplots(figsize=(4, 4))
        if host == "panel":
            target = ax.panel("r", width=1)
        elif host == "inset":
            target = ax.inset_axes([0.1, 0.1, 0.6, 0.6])
        elif host == "twin":
            target = ax.twinx()
        else:
            target = ax
        target.plot([0, 1], [0, 1])
        target.add_patch(
            plt.FancyArrowPatch(
                (0.2, 0.2),
                (0.8, 0.8),
                arrowstyle="->",
                connectionstyle="arc3,rad=0.2",
            )
        )
        g = f | f

        def _geom(
            t: plt.Figure, idx: int = 0, _host: str = host
        ) -> tuple[object, object]:
            entry = json.loads(t.to_json())["axes"][idx]
            if _host == "panel":
                entry = entry["panels"][0]["axes"]
            elif _host == "inset":
                entry = entry["insets"][0]["axes"]
            elif _host == "twin":
                entry = entry["twin_x"]
            return entry["series"], entry["patches"]

        before_src = _geom(f)
        q0, q1 = _geom(g, 0), _geom(g, 1)
        g.set_size_inches(15, 2)
        assert _geom(g, 0) != q0, f"left {host} FancyArrowPatch did not resize"
        assert _geom(g, 1) != q1, f"right {host} FancyArrowPatch did not resize"
        assert _geom(f) == before_src, f"source {host} mutated on plate resize"
        if host == "panel":
            pax = g.axes[0]._panel_dict["right"][0]
            assert pax._panel_side == "right"
            assert pax._panel_parent is g.axes[0]

    # 3. Literal suffixed custom colormaps ("Viridis_r", "Viridis_s", "Viridis_r_s")
    for name in ("Viridis", "Viridis_r", "Viridis_s", "Viridis_r_s"):
        fs = []
        for custom in (False, True):
            f, ax = plt.subplots()
            if custom:
                f._handle.register_colormap(name, [[0, 0, 0, 255], [255, 0, 0, 255]])
            m = ax.imshow(np.arange(4, dtype=float).reshape(2, 2), cmap=name)
            ax.colorbar(m)
            fs.append(f)

        def _raster(f: plt.Figure) -> list[str]:
            return re.findall(r'base64,([^"]+)', f.to_svg())

        g = fs[0] | fs[1]
        assert _raster(fs[0]) != _raster(fs[1])
        assert _raster(g) == _raster(fs[0]) + _raster(fs[1])
        cb_cmaps = [
            x["Colorbar"]["colormap"] for x in json.loads(g.to_json())["guides"]
        ]
        assert cb_cmaps[0] == name and cb_cmaps[1] != name

    # 4. Mixed light/dark inner legends keep legible contrast (inherit plate legend facecolor)
    for theme in ("dark", None):
        f, ax = plt.subplots(theme=theme)
        ax.plot([0, 1], [0, 1], label="LegendQA")
        ax.legend(loc="upper left", frameon=True)
        other, _ = plt.subplots(theme=None if theme == "dark" else "dark")
        g = other | f
        leg = json.loads(g.to_json())["guides"][0]["Legend"]
        assert leg["facecolor"] is None
        svg = g.to_svg()
        assert "LegendQA" in svg


def test_qa_r3_custom_modified_cmaps_lut_reuse_and_nested_annotate_resize() -> None:
    """Permanent regressions for all Round 3 QA edge cases."""
    import re

    def _img(key: str, red: int, ref: str) -> plt.Figure:
        f, ax = plt.subplots()
        f._handle.register_colormap(key, [[0, 0, 0, 255], [red, 0, 255 - red, 255]])
        ax.colorbar(ax.imshow(np.arange(4, dtype=float).reshape(2, 2), cmap=ref))
        return f

    def _rasters(f: plt.Figure) -> list[str]:
        return re.findall(r'base64,([^"]+)', f.to_svg())

    # 1. Custom modified reference ("brand_r"/"_s"/"_r_s") vs sibling literal custom key
    for suffix in ("_r", "_s", "_r_s"):
        for swap in (False, True):
            a = _img("brand", 255, "brand" + suffix)
            b = _img("brand" + suffix, 0, "brand" + suffix)
            if swap:
                a, b = b, a
            assert _rasters(a) != _rasters(b)
            g = a | b
            assert _rasters(g) == _rasters(a) + _rasters(b)
            cb_names = {
                x["Colorbar"]["colormap"] for x in json.loads(g.to_json())["guides"]
            }
            assert len(cb_names) == 2

    # 2. Reused identical LUT with literal suffixed key ("brand_r") + modified ("other_r")
    a_lit = _img("brand_r", 255, "brand_r")
    b_mod = _img("other", 255, "other_r")
    assert _rasters(a_lit | b_mod) == _rasters(a_lit) + _rasters(b_mod)

    # 3. Curved annotate arrows resize dynamically on main, panel, inset, and twin
    for host in ("main", "panel", "inset", "twin"):
        f, ax = plt.subplots(figsize=(4, 4))
        if host == "panel":
            target = ax.panel("r", width=1)
        elif host == "inset":
            target = ax.inset_axes([0.1, 0.1, 0.6, 0.6])
        elif host == "twin":
            target = ax.twinx()
        else:
            target = ax
        target.plot([0, 1], [0, 1])
        target.annotate(
            "Arrow",
            (0.8, 0.8),
            (0.2, 0.2),
            arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=0.2"},
        )
        g = f | f

        def _geom(t: plt.Figure, _host: str = host) -> list[tuple[object, object]]:
            out = []
            for entry in json.loads(t.to_json())["axes"]:
                if _host == "panel":
                    entry = entry["panels"][0]["axes"]
                elif _host == "inset":
                    entry = entry["insets"][0]["axes"]
                elif _host == "twin":
                    entry = entry["twin_x"]
                out.append((entry["series"], entry["patches"]))
            return out

        initial = _geom(g)
        g.set_size_inches(15, 2)
        updated = _geom(g)
        assert all(x != y for x, y in zip(initial, updated)), (
            f"curved annotate arrow did not resize on {host}"
        )


def test_qa_r4_colormap_invariance_and_cleared_descendant_arrows() -> None:
    """Permanent regressions for all Round 4 QA findings."""
    import re

    red, green, blue = (255, 0, 0), (0, 255, 0), (0, 0, 255)

    def _img(reg: dict[str, tuple[int, int, int]], ref: str) -> plt.Figure:
        f, ax = plt.subplots(figsize=(3, 3))
        for name, color in reg.items():
            f._handle.register_colormap(name, [[0, 0, 0, 255], [*color, 255]])
        ax.colorbar(
            ax.imshow(np.arange(4, dtype=float).reshape(2, 2), cmap=ref), loc="b"
        )
        return f

    def _rasters(f: plt.Figure) -> list[str]:
        return re.findall(r'base64,([^"]+)', f.to_svg())

    def _assert_same_rasters(plate: plt.Figure, inputs: list[plt.Figure]) -> None:
        expected = [item for f in inputs for item in _rasters(f)]
        assert _rasters(plate) == expected

    # 1. Dedup-induced alias (`brand` RED + literal `brand+s` BLUE + `other` RED via `other+s`)
    for s in ("_r", "_s", "_r_s"):
        fa = _img({"brand": red}, "brand")
        fb = _img({"brand" + s: blue}, "brand" + s)
        fc = _img({"other": red}, "other" + s)
        fs = {"a": fa, "b": fb, "c": fc}
        for order in ("abc", "acb", "cab"):
            inputs = [fs[k] for k in order]
            _assert_same_rasters(plt.compose(inputs), inputs)
        _assert_same_rasters((fa | fb) | fc, [fa, fb, fc])
        _assert_same_rasters(fa | (fb | fc), [fa, fb, fc])

        # Exact key in child whose base was renamed
        fex = _img({"brand": blue, "brand" + s: green}, "brand" + s)
        _assert_same_rasters(fa | fex, [fa, fex])
        _assert_same_rasters(fex | fa, [fex, fa])

    # 2. Cleared inset / nested arrows do NOT overwrite recreated inset lines
    def _add_arrow(ax: plt.Axes) -> None:
        ax.annotate(
            "Old",
            (0.8, 0.8),
            (0.2, 0.2),
            arrowprops={"arrowstyle": "->", "connectionstyle": "arc3,rad=0.2"},
        )

    for reset in ("clear", "cla", "subplots"):
        for composed in (False, True):
            f, ax = plt.subplots(figsize=(4, 4))
            _add_arrow(ax.inset_axes([0.1, 0.1, 0.6, 0.6]))
            if composed:
                f = f | f
            f.to_json()
            if reset == "clear":
                f.clear()
            elif reset == "cla":
                for sub_ax in f.axes:
                    sub_ax.cla()
            else:
                f.subplots(1, 1)
            new_ins = f.axes[0].inset_axes([0.1, 0.1, 0.8, 0.8])
            new_ins.plot([0, 1], [1, 0], label="New", color="red")
            f.set_size_inches(8, 3)
            line_after = json.loads(f.to_json())["axes"][0]["insets"][0]["axes"][
                "series"
            ][0]["Line"]
            assert (line_after["x"], line_after["y"]) == ([0.0, 1.0], [1.0, 0.0])

    # 3. Figure.clear() removes nested arrows on main, panel, twinx, and twiny
    for host in ("main", "panel", "twinx", "twiny"):
        for composed in (False, True):
            f, ax = plt.subplots()
            nested = (
                ax
                if host == "main"
                else ax.panel("r")
                if host == "panel"
                else getattr(ax, host)()
            )
            _add_arrow(nested)
            if composed:
                f = f | f
            assert "Old" in f.to_svg()
            f.clear()
            assert "Old" not in f.to_svg()


def test_qa_r5_exact_case_cancelled_modifiers_and_descendant_guide_queues() -> None:
    """Round 5 regressions: exact-case custom keys, cancelling modifier parity, and descendant guide queue pruning."""
    import re

    def _rasters(fig: plt.Figure) -> list[str]:
        return re.findall(r'href="data:image/png;base64,([^"]+)"', fig.to_svg())

    # 1. Case-distinct custom keys (`Brand` vs `brand`, `Brand_r` vs `brand_r`) stay distinct
    for names in (("Brand", "brand"), ("Brand_r", "brand_r")):
        f, _ = plt.subplots(1, 2)
        for ax in f.axes:
            ax.colorbar(ax.imshow(np.arange(4).reshape(2, 2), cmap="viridis"))
        doc = json.loads(f.to_json())
        for i, key in enumerate(names):
            doc["custom_colormaps"][key] = [
                [0, 0, 0, 255],
                [255 * (1 - i), 0, 255 * i, 255],
            ]
            doc["axes"][i]["series"][0]["Image"]["colormap"] = key
            doc["guides"][i]["Colorbar"]["colormap"] = key
        f_case = plt.Figure.from_json(json.dumps(doc))
        assert len(set(_rasters(f_case))) == 2
        g_case = f_case | f_case
        assert _rasters(g_case) == 2 * _rasters(f_case)

    # 2. Cancelling modifiers (`_r_r`, `_s_s`, `_r_s_R_S`) match spec.rs toggle parity
    red = [[0, 0, 0, 255], [255, 0, 0, 255]]
    blue = [[0, 0, 0, 255], [0, 0, 255, 255]]

    def _img(cmaps: dict[str, list[list[int]]], ref: str) -> plt.Figure:
        fig, ax = plt.subplots()
        ax.colorbar(ax.imshow(np.arange(4).reshape(2, 2), cmap="viridis"))
        doc = json.loads(fig.to_json())
        doc["custom_colormaps"].update(cmaps)
        doc["axes"][0]["series"][0]["Image"]["colormap"] = ref
        doc["guides"][0]["Colorbar"]["colormap"] = ref
        return plt.Figure.from_json(json.dumps(doc))

    fa = _img({"Viridis": blue}, "Viridis")
    for suffix in ("_r", "_s_r_s", "_r_r", "_s_s", "_r_s_R_S"):
        fb = _img({"Viridis": red}, "Viridis" + suffix)
        assert _rasters(fa | fb) == _rasters(fa) + _rasters(fb)

    # 3. Axes.cla() prunes queued legends, queued colorbars, and pending 1D colorbars on descendants
    for host in ("twinx", "twiny", "panel", "inset"):
        for kind in ("legend", "colorbar", "colorbar_1d"):
            for replace in (False, True):
                f, _ = plt.subplots()
                g = f | f
                parent = g.axes[-1]
                child = (
                    parent.inset_axes([0.1, 0.1, 0.7, 0.7])
                    if host == "inset"
                    else parent.panel("r")
                    if host == "panel"
                    else getattr(parent, host)()
                )
                if kind == "legend":
                    child.plot([1, 2], [5, 6], label="Old")
                    child.legend(title="Old title", loc="ur", queue=True)
                elif kind == "colorbar":
                    m = child.scatter([1, 2], [5, 6], c=[1.0, 9.0], cmap="plasma")
                    child.colorbar(m, label="Old title", loc="b", queue=True)
                else:
                    child.plot([1, 2], [5, 6], label="Old", colorbar="b")
                    child.colorbar(label="Old title", loc="b")
                parent.cla()
                if replace:
                    repl = (
                        parent.inset_axes([0.1, 0.1, 0.7, 0.7])
                        if host == "inset"
                        else parent.panel("r")
                        if host == "panel"
                        else getattr(parent, host)()
                    )
                    repl.plot([1, 2], [10, 9], label="New")
                assert "Old title" not in g.to_svg()
                assert json.loads(g.to_json())["guides"] == []


def test_qa_r6_exhausted_scoped_figure_legend_does_not_broaden() -> None:
    """Round 6 regression: clearing all selected axes in a queued figure legend must not broaden to figure-wide collection."""
    for host in ("main", "twinx", "twiny", "panel", "inset"):
        for mode in (
            "untouched",
            "clear",
            "reuse",
            "partial",
            "explicit",
            "unrestricted",
        ):
            f, _ = plt.subplots()
            g = f | f
            other, parent = g.axes
            other.plot([0, 1], [0, 1], label="Unrelated")

            def _child(p_ax: plt.Axes = parent, h: str = host) -> plt.Axes:
                if h == "main":
                    return p_ax
                if h == "inset":
                    return p_ax.inset_axes([0.1, 0.1, 0.7, 0.7])
                if h == "panel":
                    return p_ax.panel("r")
                return getattr(p_ax, h)()

            selected = _child()
            selected.plot([0, 1], [1, 0], label="Old")
            ids = [selected._id]
            if mode == "partial":
                ids.append(other._id)
            g.legend(
                axes_ids=ids if mode != "unrestricted" else None,
                title="Selected",
                queue=True,
            )
            if mode == "explicit":
                g.legend(
                    handles=[
                        plt.LegendEntry(label="Reference", color="green", kind="line")
                    ],
                    queue=True,
                )
            if mode != "untouched":
                parent.cla()
            if mode == "reuse":
                _child().plot([0, 1], [1, 2], label="New")
            svg = g.to_svg()
            labels = [
                e["label"]
                for v in json.loads(g.to_json())["guides"]
                if "Legend" in v
                for e in v["Legend"]["entries"]
            ]
            if mode == "untouched":
                assert labels == ["Old"]
            elif mode in ("partial", "unrestricted"):
                assert labels == ["Unrelated"]
            else:
                assert "Unrelated" not in labels
                assert "Unrelated" not in svg
                if mode == "explicit":
                    assert labels == ["Reference"]
                if mode == "reuse" and host != "main":
                    assert "New" not in labels
