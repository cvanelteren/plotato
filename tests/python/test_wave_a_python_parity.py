"""Wave A tests: Python API parity, plotting signatures, xarray/pint autoformat, and guide queueing."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plotato as mp


@dataclass
class _MockCoord:
    values: Any
    attrs: dict[str, Any] = field(default_factory=dict)
    name: str | None = None


@dataclass
class _MockDataArray:
    values: Any
    dims: tuple[str, ...]
    coords: dict[str, Any]
    attrs: dict[str, Any] = field(default_factory=dict)
    name: str | None = None


@dataclass
class _MockPintQuantity:
    magnitude: Any
    units: Any


@dataclass
class _MockArtistHandle:
    color: str
    kind: str = "line"
    linestyle: str | None = None
    linewidth: float | None = None
    marker: str | None = None
    alpha: float = 1.0
    label: str | None = None


def test_init_exports_subplotgrid_and_proj() -> None:
    assert mp.SubplotGrid is mp.AxesGrid
    assert "SubplotGrid" in mp.__all__
    assert "Proj" in mp.__all__

    p = mp.Proj("lcc", lon_0=-95, lat_0=39)
    assert p.name == "lcc"
    assert p.kwargs == {"lon_0": -95, "lat_0": 39}
    assert p.to_dict() == {"name": "lcc", "lon_0": -95, "lat_0": 39}

    fig, ax = mp.subplots(proj=p)
    spec = json.loads(fig.to_json())
    proj_spec = spec["axes"][0]["projection"]["Geo"]["projection"]
    assert "LambertConformal" in proj_spec
    assert proj_spec["LambertConformal"]["center_lon"] == -95.0
    assert proj_spec["LambertConformal"]["center_lat"] == 39.0

    fig2, axs2 = mp.subplots(
        1, 2, proj={1: mp.Proj("polar"), 2: mp.Proj("robin", lon_0=10)}
    )
    spec2 = json.loads(fig2.to_json())
    assert spec2["axes"][0]["projection"] == "Polar"
    assert "Geo" in spec2["axes"][1]["projection"]
    assert "<svg" in fig2.to_svg()


def test_figure_subplot_subplots_delaxes_gridspec_and_sharing() -> None:
    fig, axs = mp.subplots(
        2,
        2,
        width_ratios=[1.0, 2.0],
        outerpad="6pt",
        innerpad="4pt",
        panelpad="3pt",
        wequal=True,
        hequal=False,
        tight=True,
        align=True,
    )
    assert axs.figure is fig
    assert fig._layout_options["panelpad"] == "3pt"
    assert fig._layout_options["wequal"] is True
    assert fig._layout_options["hequal"] is False
    assert fig._layout_options["tight"] is True
    assert fig._layout_options["align"] is True

    # 1-based Figure.subplot
    ax2 = fig.subplot(2, proj="polar")
    assert ax2 is axs[0, 1]
    assert json.loads(fig.to_json())["axes"][1]["projection"] == "Polar"

    # Figure.subplots() returns self.axes when already populated
    assert fig.subplots() == fig.axes
    assert len(fig.subplots()) == 4

    # Figure.gridspec and AxesGrid.gridspec
    gs = fig.gridspec
    assert gs.nrows == 2
    assert gs.ncols == 2
    assert gs.width_ratios == [1.0, 2.0]
    assert axs.gridspec == gs

    # Axis sharing get/set
    assert fig.get_axis_sharing() == (3, 3)
    fig.set_axis_sharing(2, which="x")
    fig.set_axis_sharing(0, which="y")
    assert fig.get_axis_sharing() == (2, 0)
    fig.set_axis_sharing(True, which="both")
    assert fig.get_axis_sharing() == (3, 3)

    # delaxes removes cleanly from figure, grid, and JSON/SVG
    ax_del = axs[1, 1]
    ax_del.plot([0, 1], [0, 1], label="doomed")
    fig.delaxes(ax_del)
    assert len(fig.axes) == 3
    spec = json.loads(fig.to_json())
    assert len(spec["axes"]) == 3
    assert "<svg" in fig.to_svg()

    # AxesGrid.insert
    extra_ax = fig.add_axes([0.6, 0.1, 0.3, 0.3])
    axs.insert(1, extra_ax)
    assert axs[1] is extra_ax
    assert len(axs) == 4

    # Figure.subplots() creates new grid when empty
    fig_empty = mp.figure()
    fig_empty.delaxes(fig_empty.axes[0])
    assert len(fig_empty.axes) == 0
    created = fig_empty.subplots()
    assert len(created) == 1
    created_2x2 = fig_empty.subplots(2, 2)
    assert isinstance(created_2x2, mp.AxesGrid)
    assert created_2x2.shape == (2, 2)
    assert len(fig_empty.axes) == 4


def test_quiver_5arg_and_3arg_colormapped() -> None:
    x = np.linspace(0, 3, 4)
    y = np.linspace(0, 2, 3)
    X, Y = np.meshgrid(x, y)
    U = np.cos(X)
    V = np.sin(Y)
    C = np.hypot(U, V)

    fig, axs = mp.subplots(1, 2)
    m1 = axs[0].quiver(
        X,
        Y,
        U,
        V,
        C,
        cmap="Viridis",
        levels=4,
        vmin=0.0,
        vmax=1.5,
        colorbar="r",
        colorbar_kw={"label": "Speed"},
        units="xy",
        width=0.005,
        headwidth=4.0,
    )
    assert isinstance(m1, mp.Mappable)
    assert axs[0]._last_mappable is m1
    assert m1.vmin == 0.0
    assert m1.vmax == 1.5
    assert m1.levels is not None

    m2 = axs[1].quiver(U, V, C, cmap="Plasma")
    assert isinstance(m2, mp.Mappable)
    assert axs[1]._last_mappable is m2

    spec = json.loads(fig.to_json())
    quivers_0 = [s for s in spec["axes"][0]["series"] if "Quiver" in s]
    assert len(quivers_0) >= 2
    assert any("Colorbar" in g for g in spec["guides"])
    assert "<svg" in fig.to_svg()


def test_streamplot_2arg_omitting_xy() -> None:
    Y, X = np.mgrid[-2:2:10j, -2:2:12j]
    U = -Y
    V = X

    fig, axs = mp.subplots(1, 2)
    res_plain = axs[0].streamplot(U, V, color="navy")
    assert res_plain is axs[0]

    res_map = axs[1].streamplot(U, V, cmap="Fire", colorbar="r")
    assert isinstance(res_map, mp.Mappable)

    spec = json.loads(fig.to_json())
    sp0 = spec["axes"][0]["series"][0]["StreamPlot"]
    assert sp0["nrows"] == 10
    assert sp0["ncols"] == 12
    assert sp0["x"] == list(range(12))
    assert sp0["y"] == list(range(10))
    assert "<svg" in fig.to_svg()


def test_fill_between_and_fill_betweenx_stacking_and_guides() -> None:
    rng = np.random.default_rng(7)
    arr = rng.uniform(0.5, 1.5, size=(10, 3))
    x = np.linspace(0, 9, 10)

    fig, axs = mp.subplots(1, 3)
    axs[0].fill_between(arr, stack=True, labels=["A", "B", "C"], legend="ul")
    axs[1].fill_between(x, arr, stacked=True, labels=["X", "Y", "Z"], legend="ur")
    axs[2].fill_betweenx(x, arr, stack=True, labels=["H1", "H2", "H3"], legend="lr")

    spec = json.loads(fig.to_json())
    for ax_idx in range(2):
        fills = [
            s["FillBetween"]
            for s in spec["axes"][ax_idx]["series"]
            if "FillBetween" in s
        ]
        assert len(fills) == 3
        # Cumulative stacking: 2nd layer lower bound equals 1st layer upper bound
        np.testing.assert_allclose(fills[1]["y2"], fills[0]["y1"])
        np.testing.assert_allclose(fills[2]["y2"], fills[1]["y1"])
        # Distinct cycle colors
        cols = {
            (
                round(f["color"]["r"], 3),
                round(f["color"]["g"], 3),
                round(f["color"]["b"], 3),
            )
            for f in fills
        }
        assert len(cols) == 3

    # 3 legends emitted via on-the-fly legend=
    legends = [g for g in spec["guides"] if "Legend" in g]
    assert len(legends) == 3
    assert "<svg" in fig.to_svg()


def test_plot_negpos_and_xarray_pint_autoformat() -> None:
    x = np.linspace(0, 2 * np.pi, 50)
    y = np.sin(x)

    fig, axs = mp.subplots(2, 2)

    # 1. negpos=True splits curve into positive (blue) & negative (red)
    axs[0, 0].plot(x, y, negpos=True)
    # 2. xarray DataArray with datetime64 coord & attrs
    dates = np.array(
        ["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"], dtype="datetime64[D]"
    )
    da = _MockDataArray(
        values=np.array([10.0, 12.5, 11.0, 14.0]),
        dims=("time",),
        coords={
            "time": _MockCoord(
                values=dates, attrs={"standard_name": "time"}, name="time"
            )
        },
        attrs={"long_name": "Temperature", "units": "K"},
        name="temp",
    )
    axs[0, 1].plot(da)

    # 3. pint Quantity duck-typed
    xq = _MockPintQuantity(np.array([0.0, 1.0, 2.0]), "s")
    yq = _MockPintQuantity(np.array([0.0, 5.0, 10.0]), "m / s")
    axs[1, 0].plot(xq, yq)

    # 4. autoformat=False suppresses auto labels
    axs[1, 1].plot(da, autoformat=False)

    spec = json.loads(fig.to_json())
    lines0 = [s["Line"] for s in spec["axes"][0]["series"] if "Line" in s]
    assert len(lines0) >= 2
    assert any(l["color"]["b"] > l["color"]["r"] for l in lines0)
    assert any(l["color"]["r"] > l["color"]["b"] for l in lines0)

    cfg_xr = spec["axes"][1]["config"]
    assert cfg_xr["xscale"] == "DateTime"
    assert cfg_xr["xlabel"] == "time"
    assert cfg_xr["ylabel"] == "Temperature [K]"

    cfg_pint = spec["axes"][2]["config"]
    assert cfg_pint["xlabel"] == "[s]"
    assert cfg_pint["ylabel"] == "[m / s]"

    cfg_noauto = spec["axes"][3]["config"]
    assert cfg_noauto.get("xlabel") is None
    assert cfg_noauto.get("ylabel") is None
    assert "<svg" in fig.to_svg()


def test_tick_params_and_pie_label() -> None:
    fig, axs = mp.subplots(1, 2)
    axs[0].plot([0, 1, 2], [0, 2, 1])
    axs[0].tick_params(
        axis="both",
        direction="in",
        color="navy",
        labelsize=9,
        labelcolor="darkred",
        labelrotation=30,
        top=True,
        bottom=False,
        left=False,
        right=True,
        length=5,
        width=1.2,
    )

    axs[1].pie([30.0, 50.0, 20.0], labels=["Alpha", "Beta", "Gamma"])
    axs[1].pie_label(fmt="%.0f%%")

    spec = json.loads(fig.to_json())
    cfg0 = spec["axes"][0]["config"]
    assert cfg0["tick_dir_x"] == "In"
    assert cfg0["tick_dir_y"] == "In"
    assert cfg0["x_tick_loc"] == "Top"
    assert cfg0["y_tick_loc"] == "Right"
    assert cfg0["tick_label_size_x"] == 9.0
    assert cfg0["tick_rotation_x"] == 30.0

    anns1 = spec["axes"][1]["annotations"]
    ann_texts = [a["text"] for a in anns1]
    assert ann_texts == ["30%", "50%", "20%"]
    svg = fig.to_svg()
    assert "30%" in svg and "50%" in svg and "20%" in svg


def test_guide_queueing_and_tuple_handles(tmp_path: Path) -> None:
    # 1. Axes legend queueing + tuple handles + flush on non-queued call
    fig, axs = mp.subplots(1, 2)
    h_line = _MockArtistHandle(
        color="#1f77b4", kind="line", linestyle="-", linewidth=1.8
    )
    h_band = _MockArtistHandle(color="#1f77b4", kind="patch", alpha=0.3)
    h_extra = mp.LegendEntry("Obs", color="#d62728", kind="marker", marker="o")

    axs[0].legend([(h_line, h_band)], ["Mean ± SD"], loc="ur", queue=True)
    assert len(fig._guide_queue) == 1
    assert len(json.loads(fig._handle.to_json())["guides"]) == 0

    # Non-queued call for same (target, loc) flushes accumulated + new entry into ONE legend
    axs[0].legend([h_extra], ["Obs"], loc="ur", title="Combined")
    assert len(fig._guide_queue) == 0
    assert axs[0]._last_legend_entries is not None
    assert "tuple_entries" in axs[0]._last_legend_entries[0]
    assert len(axs[0]._last_legend_entries[0]["tuple_entries"]) == 2

    spec0 = json.loads(fig.to_json())
    legends0 = [g["Legend"] for g in spec0["guides"] if "Legend" in g]
    assert len(legends0) == 1
    assert legends0[0]["title"] == "Combined"
    assert [e["label"] for e in legends0[0]["entries"]] == ["Mean ± SD", "Obs"]

    # 2. Queued colorbars & figure legend flushed automatically on save()/to_svg()
    fig2, axs2 = mp.subplots(1, 2)
    m1 = axs2[0].imshow(np.array([[0.0, 1.0], [0.5, 0.8]]), cmap="Viridis")
    m2 = axs2[1].imshow(np.array([[0.2, 2.5], [1.0, 1.5]]), cmap="Viridis")
    axs2[0].colorbar(m1, loc="r", queue=True)
    axs2[0].colorbar(m2, loc="r", label="Val", queue=True)
    fig2.legend([(h_line, h_band)], ["Tuple"], loc="b", queue=True)
    fig2.legend([h_extra], ["Point"], loc="b", queue=True)

    assert len(fig2._guide_queue) == 2
    out_svg = tmp_path / "queued.svg"
    fig2.save(out_svg)
    assert len(fig2._guide_queue) == 0
    assert "<svg" in out_svg.read_text(encoding="utf-8")

    spec2 = json.loads(fig2.to_json())
    cbs = [g["Colorbar"] for g in spec2["guides"] if "Colorbar" in g]
    assert len(cbs) == 1
    assert cbs[0]["vmin"] == 0.0
    assert cbs[0]["vmax"] == 2.5
    assert cbs[0]["label"] == "Val"

    fig_legs = [g["Legend"] for g in spec2["guides"] if "Legend" in g]
    assert len(fig_legs) == 1
    assert [e["label"] for e in fig_legs[0]["entries"]] == ["Tuple", "Point"]
    assert fig2._last_legend_entries is not None
    assert "tuple_entries" in fig2._last_legend_entries[0]
