"""Wave 4B tests: in-place PyO3 mutators, 1D/2D colorbar queue merging, nested GridSpec, DateTime scalars/formatters, Contour extend, and WCS parity."""

from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

import plotato as mp
from plotato.annotate_helpers import resolve_coord
from plotato.gridspec import GridSpec
from plotato.tickers import ConciseDateFormatter, DateFormatter, DateLocator


def _find_ax_in_spec(spec: dict, ax_id: int) -> dict | None:
    def _walk(node: dict) -> dict | None:
        if int(node.get("id", -1)) == ax_id:
            return node
        for k in ("twin_x", "twin_y"):
            tw = node.get(k)
            if isinstance(tw, dict):
                found = _walk(tw)
                if found is not None:
                    return found
        for tw in node.get("extra_twins", ()):
            if isinstance(tw, dict):
                found = _walk(tw)
                if found is not None:
                    return found
        for pan in node.get("panels", ()):
            if isinstance(pan, dict) and isinstance(pan.get("axes"), dict):
                found = _walk(pan["axes"])
                if found is not None:
                    return found
        for ins in node.get("insets", ()):
            if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                found = _walk(ins["axes"])
                if found is not None:
                    return found
        return None

    for item in spec.get("axes", ()):
        if isinstance(item, dict):
            found = _walk(item)
            if found is not None:
                return found
    return None


def _find_ax_in_layout(layout: dict, ax_id: int) -> dict | None:
    def _walk(node: dict) -> dict | None:
        if int(node.get("axes_id", -1)) == ax_id:
            return node
        for k in ("twin_x", "twin_y"):
            tw = node.get(k)
            if isinstance(tw, dict):
                found = _walk(tw)
                if found is not None:
                    return found
        for tw in node.get("extra_twins", ()):
            if isinstance(tw, dict):
                found = _walk(tw)
                if found is not None:
                    return found
        for pan in node.get("panels", ()):
            if isinstance(pan, dict) and isinstance(pan.get("axes"), dict):
                found = _walk(pan["axes"])
                if found is not None:
                    return found
        for ins in node.get("insets", ()):
            if isinstance(ins, dict) and isinstance(ins.get("axes"), dict):
                found = _walk(ins["axes"])
                if found is not None:
                    return found
        return None

    for item in layout.get("axes", ()):
        if isinstance(item, dict):
            found = _walk(item)
            if found is not None:
                return found
    return None


# ---------------------------------------------------------------------------
# 1. In-Place Artist Mutators & Handle Identity Preservation with twinx()
# ---------------------------------------------------------------------------


def test_inplace_artist_mutators_preserve_twinx_handle_identity() -> None:
    fig, ax = mp.subplots()
    ax2 = ax.twinx()

    handle_before = fig._handle
    assert ax._handle is handle_before
    assert ax2._handle is handle_before

    lines = ax.plot([0, 1, 2], [1, 2, 3], color="#112233", label="L")
    sc = ax.scatter([0, 1, 2, 3], [1, 2, 3, 4], s=25)
    ax2.plot([0, 1, 2], [100, 200, 300], color="#00aa00", label="R")

    # set_color on line
    lines[0].set_color("#ff0000")
    assert fig._handle is handle_before
    assert ax._handle is handle_before
    assert ax2._handle is handle_before

    # set_facecolors with per-point colors (splits Scatter into 2 groups in-place)
    sc.set_facecolors(["#ff0000", "#0000ff", "#ff0000", "#0000ff"])
    assert fig._handle is handle_before
    assert ax._handle is handle_before
    assert ax2._handle is handle_before

    # set_sizes after split
    sc.set_sizes([10.0, 20.0, 30.0, 40.0])
    assert fig._handle is handle_before
    assert ax._handle is handle_before
    assert ax2._handle is handle_before

    # set_offsets after split
    new_offs = np.array([[10.0, 1.0], [20.0, 2.0], [30.0, 3.0], [40.0, 4.0]])
    sc.set_offsets(new_offs)
    assert fig._handle is handle_before
    assert ax._handle is handle_before
    assert ax2._handle is handle_before

    # Verify mutations are reflected in the live spec AND ax2 remained synchronized
    spec = json.loads(fig.to_json())
    ax_spec = _find_ax_in_spec(spec, ax._id)
    assert ax_spec is not None
    assert ax_spec["series"][0]["Line"]["color"]["r"] == pytest.approx(1.0)
    assert ax_spec["series"][0]["Line"]["color"]["g"] == pytest.approx(0.0)

    scatters = [s["Scatter"] for s in ax_spec["series"] if "Scatter" in s]
    assert len(scatters) == 2
    assert scatters[0]["sizes"] == [10.0, 30.0]
    assert scatters[1]["sizes"] == [20.0, 40.0]
    assert scatters[0]["x"] == [10.0, 30.0]
    assert scatters[1]["x"] == [20.0, 40.0]

    # ax2 plotted after mutation still writes into the exact same live FigureHandle
    ax2.plot([0, 1], [150, 250], color="#aa00aa")
    spec_after = json.loads(fig.to_json())
    ax2_spec = _find_ax_in_spec(spec_after, ax2._id)
    assert ax2_spec is not None
    assert len(ax2_spec["series"]) == 2
    assert "<svg" in fig.to_svg()


def test_inplace_inset_bounds_geo_inherit_sharing_and_delaxes_preserve_handle() -> None:
    # 1. Data-space inset bounds update on xlim/ylim change preserves handle
    fig, ax = mp.subplots()
    ax2 = ax.twinx()
    handle0 = fig._handle
    ax.plot([0, 10], [0, 10])
    ax.inset_axes([2, 2, 4, 4], transform="data", indicate_zoom=False)
    assert fig._handle is handle0
    ax.set_xlim(0, 20)
    assert fig._handle is handle0
    assert ax2._handle is handle0
    spec = json.loads(fig.to_json())
    ins_bounds = spec["axes"][0]["insets"][0]["bounds_frac"]
    assert ins_bounds[0] == pytest.approx(0.1)
    assert ins_bounds[2] == pytest.approx(0.2)

    # 2. Geo inset inherits projection in-place without handle replacement
    gfig, gax = mp.subplots(proj="robinson")
    ghandle = gfig._handle
    gins = gax.inset_axes([0.05, 0.05, 0.3, 0.3], indicate_zoom=False)
    assert gfig._handle is ghandle
    assert gins._handle is ghandle
    gspec = json.loads(gfig.to_json())
    gins_spec = _find_ax_in_spec(gspec, gins._id)
    assert gins_spec is not None
    assert "Geo" in gins_spec["projection"]
    assert gins_spec["projection"]["Geo"]["show_labels"] is False

    # 3. set_axis_sharing and delaxes mutate in-place
    mfig, maxs = mp.subplots(1, 2)
    mhandle = mfig._handle
    mfig.set_axis_sharing("row", which="x")
    assert mfig._handle is mhandle
    assert maxs[0]._handle is mhandle
    mfig.delaxes(maxs[1])
    assert mfig._handle is mhandle
    mspec = json.loads(mfig.to_json())
    assert len(mspec["axes"]) == 1
    assert mspec["grid"]["share_x"] == "Row"


# ---------------------------------------------------------------------------
# 2. 1D-Artist vs 2D-Mappable Colorbar Queue Merging
# ---------------------------------------------------------------------------


def test_1d_colorbar_queue_true_uses_series_colors() -> None:
    fig, ax = mp.subplots()
    ax.plot([0, 1, 2], [0, 1, 2], color="#e41a1c", label="A")
    ax.plot([0, 1, 2], [2, 1, 0], color="#377eb8", label="B")
    ax.colorbar(loc="r", queue=True, label="Series")

    spec = json.loads(fig.to_json())
    cbs = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cbs) == 1
    cb = cbs[0]
    assert cb["colormap"].startswith("__discrete_artists_2_")
    assert cb["label"] == "Series"
    assert cb["formatter"] == {"Fixed": ["A", "B"]}
    assert "<svg" in fig.to_svg()


def test_1d_then_2d_colorbar_same_slot_merges_without_duplicates() -> None:
    fig, ax = mp.subplots()
    ax.plot(
        [0, 1, 2],
        [0, 1, 2],
        color="#e41a1c",
        label="Line",
        colorbar="r",
        colorbar_kw={"label": "SharedBar"},
    )
    z = np.arange(9, dtype=float).reshape(3, 3)
    ax.pcolormesh(z, cmap="Viridis", colorbar="r")

    spec = json.loads(fig.to_json())
    cbs = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
    assert len(cbs) == 1
    cb = cbs[0]
    assert cb["colormap"].lower() == "viridis"
    assert cb["label"] == "SharedBar"
    assert cb["vmin"] == pytest.approx(0.0)
    assert cb["vmax"] == pytest.approx(8.0)
    assert "<svg" in fig.to_svg()


# ---------------------------------------------------------------------------
# 3. True Nested GridSpec.subgridspec() & Multi-Cell Spans in Figure.add_subplot
# ---------------------------------------------------------------------------


def test_nested_subgridspec_and_spanning_subplotspec_in_add_subplot() -> None:
    fig = mp.figure(figsize=(8, 6))
    gs = GridSpec(2, 2)

    # Multi-cell spanning subplot on left column
    ax_left = fig.add_subplot(gs[:, 0])
    ax_left.plot([0, 1], [0, 1])

    # Nested 2x2 subgridspec inside top-right cell gs[0, 1]
    sub = gs[0, 1].subgridspec(2, 2, width_ratios=[1, 2], height_ratios=[1, 1])
    ax_s00 = fig.add_subplot(sub[0, 0])
    ax_s01 = fig.add_subplot(sub[0, 1])
    ax_s10 = fig.add_subplot(sub[1, 0])
    ax_s11 = fig.add_subplot(sub[1, 1])
    for sub_ax in (ax_s00, ax_s01, ax_s10, ax_s11):
        sub_ax.plot([0, 1], [0, 1])

    ax_br = fig.add_subplot(gs[1, 1])
    ax_br.plot([0, 1], [1, 0])

    # All 4 nested sub-axes are distinct axes with distinct plot boxes
    ids = {ax_left._id, ax_s00._id, ax_s01._id, ax_s10._id, ax_s11._id, ax_br._id}
    assert len(ids) == 6

    layout = json.loads(fig._handle.layout_json())
    box_left = _find_ax_in_layout(layout, ax_left._id)["plot_box"]
    box_br = _find_ax_in_layout(layout, ax_br._id)["plot_box"]
    box_s00 = _find_ax_in_layout(layout, ax_s00._id)["plot_box"]
    box_s01 = _find_ax_in_layout(layout, ax_s01._id)["plot_box"]
    box_s10 = _find_ax_in_layout(layout, ax_s10._id)["plot_box"]
    box_s11 = _find_ax_in_layout(layout, ax_s11._id)["plot_box"]

    # Spanning left column is noticeably taller than single-row bottom-right cell
    assert box_left["height"] > box_br["height"] * 1.5

    # Nested 2x2 placement: s00 left of s01, s00 above s10, s01 width == 2x s00 width
    assert box_s00["x"] < box_s01["x"]
    assert box_s00["y"] < box_s10["y"]
    assert box_s01["y"] < box_s11["y"]
    assert box_s01["width"] / box_s00["width"] == pytest.approx(2.0, rel=0.05)

    # All 4 nested axes sit to the right of ax_left and above ax_br
    assert box_s00["x"] > box_left["x"] + box_left["width"]
    assert box_s10["y"] + box_s10["height"] < box_br["y"]
    assert "<svg" in fig.to_svg()


# ---------------------------------------------------------------------------
# 4. DateTime Scalars, Annotations, and Native Rust DateTime Formatters/Locators
# ---------------------------------------------------------------------------


def test_datetime_scalars_annotations_and_rust_formatter() -> None:
    dates = [
        dt.date(2024, 1, 1),
        dt.date(2024, 2, 1),
        dt.date(2024, 3, 1),
        dt.date(2024, 4, 1),
        dt.date(2024, 5, 1),
    ]
    vals = [10.0, 14.0, 12.0, 18.0, 16.0]

    fig, ax = mp.subplots()
    ax.plot(dates, vals)
    assert ax._is_datetime_x is True

    # Date scalars in xlim, axvline, axvspan, text, annotate, and mixed resolve_coord
    ax.format(
        xlim=(dt.date(2024, 1, 1), dt.date(2024, 5, 1)),
        xlocator=DateLocator("month"),
        xformatter="%b %Y",
    )
    ax.axvline(dt.datetime(2024, 3, 1, 0, 0, 0), color="red")
    ax.axvspan(dt.date(2024, 2, 1), dt.date(2024, 2, 15), color="gray", alpha=0.2)
    ax.text(dt.date(2024, 3, 15), 15.0, "Mid")
    ax.annotate(
        "Peak",
        xy=(dt.date(2024, 4, 1), 18.0),
        xytext=(dt.date(2024, 3, 10), 17.5),
        arrowprops={"arrowstyle": "->"},
    )
    # Mixed ("data", "axes fraction") coordinate resolution with a date scalar
    rx, ry = resolve_coord(ax, (dt.date(2024, 3, 1), 0.5), ("data", "axes fraction"))
    assert rx == pytest.approx(
        (dt.datetime(2024, 3, 1) - dt.datetime(1970, 1, 1)).total_seconds()
    )
    assert np.isfinite(ry)

    spec = json.loads(fig.to_json())
    cfg = spec["axes"][0]["config"]
    assert cfg["xscale"] == "DateTime"
    assert cfg["x_locator"] == {"DateTime": {"interval": "month", "count": None}}
    assert cfg["x_formatter"] == {"DateTime": {"format": "%b %Y", "tz_offset_secs": 0}}

    svg = fig.to_svg()
    assert "Jan 2024" in svg
    assert "Mar 2024" in svg
    assert "Peak" in svg


def test_datetime_formatter_with_tz_offset_and_concise_formatter() -> None:
    t0 = dt.datetime(2024, 6, 1, 0, 0, 0)
    times = [t0 + dt.timedelta(hours=h) for h in range(0, 13, 3)]
    fig, axs = mp.subplots(1, 2)
    axs[0].plot(times, [1, 2, 3, 2, 4])
    axs[0].format(xformatter=DateFormatter("%H:%M", tz_offset_secs=3600))

    axs[1].plot(times, [1, 2, 3, 2, 4])
    axs[1].format(xformatter=ConciseDateFormatter(tz_offset_secs=-7200))

    spec = json.loads(fig.to_json())
    assert spec["axes"][0]["config"]["x_formatter"] == {
        "DateTime": {"format": "%H:%M", "tz_offset_secs": 3600}
    }
    assert spec["axes"][1]["config"]["x_formatter"] == {
        "DateTime": {"format": None, "tz_offset_secs": -7200}
    }
    assert "<svg" in fig.to_svg()


# ---------------------------------------------------------------------------
# 5. Contour extend forwarding
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ext", ["neither", "min", "max", "both"])
def test_contourf_extend_forwards_to_rust_spec(ext: str) -> None:
    x = np.linspace(-2.0, 2.0, 16)
    y = np.linspace(-2.0, 2.0, 16)
    xx, yy = np.meshgrid(x, y)
    z = xx**2 + yy**2

    fig, ax = mp.subplots()
    m = ax.contourf(x, y, z, levels=[1.0, 2.0, 3.0, 4.0], extend=ext)
    assert m.extend == ext
    spec = json.loads(fig.to_json())
    contour = spec["axes"][0]["series"][0]["Contour"]
    assert contour["extend"] == ext.capitalize()
    assert "<svg" in fig.to_svg()


# ---------------------------------------------------------------------------
# 6. WCS Parity Wiring: explicit tick values & primary ticklabel_position
# ---------------------------------------------------------------------------


def test_wcs_explicit_tick_values_and_primary_ticklabel_position() -> None:
    wcs_dict = {
        "projection": "TAN",
        "crpix": [64.0, 64.0],
        "crval": [180.0, 30.0],
        "cd": [[-0.01, 0.0], [0.0, 0.01]],
        "frame": "ICRS",
    }
    fig, ax = mp.subplots(proj="wcs", proj_kw=wcs_dict)
    ax.imshow(np.zeros((128, 128), dtype=float))

    ax.coords[0].set_ticks(values=[179.6, 180.0, 180.4])
    ax.coords[1].set_ticks(values=[29.6, 30.0, 30.4])
    ax.coords[0].set_ticklabel_position("t")
    ax.coords[1].set_ticklabel_position("r")

    spec = json.loads(fig.to_json())
    wcs_spec = spec["axes"][0]["projection"]["Wcs"]
    assert wcs_spec["tick_values_lon_deg"] == pytest.approx([179.6, 180.0, 180.4])
    assert wcs_spec["tick_values_lat_deg"] == pytest.approx([29.6, 30.0, 30.4])
    assert wcs_spec["ticklabel_position_lon"] == "t"
    assert wcs_spec["ticklabel_position_lat"] == "r"
    assert "<svg" in fig.to_svg()
