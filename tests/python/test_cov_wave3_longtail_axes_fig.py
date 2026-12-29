"""Wave 3 long-tail behavioral tests for axes artists, guides, layout, setters, and figure lifecycle."""

from __future__ import annotations

import builtins
import datetime
import types

import numpy as np
import pytest

import plotato as plt
from plotato._axes_core_guides import (
    _axes_apply_norm_and_bounds,
    _axes_apply_temporal_x_ticks,
)
from plotato._axes_helpers_artists import _ArtistBase, _ArtistHandle, _StickyEdges
from plotato.external import ExternalSlotPayload


@pytest.fixture(autouse=True)
def _restore_current_figure():
    """Preserve plotato.figure._CURRENT_FIGURE identity across every test."""
    import importlib

    fig_mod = importlib.import_module("plotato.figure")
    prev = fig_mod._CURRENT_FIGURE
    try:
        yield
    finally:
        fig_mod._CURRENT_FIGURE = prev


def test_artist_handle_and_spine_proxy_edge_behaviors() -> None:
    """Verify _ArtistBase, _ArtistHandle, and _SpineProxy fallback and bounds APIs."""
    assert _ArtistBase().draw(None) is None

    fig, ax = plt.subplots()
    h = _ArtistHandle(ax=ax, kind="scatter", color=None, edgecolor=None)
    se = _StickyEdges()
    h.sticky_edges = se
    assert h.sticky_edges is se

    # Draw hook that raises should be caught cleanly
    def bad_draw(_renderer: object) -> None:
        raise RuntimeError("boom")

    h.draw = bad_draw  # type: ignore[assignment]
    assert h.draw is not None

    # Default cycle color fallbacks and empty/unparseable facecolors/edgecolors
    assert isinstance(h.get_color(), str) and len(h.get_color()) > 0
    assert isinstance(h.get_facecolor(), str) and len(h.get_facecolor()) > 0
    assert h.get_facecolors().shape == (0, 4)

    h_bad = _ArtistHandle(
        ax=ax, kind="scatter", color="not-a-color-xyz", edgecolor="not-a-color-xyz"
    )
    assert h_bad.get_facecolors().shape == (0, 4)
    assert h_bad.get_edgecolors().shape == (0, 4)

    h_none_ec = _ArtistHandle(ax=ax, kind="scatter", color="#112233", edgecolor="none")
    assert h_none_ec.get_edgecolors().shape == (0, 4)
    assert np.allclose(h_none_ec.get_sizes(), [36.0])

    # All-NaN offsets -> null bbox
    h_nan = _ArtistHandle(
        ax=ax,
        kind="scatter",
        offsets=np.array([[np.nan, np.nan], [np.inf, -np.inf]]),
    )
    bb = h_nan.get_datalim()
    assert bb.width == 0.0 or not np.isfinite(bb.x0)

    h_nan.set_linewidths(2.5)
    assert h_nan.linewidth == pytest.approx(2.5)

    # SpineProxy setters and bounds validation
    sp_bot = ax.spines["bottom"]
    sp_left = ax.spines["left"]
    sp_bot.set_linewidth(1.8)
    assert ax._format_meta.get("spine_lw_bottom") == pytest.approx(1.8)
    # Non-cardinal spine side hits generic spine_linewidth branch
    sp_polar = type(sp_bot)(ax, "polar")
    sp_polar.set_linewidth(1.4)
    assert ax._format_meta.get("spine_linewidth") == pytest.approx(1.4)
    with pytest.raises(ValueError):
        sp_bot.set_position(("data", "not-a-number"))
    sp_bot.set_position("center")
    sp_left.set_position("zero")
    sp_bot.set_bounds(None)
    assert sp_bot.get_bounds() is None
    sp_bot.set_bounds((1.0, 4.0))
    assert sp_bot.get_bounds() == (1.0, 4.0)
    sp_left.set_bounds(2.0, 6.0)
    assert sp_left.get_bounds() == (2.0, 6.0)
    with pytest.raises(TypeError, match="set_bounds expects"):
        sp_bot.set_bounds((1.0, 2.0), 3.0)
    sp_bot.set_alpha(0.6)
    sp_bot.set_linestyle("--")
    sp_bot.set_zorder(5)
    assert sp_bot._alpha == pytest.approx(0.6)
    assert sp_bot._linestyle == "--"
    assert sp_bot._zorder == pytest.approx(5.0)
    svg = fig.to_svg()
    assert "<path" in svg or "<line" in svg


def test_axes_guides_norm_temporal_ticks_and_layout_flags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify norm bounds, temporal tick fallbacks, border flags, and ticklabel_on logic."""
    fig, ax = plt.subplots()
    ax.plot([1.0, 2.0, 3.0], [1.0, 4.0, 9.0])

    # Empty _data_insets early return
    ax._data_insets = []
    ax._update_data_insets()

    # Norm unwrapping and vmin/vmax extraction
    norm_obj = types.SimpleNamespace(
        vmin=0.5,
        vmax=25.0,
        _plotato_spec="log",
        kind="log",
    )
    vmin_out, vmax_out = _axes_apply_norm_and_bounds(ax, norm_obj, None, None)
    assert vmin_out == pytest.approx(0.5)
    assert vmax_out == pytest.approx(25.0)
    assert ax._color_norm_kind == "log"

    # Temporal x ticks early returns and fallback when rust helper fails
    _axes_apply_temporal_x_ticks(ax, None, [0.0, 1.0], False)
    _axes_apply_temporal_x_ticks(ax, "not-an-array", [0.0, 1.0], False)

    ax.xaxis.set_major_formatter(types.SimpleNamespace(fmt="%Y/%m/%d"))  # type: ignore[arg-type]
    dates = [
        datetime.date(2024, 1, 1) + datetime.timedelta(days=i * 30) for i in range(6)
    ]
    x_num = np.array(
        [
            datetime.datetime(
                d.year, d.month, d.day, tzinfo=datetime.timezone.utc
            ).timestamp()
            for d in dates
        ],
        dtype=np.float64,
    )
    ax.set_xlim(float(x_num[0]), float(x_num[-1]))
    monkeypatch.setattr(
        "plotato._plotato.compute_temporal_ticks",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("force fallback")),
        raising=False,
    )
    _axes_apply_temporal_x_ticks(ax, dates, x_num, True)
    svg = fig.to_svg()
    assert "2024/01/01" in svg or "2024" in svg

    # _is_ticklabel_on across sides and loc variants (top-left a00 vs bottom-left a10)
    fig2, axs2 = plt.subplots(nrows=2, ncols=2)
    a00 = axs2[0, 0]
    a10 = axs2[1, 0]
    a00._format_meta["xticklabel_loc"] = False
    assert a00._is_ticklabel_on("bottom") is False
    a00._format_meta["xticklabel_loc"] = True
    assert a00._is_ticklabel_on("bottom") is False
    a00._format_meta["xticklabel_loc"] = "bottom"
    assert a00._is_ticklabel_on("bottom") is False
    a00._format_meta["xticklabel_loc"] = "unknown_loc"
    assert a00._is_ticklabel_on("bottom") is False
    a10._format_meta["xticklabel_loc"] = "bottom"
    assert a10._is_ticklabel_on("bottom") is True
    a00._format_meta["yticklabel_loc"] = "left"
    assert a00._is_ticklabel_on("left") is True
    a00._format_meta["yticklabel_loc"] = "right"
    assert a00._is_ticklabel_on("right") is False
    a00._format_meta["xticklabel_loc"] = "top"
    assert a00._is_ticklabel_on("top") is False
    assert a00._is_ticklabel_on("nonsense") is False

    # Top and right panel suppression
    a00.panel("top")
    a00.panel("right")
    a00._format_meta["xticklabel_loc"] = "top"
    a00._format_meta["yticklabel_loc"] = "right"
    assert a00._is_ticklabel_on("top") is False
    assert a00._is_ticklabel_on("right") is False

    # Geo projection _gridlines_major branch
    fig_g, ax_g = plt.subplots(proj="merc")
    ax_g._gridlines_major = types.SimpleNamespace(left_labels=True, top_labels=False)
    assert ax_g._is_ticklabel_on("left") is True
    assert ax_g._is_ticklabel_on("top") is False

    # Axes.draw with detached figure
    orig_fig = ax._figure
    ax._figure = None
    ax.draw()
    ax._figure = orig_fig


def test_axes_format_setters_titles_limits_and_datetime() -> None:
    """Verify title/label/limit setters, invalid loc errors, datetime limits, and refresh hooks."""
    fig, ax = plt.subplots()
    ax.plot([1.0, 2.0, 3.0], [2.0, 4.0, 6.0])

    ax.set_title("Left Title", fontsize=13, loc="left", color="#114488")
    assert ax.get_title(loc="left") == "Left Title"
    with pytest.raises(ValueError, match="title loc"):
        ax.set_title("Bad", loc="diagonal")
    with pytest.raises(ValueError, match="title loc"):
        ax.get_title(loc="diagonal")

    ax.set_xlabel("Time ($t$)", visible=False)
    ax.set_ylabel("Signal ($y$)", visible=False)
    assert ax._xlabel_visible is False
    assert ax._ylabel_visible is False

    # No-op calls and xmin/xmax / ymin/ymax kwargs
    assert ax.set_xlim() is ax
    assert ax.set_xlim(None, None) is ax
    ax.set_xlim(xmin=0.5, xmax=3.5)
    assert ax.get_xlim()[0] == pytest.approx(0.5, abs=0.05)

    assert ax.set_ylim() is ax
    assert ax.set_ylim(None, None) is ax
    ax.set_ylim(ymin=1.0, ymax=7.0)
    assert ax.get_ylim()[1] == pytest.approx(7.0, abs=0.05)

    # Datetime limits on x and y
    fig_dt, ax_dt = plt.subplots()
    d0 = datetime.date(2024, 1, 1)
    d1 = datetime.date(2024, 6, 1)
    ax_dt.set_xlim(d0, d1)
    ax_dt.set_ylim(d0, d1)
    assert ax_dt._is_datetime_x is True
    assert ax_dt._is_datetime_y is True

    # set_ylim triggers _update_data_insets and _refresh_datashade_layers when present
    called = {"inset": 0, "ds": 0}
    ax._data_insets = [object()]
    ax._datashade_layers = [object()]
    ax._update_data_insets = lambda: called.__setitem__("inset", called["inset"] + 1)  # type: ignore[method-assign]
    ax._refresh_datashade_layers = lambda: called.__setitem__("ds", called["ds"] + 1)  # type: ignore[method-assign]
    ax.set_ylim(0.0, 10.0)
    assert called == {"inset": 1, "ds": 1}


def test_figure_lifecycle_delaxes_rebind_and_subplots_rebuild() -> None:
    """Verify delaxes cleanup, subplot/subplots rebuild, live viewer detach, and external spec."""
    fig = plt.figure(figsize=(5.0, 3.5), backend="svg")
    fig.format(suptitle="Header", typst_preamble="% custom preamble")
    ax1 = fig.subplot(index=1)
    assert ax1 is not None

    # Subplot with no args defaults to 1
    fig_single = plt.figure()
    ax_def = fig_single.subplot()
    ax_def.plot([0, 1], [0, 1])
    assert "<path" in fig_single.to_svg()

    # Panels + insets rebind during figure rebuild + datashade clear + live viewer detach
    ax1.plot([0, 1, 2], [1, 3, 2], label="S1")
    ax1.panel("right")
    ax1.inset((0.5, 0.5, 0.4, 0.4))
    ax1._datashade_layers = ["dummy"]
    fig._datashade_axes[ax1._id] = ax1

    class FakeViewer:
        def __init__(self) -> None:
            self.updates = 0

        def is_alive(self) -> bool:
            return True

        def update(self, _spec_json: str) -> bool:
            self.updates += 1
            return False  # forces _detach_live_sync()

    viewer = FakeViewer()
    fig._live_viewer = viewer
    axs_new = fig.subplots(ncols=2)
    assert len(axs_new) == 2
    assert viewer.updates >= 1
    assert fig._live_viewer is None

    # Calling fig.subplots() with no layout args formats and returns existing grid
    axs_again = fig.subplots(suptitle="Updated")
    assert len(axs_again) == 2

    # Pending 1D colorbar cleanup and figure patch cleanup during delaxes
    fig_del, axs_del = plt.subplots(ncols=2)
    axs_del[0].plot([0, 1], [1, 2], label="A")
    axs_del[0].colorbar(loc="r", queue=True)
    # Trigger figure patch canvas creation
    fig_del.add_artist(plt.patches.Rectangle((0.1, 0.1), 0.2, 0.2))
    fig_patch_ax = fig_del._figure_patch_axes
    fig_del.delaxes(axs_del[0])
    assert len(fig_del.axes) == 1
    if fig_patch_ax is not None:
        fig_del.delaxes(fig_patch_ax)
        assert fig_del._figure_patch_axes is None
        assert len(fig_del.patches) == 0


def test_figure_guides_queue_and_export_render_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify queued legends/colorbars, export render backends, TIFF external slots, and PNG fallback."""
    fig, ax = plt.subplots()
    for idx in range(5):
        ax.plot([0, 1, 2], [idx, idx + 1, idx + 2], label=f"Series {idx}")
    ax_twin = ax.twinx()
    ax_twin.plot([0, 1, 2], [5, 4, 3], label="Twin Series")

    # Auto-collect entries across main + twin axes
    entries = fig._collect_auto_entries_for_axes_ids({ax._id})
    labels = [e.get("label") for e in entries if isinstance(e, dict)]
    assert "Twin Series" in labels

    # Centered multi-row legend with >=4 entries selects ncols=3
    class EntryList(list):
        _auto_center = True
        _multi_row_ncols = 2

    el = EntryList(entries[:4])
    fig._emit_legend_from_kw(
        ("figure", None, None, None, None, None),
        {"loc": "b", "entries": el},
    )

    # Discrete empty colormap fallback
    fallback_cmap = fig._register_discrete_colors_cmap([])
    assert isinstance(fallback_cmap, str) and len(fallback_cmap) > 0

    # Queued colorbar merging with explicit vmin/vmax/norm and carried proxies
    fig_cb, axs_cb = plt.subplots(ncols=2)
    m1 = axs_cb[0].pcolormesh(np.arange(9).reshape(3, 3), vmin=0.0, vmax=8.0)
    m2 = axs_cb[1].pcolormesh(np.arange(9).reshape(3, 3) * 2.0, vmin=-1.0, vmax=20.0)
    cb_proxy = fig_cb.colorbar(m1, loc="r", queue=True)
    fig_cb.colorbar(m2, loc="r", queue=True, vmin=-2.0, vmax=25.0, norm="linear")
    assert cb_proxy is not None
    assert "<svg" in fig_cb.to_svg() and "25" in fig_cb.to_svg()

    # 1D colorbar slot with <= 6 series and inset with > 6 series
    fig_1d, ax_1d = plt.subplots()
    for i in range(4):
        ax_1d.plot([0, 1], [i, i + 1], label=f"L{i}")
    ax_1d.colorbar(loc="r", queue=True)
    svg_1d = fig_1d.to_svg()
    assert "<rect" in svg_1d or "<path" in svg_1d

    fig_ins, ax_ins = plt.subplots()
    for i in range(8):
        ax_ins.plot([0, 1], [i, i + 1], label=f"K{i}")
    ax_ins.colorbar(loc="ul", queue=True)
    assert "<rect" in fig_ins.to_svg() or "<path" in fig_ins.to_svg()

    # Export render paths: pdf, html, _effective_backend, to_tiff with external slots, to_embed_html
    fig_ex, ax_ex = plt.subplots(figsize=(3.0, 2.0), backend="svg")
    ax_ex.plot([0, 1, 2], [0, 1, 0])
    assert fig_ex._effective_backend(None) == "svg"
    pdf_bytes = fig_ex.render(backend="pdf")
    assert isinstance(pdf_bytes, bytes) and pdf_bytes.startswith(b"%PDF")
    html_str = fig_ex.render(backend="html")
    assert isinstance(html_str, str) and "<svg" in html_str

    # Attach an ExternalSlotPayload to exercise to_tiff + to_embed_html + _serialize_live_spec
    png_bytes = fig_ex.to_png(dpi=72)
    payload = ExternalSlotPayload(
        axes_id=ax_ex._id,
        box_mode="plot_box",
        rgba=np.full((8, 8, 4), 200, dtype=np.uint8),
        dpi=72.0,
    )
    fig_ex._external_slots[ax_ex._id] = payload
    tiff_auto = fig_ex.to_tiff(backend="svg", dpi=72)
    assert isinstance(tiff_auto, bytes) and len(tiff_auto) > 100
    tiff_alpha = fig_ex.to_tiff(dpi=72, alpha=True)
    assert isinstance(tiff_alpha, bytes) and len(tiff_alpha) > 100
    embed_html = fig_ex.to_embed_html()
    assert "<img" in embed_html or "<svg" in embed_html
    live_spec = fig_ex._serialize_live_spec()
    assert isinstance(live_spec, str) and "axes" in live_spec

    # Pre-import matplotlib.image before blocking PIL so fallback only hits PIL inside _decode_png_bytes_to_rgba
    import matplotlib.image as mpimg

    real_import = builtins.__import__

    def block_pil(name: str, *args: object, **kwargs: object) -> object:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("PIL blocked for fallback test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pil)
    rgba_direct = fig_ex._decode_png_bytes_to_rgba(png_bytes)
    assert (
        rgba_direct.ndim == 3
        and rgba_direct.shape[2] == 4
        and rgba_direct.dtype == np.uint8
    )

    # Exercise 2D gray and 3-ch RGB branches inside matplotlib imread fallback
    monkeypatch.setattr(
        mpimg, "imread", lambda *_a, **_kw: np.full((4, 5), 0.5, dtype=np.float32)
    )
    arr_2d = fig_ex._decode_png_bytes_to_rgba(png_bytes)
    assert arr_2d.shape == (4, 5, 4) and int(arr_2d[0, 0, 3]) == 255

    monkeypatch.setattr(
        mpimg, "imread", lambda *_a, **_kw: np.full((3, 4, 3), 0.25, dtype=np.float32)
    )
    arr_3d = fig_ex._decode_png_bytes_to_rgba(png_bytes)
    assert arr_3d.shape == (3, 4, 4) and int(arr_3d[0, 0, 3]) == 255
