"""Wave 3 long-tail behavioral tests for broken bands, seismology, stat brackets, curved quiver, spans, backends, and graphs."""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.backends import (
    _normalize_key,
    _render_matplotlib,
    _resolve_spec_key,
    get_backend,
    register_backend,
    render_figure,
    set_backend,
    unregister_backend,
)
from plotato.bio._stat_brackets_annotate import (
    _resolve_x_position,
    _unpack_pair,
    stat_annotate,
)
from plotato.geo_seismo_strat import (
    _coerce_moment_tensor,
    _eval_beachball_polarity,
    beachball,
    beachballs,
)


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


def test_broken_axis_bands_and_bars_spans_branches() -> None:
    """Verify BrokenAxes.fill_between and Axes.axhspan/area/areax/fill_betweenx branches."""
    bax = plt.sci_proj.broken_axes(xlims=((0.0, 5.0), (10.0, 15.0)))
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 11.0, 12.0],
            "y1": [1.0, 2.0, 3.0, 2.0],
            "y2": [0.0, 0.5, 1.0, 0.5],
        }
    )
    bax.fill_between(df, y1="y1", y2="y2", legend=True)
    bax.fill_between([1.0, 2.0, 3.0])
    bax.fill_between([], [], [])
    bax.fill_between([1.0, 2.0, 11.0, 12.0], [2.0], [0.0, 0.0, 0.0, 0.0])
    bax.fill_between(
        [1.0, 2.0, 3.0, 11.0, 12.0],
        [-1.0, 2.0, -0.5, 1.5, -1.0],
        0.0,
        negpos=True,
        where=[True, True, True, True, True],
        label="NegPosBand",
        legend=True,
    )
    bax.fill_between(
        [50.0, 60.0], [1.0, 2.0], [0.0, 0.0], label="OffRangeBand", legend=True
    )
    with pytest.raises(ValueError, match="requires x and y1"):
        bax.fill_between(x=None, y1=None)
    svg_b = bax.fig.to_svg()
    assert "NegPosBand" in svg_b and "<path" in svg_b

    # _axes_bars_spans: axhspan datetime + lw=0, single-arg area/areax, fill_betweenx variants
    fig, axs = plt.subplots(nrows=2, ncols=2)
    axs[0, 0].axhspan(
        datetime.date(2024, 1, 1), datetime.date(2024, 3, 1), linewidth=0.0
    )
    assert axs[0, 0]._is_datetime_y is True
    axs[0, 1].area([1.0, 3.0, 2.0])
    axs[1, 0].areax([1.0, 2.0, 1.5], label="AX", legend=True)
    axs[1, 1].fill_betweenx([1.0, 2.0, 3.0], facecolor=(0.1, 0.4, 0.8, 0.5), alpha=None)
    df_2 = pd.DataFrame({"c1": [1.0, 2.0, 3.0], "c2": [2.0, 3.0, 4.0]})
    axs[1, 1].fill_betweenx(
        [0.0, 1.0, 2.0], df_2, x2=0.5, colors=["#cc0000", "#0055cc"]
    )
    axs[1, 1].fill_betweenx(
        [0.0, 1.0, 2.0],
        np.array([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0]]),
        x2=0.0,
        color=["#225588", "#885522"],
        label="SingleLbl",
    )
    assert "<polygon" in fig.to_svg() or "<path" in fig.to_svg()


def test_geo_seismo_strat_beachball_variants_and_errors() -> None:
    """Verify moment tensor coercion, beachball width_pt/aspect_corr/label, and length validation."""
    mt = _coerce_moment_tensor(
        np.array([[1.0, 2.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0]])
    )
    assert mt.shape == (3, 3) and mt[0, 1] == pytest.approx(1.0)
    with pytest.raises(ValueError, match="focal_mechanism must be"):
        _coerce_moment_tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="schmidt.*wulff"):
        _eval_beachball_polarity(
            mt, np.zeros((2, 2)), np.zeros((2, 2)), projection="bogus"
        )

    fig, ax = plt.subplots()
    ax.format(xlim=(-5, 5), ylim=(-5, 5))
    beachball(
        ax,
        (30.0, 60.0, 90.0),
        xy=(0.0, 0.0),
        width_pt=24.0,
        aspect_corr=1.2,
        label="EQ1",
    )
    beachball(ax, np.zeros((3, 3)), xy=(2.0, 2.0), radius=0.5)
    assert "<path" in fig.to_svg() or "<polygon" in fig.to_svg()

    with pytest.raises(ValueError, match="length mismatch"):
        beachballs(ax, [(0, 45, 90), (90, 45, 0)], [0.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="radii and facecolors"):
        beachballs(ax, [(0, 45, 90), (90, 45, 0)], [0.0, 1.0], [0.0, 1.0], radii=[0.5])


def test_bio_stat_brackets_annotate_validation_and_overrides() -> None:
    """Verify _resolve_x_position, _unpack_pair, and stat_annotate error & override branches."""
    with pytest.raises(ValueError, match="group coordinate must be finite"):
        _resolve_x_position(
            float("nan"),
            tick_label_to_x={},
            cat_to_x={},
            ordered_hues=(),
            dodge_offsets=(),
        )
    assert (
        _resolve_x_position(
            "Ctrl",
            tick_label_to_x={"Ctrl": 0.0},
            cat_to_x={},
            ordered_hues=(),
            dodge_offsets=(),
        )
        == 0.0
    )
    assert (
        _resolve_x_position(
            "Treat",
            tick_label_to_x={},
            cat_to_x={"Treat": 1.0},
            ordered_hues=(),
            dodge_offsets=(),
        )
        == 1.0
    )
    with pytest.raises(ValueError, match="unknown hue level"):
        _resolve_x_position(
            ("Ctrl", "MissingHue"),
            tick_label_to_x={},
            cat_to_x={"Ctrl": 0.0},
            ordered_hues=("H1",),
            dodge_offsets=(0.0,),
        )

    with pytest.raises(ValueError, match="must contain"):
        _unpack_pair({"bad": 1}, 0)
    with pytest.raises(TypeError, match="must be a 2-, 3-, or 4-tuple"):
        _unpack_pair("not-a-pair", 0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="2 to 4 elements"):
        _unpack_pair((0,), 0)
    with pytest.raises(ValueError, match="third element"):
        _unpack_pair((0, 1, object()), 0)
    with pytest.raises(ValueError, match="fourth element"):
        _unpack_pair((0, 1, "*", "not-num"), 0)
    g1, g2, lbl, pval, yv = _unpack_pair((0, 1, 0.012, 5.0), 0)
    assert (g1, g2, lbl, pval, yv) == (
        0,
        1,
        None,
        pytest.approx(0.012),
        pytest.approx(5.0),
    )

    fig, ax = plt.subplots()
    ax.boxplot([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], labels=["A", "B"])
    stat_annotate(
        ax,
        [(0, 1, 0.01, float("nan"))],
        pvalues=["p < 0.01"],
        labels=["Sig!"],
    )
    assert "Sig!" in fig.to_svg()

    with pytest.raises(ValueError, match="pvalues entry"):
        stat_annotate(ax, [(0, 1)], pvalues=[object()])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="could not find sample data"):
        stat_annotate(ax, [(0, 99)], data={"0": [1.0, 2.0, 3.0]})


def test_extra_flow_curved_quiver_and_network_graph_branches() -> None:
    """Verify curved_quiver 1D scatter/reversed grid/constant color and graph pos/loops/labels."""
    fig, axs = plt.subplots(nrows=2, ncols=2)
    # 1D scattered vectors + scalar c
    rng = np.random.default_rng(5)
    xs = rng.uniform(-2.0, 2.0, 30)
    ys = rng.uniform(-2.0, 2.0, 30)
    axs[0, 0].curved_quiver(xs, ys, -ys, xs, c=np.hypot(xs, ys), grains=(4, 4))

    # Reversed xg and yg + color_field + 2D linewidth + constant color
    xg = np.linspace(3.0, -3.0, 8)
    yg = np.linspace(3.0, -3.0, 8)
    xx, yy = np.meshgrid(xg, yg)
    u = np.ones_like(xx)
    v = np.full_like(yy, 0.5)
    axs[0, 1].curved_quiver(
        xg, yg, u, v, c=np.ones_like(xx), linewidth=np.full_like(xx, 1.5), grains=(4, 4)
    )
    axs[0, 1].curved_quiver(xg, yg, u, v, color=(0.2, 0.5, 0.8), grains=3)
    axs[0, 1].curved_quiver(xg, yg, u, v, color=123, grains=3)  # type: ignore[arg-type]

    # Early returns & error
    assert (
        axs[0, 1].curved_quiver([0.0], [0.0], np.ones((1, 1)), np.ones((1, 1)))
        is axs[0, 1]
    )
    assert (
        axs[0, 1].curved_quiver(xg, yg, np.zeros_like(xx), np.zeros_like(yy))
        is axs[0, 1]
    )
    with pytest.raises(ValueError, match="2D vector arrays or 1D"):
        axs[0, 1].curved_quiver(xg, yg, np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))

    # Graph empty, self-loop, directed, pos dict/array, color sequences, labels variants
    empty_res = axs[1, 0].graph([])
    assert empty_res[0].get_offsets().shape == (0, 2)

    axs[1, 0].graph(
        [("A", "B"), ("A", "A")],
        pos={"A": (0.0, 0.0), "B": (1.0, 1.0)},
        directed=True,
        edge_color=["#cc0000", "#0055cc"],
        node_color=["#11aa33", "#aa11aa"],
        labels={"A": "NodeA"},
    )
    axs[1, 1].graph(
        [("A", "B")],
        pos=np.array([[0.0, 0.0], [1.0, 1.0]]),
        node_color=(0.2, 0.4, 0.6),
        labels=["OnlyFirst"],
    )
    axs[1, 1].graph([("A", "B")], labels=False)
    axs[1, 1].graph([("A", "B")], labels=True)
    with pytest.raises(ValueError, match="pos shape"):
        axs[1, 1].graph([("A", "B")], pos=np.zeros((3, 2)))

    svg = fig.to_svg()
    assert "NodeA" in svg and "OnlyFirst" in svg


def test_backends_matplotlib_render_and_registry_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify matplotlib figure rendering, key normalization, backend mode routing, and unregister."""
    import io

    from matplotlib.figure import Figure as MplFigure
    from PIL import Image as PilImage

    from plotato.backends import list_backends

    mpl_fig = MplFigure(figsize=(2.0, 1.5))
    mpl_ax = mpl_fig.add_subplot(111)
    mpl_ax.plot([0, 1], [0, 1], color="#cc2244")
    assert _render_matplotlib(mpl_fig, return_figure=True) is mpl_fig
    svg_out = _render_matplotlib(mpl_fig, format="svg", dpi=72)
    assert (
        isinstance(svg_out, str)
        and "<svg" in svg_out
        and "<path" in svg_out
        and "#cc2244" in svg_out.lower()
    )
    png_out = _render_matplotlib(mpl_fig, format="png", dpi=72)
    assert isinstance(png_out, bytes)
    with PilImage.open(io.BytesIO(png_out)) as mpl_im:
        mpl_im.load()
        assert mpl_im.size == (144, 108)
        mpl_arr = np.asarray(mpl_im.convert("RGB"), dtype=np.uint8)
        assert int(np.ptp(mpl_arr)) > 50

    fig, ax = plt.subplots(figsize=(2.5, 1.8))
    ax.plot([0, 1, 2], [0, 1, 0], color="#1d4ed8")
    converted = _render_matplotlib(fig, return_figure=True)
    assert isinstance(converted, MplFigure)

    with pytest.raises(TypeError, match="Backend name must be a str"):
        _normalize_key(123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="must not be empty"):
        _normalize_key("   ")
    assert _resolve_spec_key("wgpu-fast") == "wgpu"

    with pytest.raises(TypeError, match="renderer must be callable"):
        register_backend("bad_cb", 123)  # type: ignore[arg-type]

    # Verify wgpu-fast and wgpu-quality forward exact backend mode & dpi to to_png
    recorded_calls: list[dict[str, object]] = []

    class _RecordingFig:
        def to_png(self, **kwargs: object) -> bytes:
            recorded_calls.append(dict(kwargs))
            return b"recorded"

    rec_fig = _RecordingFig()
    assert render_figure(rec_fig, backend="wgpu-fast", dpi=72) == b"recorded"  # type: ignore[arg-type]
    assert render_figure(rec_fig, backend="wgpu-quality", dpi=96) == b"recorded"  # type: ignore[arg-type]
    assert recorded_calls == [
        {"dpi": 72, "backend": "wgpu-fast"},
        {"dpi": 96, "backend": "wgpu-quality"},
    ]

    prev = get_backend()
    try:
        register_backend("custom_w3_test", lambda _f, **_kw: "custom-ok")
        set_backend("custom_w3_test")
        assert get_backend() == "custom_w3_test"
        unregister_backend("custom_w3_test")
        assert get_backend() == "wgpu"
        # Render real PNGs via wgpu-fast and wgpu-quality, recording native calls and decoding with Pillow
        native_calls: list[tuple[object, object]] = []
        orig_to_png_with_backend = type(fig._handle).to_png_with_backend

        def _recording_to_png_with_backend(
            self_handle: object, dpi: object = None, backend: object = None
        ) -> bytes:
            if self_handle is fig._handle:
                native_calls.append((dpi, backend))
            return orig_to_png_with_backend(self_handle, dpi=dpi, backend=backend)

        with monkeypatch.context() as mp:
            mp.setattr(
                type(fig._handle),
                "to_png_with_backend",
                _recording_to_png_with_backend,
            )
            out_fast = render_figure(fig, backend="wgpu-fast", dpi=72)
            out_qual = render_figure(fig, backend="wgpu-quality", dpi=72)
        assert native_calls == [(72, "wgpu-fast"), (72, "wgpu-quality")]
        assert isinstance(out_fast, bytes) and isinstance(out_qual, bytes)
        for raw_png in (out_fast, out_qual):
            with PilImage.open(io.BytesIO(raw_png)) as im:
                im.load()
                assert im.size == (180, 130)
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                assert int(np.ptp(arr)) > 50
    finally:
        if "custom_w3_test" in list_backends():
            unregister_backend("custom_w3_test")
        set_backend(prev)
