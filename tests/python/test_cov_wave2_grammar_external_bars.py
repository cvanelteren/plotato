"""Wave 2 behavioral coverage tests for Grammar+, external capture/composite, and axes bar helpers."""

from __future__ import annotations

import re
from collections.abc import Iterator

import matplotlib.pyplot as mplt
import numpy as np
import pytest

import plotato as plt
from plotato._external_capture import (
    _extract_svg_body_and_viewbox,
    _namespace_svg_ids,
    _render_mpl_rgba,
    _render_mpl_svg,
    embed_matplotlib,
    from_matplotlib,
    matplotlib_axes_context,
)
from plotato._grammar_data import (
    _build_axis_scale,
    _has_arrow_c_stream,
    _normalize_col_array,
    _prepare_native_data,
)
from plotato._grammar_plus_core import (
    Aes,
    _coerce_mapping,
    _column_to_categories,
    _column_to_float_array,
    _compute_gaussian_kde,
    _extract_columns_dict,
    _resolve_fixed_color,
    aes,
    ggplot,
)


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


def test_grammar_plus_core_and_data_extraction() -> None:
    pd = pytest.importorskip("pandas")
    pa = pytest.importorskip("pyarrow")

    # _extract_columns_dict across dict, pandas, pyarrow, None, and invalid type
    assert _extract_columns_dict(None) == {}
    d_cols = _extract_columns_dict({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})
    assert set(d_cols) == {"x", "y"}
    df = pd.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0], "g": ["A", "B", "A"]}
    )
    assert set(_extract_columns_dict(df)) == {"x", "y", "g"}
    tbl = pa.table({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    assert set(_extract_columns_dict(tbl)) == {"x", "y"}
    with pytest.raises(TypeError, match="Unsupported tabular data"):
        _extract_columns_dict(123)  # type: ignore[arg-type]

    # Column helpers, KDE edge cases, _coerce_mapping, _resolve_fixed_color
    fa = _column_to_float_array([1.0, None, "bad", 4])
    assert fa[0] == 1.0 and np.isnan(fa[1]) and np.isnan(fa[2]) and fa[3] == 4.0
    cats = _column_to_categories(["a", None, float("nan"), 7])
    assert cats == ["a", None, None, "7"]

    gx0, gd0 = _compute_gaussian_kde(np.array([np.nan]))
    assert gx0.size == 0 and gd0.size == 0
    gx1, gd1 = _compute_gaussian_kde(np.array([5.0]), n_points=32)
    assert gx1.size == 32 and float(np.max(gd1)) > 0.0
    gx2, gd2 = _compute_gaussian_kde(np.linspace(0.0, 10.0, 40), n_points=64)
    assert gx2.size == 64 and float(np.max(gd2)) > 0.0

    assert _coerce_mapping(None) is None
    assert isinstance(_coerce_mapping({"x": "a", "y": "b"}), Aes)
    with pytest.raises(TypeError, match="mapping must be"):
        _coerce_mapping(123)  # type: ignore[arg-type]
    assert _resolve_fixed_color(color="#111", fill="#222", fill_primary=True) == (
        "#222",
        "#111",
    )
    assert _resolve_fixed_color(colour="#333", fill_primary=False) == ("#333", None)

    # _grammar_data native data preparation & scale builder
    norm_s = _normalize_col_array(["x", "y", "z"])
    assert len(norm_s) == 3
    assert _has_arrow_c_stream(tbl) is True
    assert _has_arrow_c_stream({"a": [1]}) is False
    prep_df = _prepare_native_data(df)
    assert prep_df is not None
    prep_dict = _prepare_native_data({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    assert prep_dict is not None
    assert (
        _build_axis_scale(
            "log", base=10.0, linthresh=1.0, linscale=1.0, linear_width=1.0
        )
        is not None
    )
    assert (
        _build_axis_scale(
            "symlog", base=10.0, linthresh=1.0, linscale=1.0, linear_width=1.0
        )
        is not None
    )

    # ggplot full pipeline with aes, geom_point, geom_line, geom_density, labs, error on unknown kwarg
    with pytest.raises(TypeError, match="unexpected aesthetic"):
        ggplot(df, bogus_aes="x")
    m = aes(
        "x",
        "y",
        colour="g",
        size="y",
        shape="g",
        alpha=0.85,
        group="g",
        ymin="x",
        ymax="y",
        label="g",
    )
    assert m.to_grammar_aes()["color"] == "g" and m.to_dict()["alpha"] == 0.85
    p = (
        ggplot(df, {"x": "x", "y": "y"})
        + aes(color="g", alpha=0.8)
        + plt.geom_point()
        + plt.geom_line()
        + plt.labs(title="GG Test", xlabel="X ($x$)", ylabel="Y ($y$)")
    )
    svg_gg = p.render().to_svg()
    assert "GG Test" in svg_gg


def test_grammar_plus_xarray_column_extraction() -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset({"v": (("i",), [1.0, 2.0, 3.0])}, coords={"i": [0, 1, 2]})
    cols = _extract_columns_dict(ds)
    assert set(cols) == {"v", "i"} and len(cols["v"]) == 3


def test_grammar_plus_duckdb_column_extraction() -> None:
    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql("SELECT 1.0 AS x, 2.0 AS y UNION ALL SELECT 2.0 AS x, 4.0 AS y")
    cols = _extract_columns_dict(rel)
    assert set(cols) == {"x", "y"} and len(cols["x"]) == 2


def test_external_capture_and_composite_figure() -> None:
    # Build a tiny Matplotlib figure and capture / embed it into a Plotato composite figure
    mfig, max_ = mplt.subplots(figsize=(2.4, 1.8), dpi=96)
    max_.plot([0, 1, 2], [0, 1, 0.5], color="#2563eb")
    max_.set_title("MPL Panel")
    try:
        svg_raw = _render_mpl_svg(mfig)
        ns_svg = _namespace_svg_ids(svg_raw, "slot0")
        body, vb, _defs = _extract_svg_body_and_viewbox(ns_svg)
        assert body and vb is not None
        rgba = _render_mpl_rgba(mfig)
        assert (
            rgba.ndim == 3
            and rgba.shape[2] == 4
            and rgba.shape[0] > 50
            and rgba.shape[1] > 50
        )

        pfig, paxs = plt.subplots(ncols=2, refwidth=2.6)
        paxs[0].plot([0.0, 2.0], [1.0, 3.0], color="#dc2626")
        paxs[0].format(title="Native Panel")
        embed_matplotlib(paxs[1], mfig)
        svg = pfig.to_svg()
        png = pfig.to_png(dpi=96)
        pdf = pfig.to_pdf()
        html = pfig.to_html()
        assert "Native Panel" in svg and "MPL Panel" in svg
        assert png[:8] == b"\x89PNG\r\n\x1a\n" and pdf.startswith(b"%PDF-")
        assert (
            "Native Panel" in html
            and "MPL Panel" in html
            and "#2563eb" in html
            and "#dc2626" in html
        )

        # from_matplotlib + matplotlib_axes_context
        wrapped_svg = from_matplotlib(mfig).to_svg()
        assert "MPL Panel" in wrapped_svg
        assert re.search(r"<path\b[^>]*#2563eb", wrapped_svg) is not None

        pfig2, pax2 = plt.subplots(refwidth=2.6)
        with matplotlib_axes_context(pax2) as mpl_ax:
            mpl_ax.plot([0, 1, 2], [2, 1, 3], color="#0f766e")
        ctx_svg = pfig2.to_svg()
        assert re.search(r"<path\b[^>]*#0f766e", ctx_svg) is not None
    finally:
        mplt.close(mfig)


def test_axes_bars_grouped_stacked_pie_and_bar_variants() -> None:
    fig, axs = plt.subplots(nrows=2, ncols=2, share=False, refwidth=2.8)

    # Grouped bar with data/hue, stacked bar, barh with yerr/xerr, hatches, labels
    tbl = {
        "cat": ["Q1", "Q2", "Q3", "Q1", "Q2", "Q3"],
        "val": [12.0, 18.0, 15.0, 9.0, 21.0, 17.0],
        "series": ["A", "A", "A", "B", "B", "B"],
    }
    axs[0, 0].bar(
        data=tbl,
        x="cat",
        y="val",
        hue="series",
        edgecolor="#0f172a",
        hatch="/",
        legend="ul",
    )
    axs[0, 1].barh(
        ["Row1", "Row2", "Row3"],
        np.array([[4.0, 6.0], [5.0, 3.0], [7.0, 2.0]]),
        stack=True,
        labels=["Part1", "Part2"],
        color=["#2563eb", "#16a34a"],
        legend="ur",
    )

    # Bar with negpos, absolute_width, bottom/left offset, yerr
    x_bar = np.arange(4, dtype=float)
    y_bar = np.array([3.0, -2.0, 4.5, -1.5])
    axs[1, 0].bar(
        x_bar,
        y_bar,
        yerr=0.4,
        negpos=True,
        poscolor="#16a34a",
        negcolor="#dc2626",
        edgecolor="#1e293b",
        label="Delta",
    )

    # Pie chart with explode, autopct, edgecolor, colors, startangle
    axs[1, 1].pie(
        [35.0, 25.0, 22.0, 18.0],
        labels=["Alpha", "Beta", "Gamma", "Delta"],
        colors=["#2563eb", "#16a34a", "#f59e0b", "#dc2626"],
        explode=[0.08, 0.0, 0.0, 0.0],
        autopct="%1.0f%%",
        startangle=90.0,
        edgecolor="#ffffff",
    )

    svg = fig.to_svg()
    assert "Q1" in svg and "Part1" in svg and "Alpha" in svg and "35" in svg
    pos_rects = re.findall(
        r'<rect\b[^>]*width="([0-9.]+)"[^>]*height="([0-9.]+)"[^>]*fill="#16a34a"',
        svg,
    )
    neg_rects = re.findall(
        r'<rect\b[^>]*width="([0-9.]+)"[^>]*height="([0-9.]+)"[^>]*fill="#dc2626"',
        svg,
    )
    assert len(pos_rects) >= 2 and all(
        float(w) > 0.0 and float(h) > 0.0 for w, h in pos_rects
    )
    assert len(neg_rects) >= 2 and all(
        float(w) > 0.0 and float(h) > 0.0 for w, h in neg_rects
    )
