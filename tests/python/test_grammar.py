"""Tests for Plotato's Rust-native Arrow declarative grammar (`plt.grammar` / `Grammar`)."""

from __future__ import annotations

import json

import numpy as np
import pytest

import plotato as plt


def _sample_dict() -> dict[str, object]:
    xs, ys, ymins, ymaxs, groups, cohorts, doses, scores, weights = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    for ri, dose in enumerate(("Low", "High")):
        for ci, cohort in enumerate(("Alpha", "Beta", "Gamma")):
            for gi, grp in enumerate(("Control", "Treated")):
                for step in range(1, 9):
                    xv = float(step)
                    yv = 1.0 + 1.4 * ri + (0.5 + 0.3 * gi + 0.15 * ci) * xv
                    xs.append(xv)
                    ys.append(yv)
                    ymins.append(yv - 0.35)
                    ymaxs.append(yv + 0.35)
                    groups.append(grp)
                    cohorts.append(cohort)
                    doses.append(dose)
                    scores.append(xv * 10.0 + ci * 4.0)
                    weights.append(float((step % 4) + 1))
    return {
        "x": np.array(xs, dtype=np.float64),
        "y": np.array(ys, dtype=np.float64),
        "ymin": np.array(ymins, dtype=np.float64),
        "ymax": np.array(ymaxs, dtype=np.float64),
        "treatment": groups,
        "cohort": cohorts,
        "dose": doses,
        "score": np.array(scores, dtype=np.float64),
        "weight": np.array(weights, dtype=np.float64),
    }


def test_grammar_dict_facet_grid_point_smooth_and_exports(tmp_path):
    data = _sample_dict()
    g = (
        plt.grammar(data, x="x", y="y", color="treatment", size="weight")
        .geom_point(alpha=0.85)
        .geom_smooth(method="ols", se=True)
        .geom_hline(4.0)
        .facet_grid(rows="dose", cols="cohort", share_x=True, share_y=True)
        .labs(
            title="Python Grammar Grid",
            xlabel="Time ($t$)",
            ylabel="Response ($y$)",
        )
        .theme("ultraplot", abc="(a)")
    )

    fig = g.render()
    spec = json.loads(fig.to_json())
    assert spec["grid"]["nrows"] == 2
    assert spec["grid"]["ncols"] == 3
    assert len(fig.axes) == 6

    svg = fig.to_svg()
    assert svg.startswith("<svg")
    assert "Python Grammar Grid" in svg
    assert "Control" in svg
    assert "Treated" in svg

    pdf_path = tmp_path / "grammar_grid.pdf"
    png_path = tmp_path / "grammar_grid.png"
    g.save(pdf_path)
    g.save(png_path)
    assert pdf_path.read_bytes().startswith(b"%PDF-")
    assert png_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")


def test_grammar_pandas_dataframe_all_geoms():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(_sample_dict())

    # Ribbon + line + vline + facet_wrap
    svg_ribbon = (
        plt.grammar(df, x="x", y="y", ymin="ymin", ymax="ymax", hue="treatment")
        .geom_ribbon(alpha=0.25)
        .geom_line(sort_x=True)
        .geom_vline(4.5)
        .facet_wrap("cohort", ncol=2, scales="free_y")
        .title("Pandas Ribbon + Line")
        .to_svg()
    )
    assert "Pandas Ribbon + Line" in svg_ribbon
    assert "cohort = Alpha" in svg_ribbon

    # Histogram
    svg_hist = (
        plt.grammar(df, x="y", hue="treatment")
        .geom_hist(bins=8, density=True)
        .facet_wrap("dose", ncol=2)
        .to_svg()
    )
    assert svg_hist.startswith("<svg")

    # Box & Violin
    svg_box = (
        plt.grammar(df, x="cohort", y="y", color="treatment")
        .geom_box(show_means=True)
        .facet_wrap("dose", ncol=2)
        .to_svg()
    )
    assert svg_box.startswith("<svg")

    svg_violin = (
        plt.grammar(df, x="cohort", y="y", color="treatment")
        .geom_violin()
        .facet_wrap("dose", ncol=2)
        .to_svg()
    )
    assert svg_violin.startswith("<svg")

    # Area + Bar + LOESS + Rolling
    agg = df.groupby(["cohort", "treatment"], as_index=False)["y"].mean()
    svg_bar = (
        plt.grammar(agg, x="cohort", y="y", color="treatment")
        .geom_bar(position="dodge")
        .to_svg()
    )
    assert svg_bar.startswith("<svg")

    svg_loess = (
        plt.grammar(df, x="x", y="y", color="treatment")
        .geom_point()
        .geom_smooth(method="loess", span=0.7, se=True)
        .scale_y("log")
        .to_svg()
    )
    assert svg_loess.startswith("<svg")

    svg_roll = (
        plt.grammar(df, x="x", y="y", color="treatment")
        .geom_area(position="stack")
        .geom_smooth(method="rolling", window=3, se=False)
        .to_svg()
    )
    assert svg_roll.startswith("<svg")


def test_grammar_pyarrow_arrow_c_stream_ingestion():
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table(_sample_dict())
    assert hasattr(tbl, "__arrow_c_stream__")

    fig = (
        plt.grammar(tbl, x="x", y="y", color="score", shape="treatment")
        .geom_point()
        .scale_color(palette="Viridis", discrete=False)
        .facet_wrap("cohort", ncol=3, scales="fixed")
        .title("PyArrow C Stream")
        .render()
    )
    spec = json.loads(fig.to_json())
    assert spec["grid"]["nrows"] == 1
    assert spec["grid"]["ncols"] == 3
    assert len(fig.axes) == 3
    svg = fig.to_svg()
    assert "PyArrow C Stream" in svg
    assert "score" in svg


def test_grammar_polars_or_ducktyped_polars():
    data = _sample_dict()
    try:
        import polars as pl

        df = pl.DataFrame(data)
    except ImportError:
        pa = pytest.importorskip("pyarrow")

        class _DuckPolarsDF:
            __module__ = "polars.dataframe.frame"

            def __init__(self, d):
                self._d = d
                self.columns = list(d.keys())

            def get_column(self, name):
                return self._d[name]

            def __arrow_c_stream__(self, requested_schema=None):
                return pa.table(self._d).__arrow_c_stream__(requested_schema)

        df = _DuckPolarsDF(data)

    svg = (
        plt.grammar(df, x="x", y="y", hue="treatment")
        .geom_point()
        .geom_smooth(method="ols", se=True)
        .facet_wrap("cohort", ncol=3)
        .title("Polars Grammar")
        .to_svg()
    )
    assert "Polars Grammar" in svg


def test_grammar_duckdb_relation():
    duckdb = pytest.importorskip("duckdb")
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(_sample_dict())
    rel = duckdb.sql("SELECT x, y, treatment, cohort FROM df")

    svg = (
        plt.grammar(rel, x="x", y="y", color="treatment")
        .geom_point()
        .facet_wrap("cohort", ncol=3)
        .title("DuckDB Grammar")
        .to_svg()
    )
    assert "DuckDB Grammar" in svg


def test_grammar_empty_facet_and_immutability():
    # Accessing plt.Grammar before plt.grammar must never shadow the plt.grammar function.
    cls = plt.Grammar
    assert callable(plt.grammar)
    data = {
        "x": [1.0, 2.0, 3.0, 4.0],
        "y": [2.0, 4.0, 1.5, 3.5],
        "r": ["Low", "Low", "High", "High"],
        "c": ["A", "A", "B", "B"],
    }
    base = plt.grammar(data, x="x", y="y")
    assert isinstance(base, cls)
    g1 = base.geom_point().facet_grid(rows="r", cols="c")
    g2 = base.geom_line().facet_wrap("r", ncol=2)

    assert len(base.to_spec_dict()["layers"]) == 0
    assert len(g1.to_spec_dict()["layers"]) == 1
    assert len(g2.to_spec_dict()["layers"]) == 1

    fig = g1.render()
    spec = json.loads(fig.to_json())
    assert spec["grid"]["nrows"] == 2
    assert spec["grid"]["ncols"] == 2
    assert len(fig.axes) == 4
    assert fig.to_svg().startswith("<svg")
