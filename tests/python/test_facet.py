"""Comprehensive tests for declarative DataFrame faceting (`plt.facet` and `FacetGrid`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import plotato as plt
import pytest
from plotato.axes import Axes
from plotato.codemode import plotato_exec, plotato_schema
from plotato.facet import FacetGrid, facet

# ── Helpers & fixtures ──────────────────────────────────────────────────────


def _sample_dict() -> dict[str, list[Any]]:
    """Small deterministic tidy dataset with 2 rows x 3 cols x 2 hues."""
    rng = np.random.default_rng(42)
    rows: list[str] = []
    cols: list[str] = []
    hues: list[str] = []
    cats: list[str] = []
    xs: list[float] = []
    ys: list[float] = []
    for r in ("R1", "R2"):
        for c in ("C1", "C2", "C3"):
            for h in ("H1", "H2"):
                for k, cat in enumerate(("low", "mid", "high")):
                    base_x = float(k + 1) + (0.2 if h == "H2" else 0.0)
                    base_y = (
                        2.0 * base_x
                        + (1.5 if r == "R2" else 0.0)
                        + (0.5 if c == "C2" else (1.0 if c == "C3" else 0.0))
                        + (0.8 if h == "H2" else 0.0)
                        + float(rng.normal(0.0, 0.15))
                    )
                    rows.append(r)
                    cols.append(c)
                    hues.append(h)
                    cats.append(cat)
                    xs.append(base_x)
                    ys.append(base_y)
    return {
        "x": xs,
        "y": ys,
        "row": rows,
        "col": cols,
        "hue": hues,
        "cat": cats,
    }


def _hex_to_rgb_tuple(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.lstrip("#")
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))  # type: ignore[return-value]


def _extract_series_rgb(series_entry: dict[str, Any]) -> tuple[float, float, float]:
    payload = next(iter(series_entry.values()))
    c = payload["color"]
    return (float(c["r"]), float(c["g"]), float(c["b"]))


# ── 1. Public exports & shadow protection ───────────────────────────────────


def test_public_exports_and_shadow_protection() -> None:
    assert "facet" in plt.__all__
    assert "FacetGrid" in plt.__all__
    assert plt.facet is facet
    assert plt.FacetGrid is FacetGrid
    # Importing submodule must not shadow `plt.facet` with the module object.
    import plotato.facet  # noqa: F401

    assert callable(plt.facet)
    assert plt.facet is facet


# ── 2. Grid topologies & col_wrap ───────────────────────────────────────────


def test_grid_topologies_single_col_row_and_2d() -> None:
    d = _sample_dict()

    # Single facet (neither row nor col)
    g0 = plt.facet(d, x="x", y="y")
    assert (g0.nrows, g0.ncols) == (1, 1)
    assert list(g0.axes_dict.keys()) == [None]
    assert g0.figure is g0.fig
    assert g0.axes is g0.axs
    assert "FacetGrid(" in repr(g0)
    assert "<svg" in g0.to_svg()

    # col only
    gc = plt.facet(d, x="x", y="y", col="col")
    assert (gc.nrows, gc.ncols) == (1, 3)
    assert gc.col_names == ["C1", "C2", "C3"]
    assert gc.row_names == []
    assert list(gc.axes_dict.keys()) == ["C1", "C2", "C3"]
    svg_c = gc.to_svg()
    for name in ("col = C1", "col = C2", "col = C3"):
        assert name in svg_c

    # row only
    gr = plt.facet(d, x="x", y="y", row="row")
    assert (gr.nrows, gr.ncols) == (2, 1)
    assert gr.row_names == ["R1", "R2"]
    assert list(gr.axes_dict.keys()) == ["R1", "R2"]
    svg_r = gr.to_svg()
    assert "row = R1" in svg_r and "row = R2" in svg_r

    # row + col 2D grid
    g2 = plt.facet(d, x="x", y="y", row="row", col="col")
    assert (g2.nrows, g2.ncols) == (2, 3)
    assert len(g2.axes_dict) == 6
    assert ("R1", "C1") in g2.axes_dict
    assert ("R2", "C3") in g2.axes_dict
    svg_2 = g2.to_svg()
    assert "row = R1 | col = C1" in svg_2
    assert "row = R2 | col = C3" in svg_2


def test_col_wrap_hides_trailing_unused_cells_and_preserves_abc() -> None:
    data = {
        "x": [1, 2, 3] * 5,
        "y": [float(i) for i in range(15)],
        "panel": [p for p in ("P1", "P2", "P3", "P4", "P5") for _ in range(3)],
    }
    g = plt.facet(data, x="x", y="y", col="panel", col_wrap=3, abc="a.")
    assert (g.nrows, g.ncols) == (2, 3)
    assert len(g.axes_dict) == 5
    assert len(g._unused_axes) == 1

    # Format call must NOT re-enable grid/spines on the hidden trailing cell.
    g.format(grid=True, ylim=(-1, 16))

    spec = json.loads(g.to_json())
    assert len(spec["axes"]) == 6
    hidden_cfg = spec["axes"][5]["config"]
    assert hidden_cfg["spines"] == {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    }
    assert hidden_cfg["xticks"] == []
    assert hidden_cfg["yticks"] == []
    assert hidden_cfg["grid_x"] is False
    assert hidden_cfg["grid_y"] is False

    svg = g.to_svg()
    assert "panel = P1" in svg
    assert "panel = P5" in svg
    assert "a." in svg and "e." in svg
    assert "f." not in svg


def test_single_level_facet_and_sparse_empty_cell() -> None:
    single = {"x": [1, 2, 3], "y": [4, 5, 6], "col": ["only", "only", "only"]}
    g1 = plt.facet(single, x="x", y="y", col="col")
    assert (g1.nrows, g1.ncols) == (1, 1)
    assert "col = only" in g1.to_svg()

    # 2x2 grid where (R2, C2) has zero rows
    sparse = {
        "x": [1, 2, 1, 2, 1, 2],
        "y": [1, 2, 2, 3, 3, 4],
        "r": ["R1", "R1", "R1", "R1", "R2", "R2"],
        "c": ["C1", "C1", "C2", "C2", "C1", "C1"],
    }
    g2 = plt.facet(sparse, x="x", y="y", row="r", col="c")
    assert (g2.nrows, g2.ncols) == (2, 2)
    spec = json.loads(g2.to_json())
    assert len(spec["axes"][3]["series"]) == 0
    assert len(g2.to_svg()) > 500


# ── 3. Hue consistency, order, palette & single shared legend ───────────────


def test_hue_color_consistency_when_facet_lacks_hue_level() -> None:
    # Facet A has g1 + g2; Facet B has ONLY g2; Facet C has ONLY g1.
    data = {
        "x": [1, 2, 3, 4, 1, 2, 1, 2],
        "y": [2, 3, 4, 5, 6, 7, 1, 2],
        "panel": ["A", "A", "A", "A", "B", "B", "C", "C"],
        "grp": ["g1", "g1", "g2", "g2", "g2", "g2", "g1", "g1"],
    }
    custom_palette = {"g1": "#e41a1c", "g2": "#377eb8"}
    g = plt.facet(
        data,
        x="x",
        y="y",
        col="panel",
        hue="grp",
        palette=custom_palette,
        legend_title="Group",
    )

    assert g.hue_names == ["g1", "g2"]
    assert g.palette == {"g1": "#e41a1c", "g2": "#377eb8"}
    assert g.hue_colors == custom_palette

    spec = json.loads(g.to_json())
    rgb_g1 = _hex_to_rgb_tuple("#e41a1c")
    rgb_g2 = _hex_to_rgb_tuple("#377eb8")

    # Facet A: 2 series (g1 then g2)
    assert _extract_series_rgb(spec["axes"][0]["series"][0]) == pytest.approx(
        rgb_g1, abs=1e-2
    )
    assert _extract_series_rgb(spec["axes"][0]["series"][1]) == pytest.approx(
        rgb_g2, abs=1e-2
    )
    # Facet B: only g2 — MUST still have g2's blue color (NOT g1's red)!
    assert len(spec["axes"][1]["series"]) == 1
    assert _extract_series_rgb(spec["axes"][1]["series"][0]) == pytest.approx(
        rgb_g2, abs=1e-2
    )
    # Facet C: only g1 — MUST have g1's red color!
    assert len(spec["axes"][2]["series"]) == 1
    assert _extract_series_rgb(spec["axes"][2]["series"][0]) == pytest.approx(
        rgb_g1, abs=1e-2
    )

    # Single shared figure-level legend (NOT per-panel legends)
    legend_guides = [gd for gd in spec.get("guides", []) if "Legend" in gd]
    assert len(legend_guides) == 1
    assert [e["label"] for e in legend_guides[0]["Legend"]["entries"]] == ["g1", "g2"]
    svg = g.to_svg()
    assert "Group" in svg
    assert "g1" in svg and "g2" in svg


def test_explicit_orders_palettes_and_legend_control() -> None:
    d = _sample_dict()
    g = plt.facet(
        d,
        x="x",
        y="y",
        row="row",
        col="col",
        hue="hue",
        row_order=["R2", "R1"],
        col_order=["C3", "C1"],
        hue_order=["H2", "H1"],
        palette=["#1b9e77", "#d95f02"],
        legend_loc="b",
    )
    assert g.row_names == ["R2", "R1"]
    assert g.col_names == ["C3", "C1"]
    assert g.hue_names == ["H2", "H1"]
    assert g.palette == {"H2": "#1b9e77", "H1": "#d95f02"}
    assert (g.nrows, g.ncols) == (2, 2)
    legend_guides = [
        gd for gd in json.loads(g.to_json()).get("guides", []) if "Legend" in gd
    ]
    assert len(legend_guides) == 1
    assert [e["label"] for e in legend_guides[0]["Legend"]["entries"]] == ["H2", "H1"]

    # Named palette (colormap and cycle) + legend=False
    g_noleg = plt.facet(
        d, x="x", y="y", col="col", hue="hue", palette="viridis", legend=False
    )
    assert len(g_noleg.palette) == 2
    noleg_guides = [
        gd for gd in json.loads(g_noleg.to_json()).get("guides", []) if "Legend" in gd
    ]
    assert len(noleg_guides) == 0

    g_cycle = plt.facet(
        d, x="x", y="y", col="col", hue="hue", palette=plt.Cycle("tab10")
    )
    assert len(g_cycle.palette) == 2
    assert len(g_cycle.to_svg()) > 500


# ── 4. All supported plot kinds ─────────────────────────────────────────────


@pytest.mark.parametrize(
    "kind,x_col,y_col,extra",
    [
        ("scatter", "x", "y", {}),
        ("line", "x", "y", {}),
        ("plot", "x", "y", {}),
        ("bar", "cat", "y", {}),
        ("barh", "y", "cat", {}),
        ("hist", "y", None, {"bins": 8}),
        ("hist", None, "y", {"bins": 8, "density": True}),
        ("kde", "y", None, {}),
        ("kde", None, "y", {}),
        ("box", "cat", "y", {}),
        ("boxplot", None, "y", {}),
        ("box", "y", None, {}),
        ("violin", "cat", "y", {}),
        ("violinplot", None, "y", {}),
        ("strip", "cat", "y", {"jitter": 0.12}),
        ("stripplot", None, "y", {}),
        ("ecdf", "y", None, {}),
        ("ecdf", None, "y", {"complementary": True}),
        ("hexbin", "x", "y", {"gridsize": 6}),
        ("reg", "x", "y", {}),
        ("regplot", "x", "y", {"order": 2, "ci": None}),
        ("area", "x", "y", {}),
        ("step", "x", "y", {}),
        ("stem", "x", "y", {}),
    ],
)
def test_all_supported_kinds_render_svg_and_png(
    kind: str, x_col: str | None, y_col: str | None, extra: dict[str, Any]
) -> None:
    d = _sample_dict()
    hue = None if kind == "hexbin" else "hue"
    g = plt.facet(d, x=x_col, y=y_col, col="col", hue=hue, kind=kind, **extra)
    svg = g.to_svg()
    png = g.to_png(dpi=72)
    assert "<svg" in svg and "col = C1" in svg
    assert png[:8] == b"\x89PNG\r\n\x1a\n" and len(png) > 200
    if hue is not None:
        assert "H1" in svg and "H2" in svg


def test_bar_stacked_mode() -> None:
    data = {
        "cat": ["A", "B", "A", "B", "A", "B", "A", "B"],
        "val": [3.0, 5.0, 2.0, 4.0, 4.0, 2.0, 1.0, 3.0],
        "panel": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"],
        "grp": ["G1", "G1", "G2", "G2", "G1", "G1", "G2", "G2"],
    }
    g = plt.facet(
        data, x="cat", y="val", col="panel", hue="grp", kind="bar", stacked=True
    )
    svg = g.to_svg()
    assert "panel = P1" in svg and "G1" in svg and "G2" in svg


# ── 5. Tabular backends ─────────────────────────────────────────────────────


def test_backend_pandas_dataframe() -> None:
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(_sample_dict())
    df["col"] = df["col"].astype("category")
    g = plt.facet(df, x="x", y="y", col="col", hue="hue", kind="scatter")
    svg = g.to_svg()
    assert "col = C1" in svg and "H1" in svg

    # Index-named column support
    df_idx = df.set_index("x")
    g_idx = plt.facet(df_idx, x="x", y="y", col="col", kind="line")
    assert "col = C2" in g_idx.to_svg()


def test_backend_pyarrow_table() -> None:
    pa = pytest.importorskip("pyarrow")
    tbl = pa.table(_sample_dict())
    g = plt.facet(tbl, x="x", y="y", col="col", hue="hue", kind="scatter")
    svg = g.to_svg()
    assert "col = C1" in svg and "H2" in svg


def test_backend_duckdb_relation() -> None:
    duckdb = pytest.importorskip("duckdb")
    con = duckdb.connect()
    rel = con.sql(
        """
        SELECT * FROM (VALUES
            (1.0, 2.0, 'A', 'H1'),
            (2.0, 4.0, 'A', 'H2'),
            (3.0, 6.0, 'A', 'H1'),
            (1.0, 3.0, 'B', 'H1'),
            (2.0, 5.0, 'B', 'H2'),
            (3.0, 7.0, 'B', 'H2')
        ) AS t(x, y, panel, grp)
        """
    )
    g = plt.facet(rel, x="x", y="y", col="panel", hue="grp", kind="line")
    svg = g.to_svg()
    assert "panel = A" in svg and "panel = B" in svg and "H1" in svg


def test_backend_narwhals_dataframe() -> None:
    nw = pytest.importorskip("narwhals")
    pd = pytest.importorskip("pandas")
    df = nw.from_native(pd.DataFrame(_sample_dict()))
    g = plt.facet(df, x="x", y="y", col="col", hue="hue", kind="scatter")
    assert "col = C3" in g.to_svg()


def test_backend_xarray_dataset_and_dataarray() -> None:
    xr = pytest.importorskip("xarray")

    # 1D tabular xarray.Dataset
    d = _sample_dict()
    ds_1d = xr.Dataset({k: ("obs", v) for k, v in d.items()})
    g1 = plt.facet(ds_1d, x="x", y="y", col="col", hue="hue", kind="scatter")
    assert "col = C1" in g1.to_svg()

    # 2D gridded xarray.Dataset (broadcast coords x data_var)
    t = np.linspace(0, 2 * np.pi, 10)
    vals = np.vstack([np.sin(t), np.cos(t)])
    ds_2d = xr.Dataset(
        {"signal": (("wave", "t"), vals)},
        coords={"wave": ["sin", "cos"], "t": t},
    )
    g2 = plt.facet(ds_2d, x="t", y="signal", col="wave", kind="line")
    svg2 = g2.to_svg()
    assert "wave = sin" in svg2 and "wave = cos" in svg2

    # 2D xarray.DataArray
    da = xr.DataArray(
        vals,
        dims=("wave", "t"),
        coords={"wave": ["sin", "cos"], "t": t},
        name="amp",
    )
    g3 = plt.facet(da, x="t", y="amp", col="wave", kind="line")
    svg3 = g3.to_svg()
    assert "wave = sin" in svg3 and "wave = cos" in svg3


def test_backend_mock_polars_and_arrow_capable() -> None:
    # Duck-typed Polars DataFrame (no polars dependency required)
    class _FakePolarsSeries:
        __module__ = "polars.series.series"

        def __init__(self, vals: list[Any]) -> None:
            self._vals = vals
            self.dtype = "Float64"

        def to_numpy(self) -> np.ndarray:
            return np.asarray(self._vals)

    class _FakePolarsDF:
        __module__ = "polars.dataframe.frame"

        def __init__(self, mapping: dict[str, list[Any]]) -> None:
            self._m = mapping
            self.columns = list(mapping.keys())

        def get_column(self, name: str) -> _FakePolarsSeries:
            return _FakePolarsSeries(self._m[name])

    pl_df = _FakePolarsDF(
        {
            "x": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "y": [2.0, 4.0, 6.0, 3.0, 2.0, 5.0],
            "panel": ["X", "X", "X", "Y", "Y", "Y"],
            "grp": ["a", "b", "a", "a", "b", "b"],
        }
    )
    g = plt.facet(pl_df, x="x", y="y", col="panel", hue="grp", kind="scatter")
    svg = g.to_svg()
    assert "panel = X" in svg and "panel = Y" in svg

    # Duck-typed arrow-capable table
    pa = pytest.importorskip("pyarrow")

    class _ArrowCapable:
        def __init__(self, tbl: Any) -> None:
            self._tbl = tbl
            self.columns = list(tbl.column_names)

        def arrow(self) -> Any:
            return self._tbl

    ac = _ArrowCapable(pa.table(_sample_dict()))
    g_ac = plt.facet(ac, x="x", y="y", col="col")
    assert "col = C1" in g_ac.to_svg()


# ── 6. FacetGrid imperative API, map, map_dataframe & formatting ────────────


def test_facetgrid_map_and_map_dataframe_variants() -> None:
    d = _sample_dict()

    # 1. String Axes method name + chaining + add_legend
    g1 = (
        FacetGrid(d, col="col", hue="hue")
        .map("scatter", "x", "y", s=30)
        .set_titles("{col_var}: {col_name}")
        .set_axis_labels("Time ($t$)", "Value ($y$)")
        .add_legend(title="Series", loc="r")
    )
    svg1 = g1.to_svg()
    assert "col: C1" in svg1
    assert "Series" in svg1
    assert "H1" in svg1 and "H2" in svg1

    # 2. Unbound Axes method
    g2 = FacetGrid(d, col="col", hue="hue").map(Axes.plot, "x", "y").add_legend()
    assert "<svg" in g2.to_svg()

    # 3. Custom callable accepting (x, y, ax=..., color=..., label=...)
    seen_calls: list[tuple[int, str | None]] = []

    def custom_plot(
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        *,
        ax: Axes,
        color: str | None = None,
        label: str | None = None,
    ) -> None:
        seen_calls.append((len(x_arr), color))
        ax.scatter(x_arr, y_arr, color=color, label=label)

    g3 = FacetGrid(d, col="col", hue="hue").map(custom_plot, "x", "y")
    assert len(seen_calls) == 6
    assert len(g3.to_svg()) > 500

    # 4. Custom callable accepting (ax, x, y, ...)
    def ax_first(ax: Axes, x_arr: np.ndarray, y_arr: np.ndarray, **kw: Any) -> None:
        ax.plot(x_arr, y_arr, **kw)

    g4 = FacetGrid(d, col="col").map(ax_first, "x", "y")
    assert len(g4.to_svg()) > 500

    # 5. map_dataframe with string method and custom callable (including pandas DataFrame preservation)
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame(d)
    seen_types: list[type] = []

    def df_cb(
        *, data: Any, ax: Axes, color: str | None = None, label: str | None = None
    ) -> None:
        seen_types.append(type(data))
        ax.scatter(data["x"], data["y"], color=color, label=label)

    g5 = FacetGrid(df, col="col", hue="hue").map_dataframe(df_cb).add_legend()
    assert all(t is pd.DataFrame for t in seen_types)
    assert len(g5.to_svg()) > 500

    g6 = FacetGrid(d, col="col").map_dataframe("scatter", x="x", y="y")
    assert len(g6.to_svg()) > 500

    # 6. facet_data iterator
    chunks = list(g1.facet_data())
    assert len(chunks) == 6  # 3 cols x 2 hues


def test_margin_titles_suptitle_share_modes_and_axis_labels() -> None:
    d = _sample_dict()
    g = plt.facet(
        d,
        x="x",
        y="y",
        row="row",
        col="col",
        margin_titles=True,
        suptitle="Experiment Overview",
        xlabel="Input ($x$)",
        ylabel="Response ($y$)",
    )
    svg = g.to_svg()
    assert "Experiment Overview" in svg
    assert "col = C1" in svg
    assert "row = R1" in svg
    # Individual panel titles should be cleared when margin_titles=True
    spec = json.loads(g.to_json())
    assert all(not ax["config"]["title"] for ax in spec["axes"])

    # Custom templates
    g.set_titles(row_template="Row {row_name}", col_template="Col {col_name}")
    svg_custom = g.to_svg()
    assert "Row R2" in svg_custom and "Col C3" in svg_custom

    # clear_inner=False vs clear_inner=True with share=False
    g_unshared = plt.facet(d, x="x", y="y", row="row", col="col", share=False)
    g_unshared.set_axis_labels("All X", "All Y", clear_inner=False)
    spec_all = json.loads(g_unshared.to_json())
    assert all(ax["config"]["xlabel"] == "All X" for ax in spec_all["axes"])
    assert all(ax["config"]["ylabel"] == "All Y" for ax in spec_all["axes"])

    g_unshared.set_axis_labels("Outer X", "Outer Y", clear_inner=True)
    spec_outer = json.loads(g_unshared.to_json())
    # Top row (0, 1, 2) cleared; bottom row (3, 4, 5) labeled.
    assert [ax["config"]["xlabel"] for ax in spec_outer["axes"]] == [
        "",
        "",
        "",
        "Outer X",
        "Outer X",
        "Outer X",
    ]
    # Left col (0, 3) labeled; inner cols cleared.
    assert [ax["config"]["ylabel"] for ax in spec_outer["axes"]] == [
        "Outer Y",
        "",
        "",
        "Outer Y",
        "",
        "",
    ]

    # Share modes
    for share_mode in (True, False, "row", "col"):
        gs = plt.facet(d, x="x", y="y", row="row", col="col", share=share_mode)
        assert "<svg" in gs.to_svg()

    gs_xy = plt.facet(d, x="x", y="y", row="row", col="col", sharex=False, sharey=True)
    assert "<svg" in gs_xy.to_svg()


def test_export_and_notebook_repr_delegation(tmp_path: Path) -> None:
    d = _sample_dict()
    g = plt.facet(d, x="x", y="y", col="col", hue="hue")

    svg_path = tmp_path / "facet.svg"
    g.save(svg_path)
    assert svg_path.exists() and svg_path.read_text(encoding="utf-8").startswith("<svg")

    assert g._repr_svg_().startswith("<svg")
    with plt.rc.context(inlineformat="html"):
        assert "<" in g._repr_html_()
    assert len(g.to_pdf()) > 100
    assert "<html" in g.to_embed_html().lower() or "<svg" in g.to_embed_html().lower()


# ── 7. Datetime, categorical & NaN handling ─────────────────────────────────


def test_datetime_x_and_categorical_x_alignment() -> None:
    # Datetime x-axis
    dates = [
        dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc),
        dt.datetime(2025, 1, 2, tzinfo=dt.timezone.utc),
        dt.datetime(2025, 1, 3, tzinfo=dt.timezone.utc),
        dt.datetime(2025, 1, 1, tzinfo=dt.timezone.utc),
        dt.datetime(2025, 1, 2, tzinfo=dt.timezone.utc),
        dt.datetime(2025, 1, 3, tzinfo=dt.timezone.utc),
    ]
    d_dt = {
        "date": dates,
        "val": [1.0, 2.5, 2.0, 3.0, 2.2, 4.1],
        "site": ["North", "North", "North", "South", "South", "South"],
    }
    g_dt = plt.facet(d_dt, x="date", y="val", col="site", kind="line")
    svg_dt = g_dt.to_svg()
    assert "site = North" in svg_dt and "site = South" in svg_dt

    # Categorical x-axis where facet B misses category "mid" — tick labels stay aligned
    d_cat = {
        "cat": ["low", "mid", "high", "low", "high"],
        "val": [1.0, 2.0, 3.0, 2.5, 4.5],
        "panel": ["A", "A", "A", "B", "B"],
    }
    g_cat = plt.facet(d_cat, x="cat", y="val", col="panel", kind="bar")
    spec_cat = json.loads(g_cat.to_json())
    assert spec_cat["axes"][0]["config"]["xticklabels"] == ["low", "mid", "high"]
    assert spec_cat["axes"][1]["config"]["xticklabels"] == ["low", "mid", "high"]


def test_dropna_true_vs_false() -> None:
    d_nan = {
        "x": [1.0, 2.0, np.nan, 1.0, 2.0, 3.0],
        "y": [2.0, 4.0, 6.0, 3.0, 5.0, 7.0],
        "panel": ["A", "A", "A", None, None, "B"],
        "grp": ["g1", None, "g1", "g1", "g2", "g2"],
    }
    g_drop = plt.facet(d_nan, x="x", y="y", col="panel", hue="grp", dropna=True)
    assert g_drop.col_names == ["A", "B"]
    assert g_drop.hue_names == ["g1", "g2"]
    assert len(g_drop.to_svg()) > 500

    g_keep = plt.facet(d_nan, x="x", y="y", col="panel", hue="grp", dropna=False)
    assert g_keep.col_names == ["A", "NaN", "B"]
    assert g_keep.hue_names == ["g1", "NaN", "g2"]
    svg_keep = g_keep.to_svg()
    assert "panel = NaN" in svg_keep


# ── 8. Error paths ──────────────────────────────────────────────────────────


def test_validation_and_error_paths() -> None:
    d = _sample_dict()

    # col_wrap + row
    with pytest.raises(ValueError, match="col_wrap"):
        plt.facet(d, x="x", y="y", row="row", col="col", col_wrap=2)

    # col_wrap without col
    with pytest.raises(ValueError, match="col_wrap"):
        plt.facet(d, x="x", y="y", col_wrap=2)

    # col_wrap <= 0 or bool
    for bad_wrap in (0, -2, True):
        with pytest.raises(ValueError, match="col_wrap"):
            plt.facet(d, x="x", y="y", col="col", col_wrap=bad_wrap)  # type: ignore[arg-type]

    # Unknown kind
    with pytest.raises(ValueError, match="Supported kinds"):
        plt.facet(d, x="x", y="y", col="col", kind="not_a_plot_kind")

    # Missing column name
    with pytest.raises(KeyError, match="missing_col"):
        plt.facet(d, x="missing_col", y="y", col="col")
    with pytest.raises(KeyError, match="no_such_facet"):
        plt.facet(d, x="x", y="y", col="no_such_facet")

    # Missing y for scatter / line
    with pytest.raises(ValueError, match="requires both"):
        plt.facet(d, x="x", col="col", kind="scatter")
    with pytest.raises(ValueError, match="requires both"):
        plt.facet(d, y="y", col="col", kind="line")

    # Missing both x and y for hist / box
    with pytest.raises(ValueError, match="requires at least"):
        plt.facet(d, col="col", kind="hist")
    with pytest.raises(ValueError, match="requires at least"):
        plt.facet(d, col="col", kind="box")

    # Empty data (dict and pandas DataFrame)
    with pytest.raises(ValueError, match="empty"):
        plt.facet({"x": [], "y": [], "col": []}, x="x", y="y", col="col")

    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="empty"):
        plt.facet(pd.DataFrame({"x": [], "y": [], "col": []}), x="x", y="y", col="col")

    # Inconsistent column lengths
    with pytest.raises(ValueError, match="Inconsistent column lengths"):
        plt.facet(
            {"x": [1, 2], "y": [1, 2, 3], "col": ["A", "A"]}, x="x", y="y", col="col"
        )

    # Unsupported data type
    with pytest.raises(TypeError, match="Unsupported tabular data"):
        plt.facet(12345, x="x", y="y")


# ── 9. Code Mode & MCP integration ──────────────────────────────────────────


def test_codemode_schema_discovery_and_exec() -> None:
    res_search = plotato_schema("search", query="facet")
    symbols = [m["symbol"] for m in res_search["matches"]]
    assert "plt.facet" in symbols
    assert "plt.FacetGrid" in symbols

    res_query = plotato_schema(query="facet")
    symbols_q = [m["symbol"] for m in res_query["matches"]]
    assert "plt.facet" in symbols_q
    assert "plt.FacetGrid" in symbols_q

    res_exact = plotato_schema("facet", detail="full")
    assert res_exact["found"] is True
    assert res_exact["symbol"]["symbol"] == "plt.facet"

    exec_res = plotato_exec(
        code=(
            "g = plt.facet(data, x='x', y='y', col='panel', hue='grp', "
            "kind='scatter', suptitle='Facet via Code Mode')"
        ),
        data={
            "x": [1, 2, 3, 1, 2, 3],
            "y": [2, 3, 5, 1, 4, 6],
            "panel": ["A", "A", "A", "B", "B", "B"],
            "grp": ["g1", "g2", "g1", "g2", "g1", "g2"],
        },
        output_format="svg",
    )
    assert exec_res["ok"] is True
    assert "Facet via Code Mode" in exec_res["text"]
    assert exec_res["inspect"]["figure"]["axes_count"] == 2
    assert exec_res["inspect"]["figure"]["legend_count"] == 1


# ── 10. QA Regression Suite (P1 & P2 edge cases) ────────────────────────────


def _spec_axes(g: FacetGrid) -> list[dict[str, Any]]:
    return json.loads(g.to_json())["axes"]


def _spec_layers(g: FacetGrid, index: int = 0) -> list[dict[str, Any]]:
    return [next(iter(s.values())) for s in _spec_axes(g)[index]["series"]]


def test_duckdb_masked_nulls_and_single_materialization() -> None:
    duckdb = pytest.importorskip("duckdb")
    rel = duckdb.sql("SELECT * FROM (VALUES (1, 5), (NULL, 6), (3, 7)) t(x, y)")
    g_hist = plt.facet(rel, x="x", kind="hist")
    assert _spec_layers(g_hist)[0]["values"] == [1, 3]

    rel2 = duckdb.sql("SELECT * FROM (VALUES (1, 5), (NULL, 6), (3, 7)) t(x, y)")
    assert _spec_layers(plt.facet(rel2, x="x", y="y"))[0]["x"] == [1, 3]

    rel3 = duckdb.sql("SELECT * FROM (VALUES (1, 5), (NULL, 6), (3, 7)) t(x, y)")
    assert plt.FacetGrid(rel3, col="x").col_names == [1, 3]

    # Materialize DuckDB relations strictly once
    with duckdb.connect() as db:
        db.execute("CREATE SEQUENCE counter START 1")
        rel_seq = db.sql("SELECT nextval('counter') AS x, 12 AS y")
        assert _spec_layers(plt.facet(rel_seq, x="x", y="y"))[0]["x"] == [1]


def test_xarray_unrelated_dimension_not_broadcast() -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {"x": ("sample", [1, 2, 3]), "z": ("other", [0, 1, 2, 3])},
        coords={"p": ("sample", ["A", "A", "B"])},
    )
    g = plt.facet(ds, x="x", col="p", kind="hist", bins=3)
    assert [_spec_layers(g, i)[0]["values"] for i in (0, 1)] == [[1, 2], [3]]


@pytest.mark.parametrize("role", ["col", "row", "hue"])
def test_datetime_order_matches_pandas_date_range(role: str) -> None:
    pd = pytest.importorskip("pandas")
    dates = pd.date_range("2025-01-01", periods=2)
    df = pd.DataFrame({"day": dates, "x": [1, 2], "y": [4, 5]})
    g = plt.facet(df, x="x", y="y", **{role: "day", f"{role}_order": dates})
    assert sum(len(a["series"]) for a in _spec_axes(g)) == 2


@pytest.mark.parametrize("kind", ["bar", "barh"])
@pytest.mark.parametrize("stacked", [False, True])
def test_datetime_bars_dodge_and_stack(kind: str, stacked: bool) -> None:
    pd = pytest.importorskip("pandas")
    d = {
        "x": [1, 2, 1, 2],
        "y": [1, 2, 10, 20],
        "h": ["a", "a", "b", "b"],
        "day": pd.date_range("2025-01-01", periods=2).tolist() * 2,
    }
    x_col, y_col = ("day", "y") if kind == "bar" else ("y", "day")
    a, b = _spec_layers(
        plt.facet(d, x=x_col, y=y_col, hue="h", kind=kind, stacked=stacked)
    )
    if stacked:
        assert b["bottoms"] == a["heights"]
    else:
        assert a["positions"] != b["positions"]


def test_conflicting_hue_and_color_or_hexbin_rejected() -> None:
    d = {"x": [1, 2, 1, 2], "y": [1, 2, 10, 20], "h": ["a", "a", "b", "b"]}
    with pytest.raises(ValueError, match="hexbin"):
        plt.facet(d, x="x", y="y", kind="hexbin", hue="h", palette=["red", "blue"])
    with pytest.raises(ValueError, match="palette"):
        plt.facet(d, x="x", y="y", hue="h", color="#21852a")


@pytest.mark.parametrize("role", ["col", "row", "hue"])
@pytest.mark.parametrize("drop", [True, False])
def test_mixed_string_and_nan_levels(role: str, drop: bool) -> None:
    g = plt.facet(
        {"x": [1, 2, 3], "y": [4, 5, 6], "p": ["A", np.nan, "B"]},
        x="x",
        y="y",
        **{role: "p"},
        dropna=drop,
    )
    assert getattr(g, f"{role}_names") == (["A", "B"] if drop else ["A", "NaN", "B"])


@pytest.mark.parametrize("kind", ["scatter", "line", "strip", "bar", "box", "violin"])
def test_categorical_missing_kept_alignment(kind: str) -> None:
    kw = {"jitter": 0} if kind == "strip" else {}
    g = plt.facet(
        {"x": ["A", None, "B"], "y": [1, 2, 3]},
        x="x",
        y="y",
        kind=kind,
        dropna=False,
        **kw,
    )
    assert _spec_axes(g)[0]["config"]["xticklabels"] == ["A", "NaN", "B"]
    layer = _spec_layers(g)[0]
    assert layer.get("positions", layer.get("x")) == [0, 1, 2]


@pytest.mark.parametrize("method", ["map", "map_dataframe"])
def test_mapped_categories_aligned_across_hue(method: str) -> None:
    d = {"x": ["A", "B"], "y": [1, 2], "h": ["L", "R"]}
    g = plt.FacetGrid(d, hue="h")
    getattr(g, method)("scatter", "x", "y")
    assert [s["x"] for s in _spec_layers(g)] == [[0], [1]]
    assert _spec_axes(g)[0]["config"]["xticklabels"] == ["A", "B"]


def test_hist_range_pd_na_and_dropped_hue_plus_positional_dropna() -> None:
    pd = pytest.importorskip("pandas")
    g_na = plt.facet({"x": [1, pd.NA, 3]}, x="x", kind="hist", dropna=True)
    assert _spec_layers(g_na)[0]["values"] == [1, 3]

    g_rng = plt.facet(
        {"x": [1, 2, 300], "h": ["A", "A", None]}, x="x", hue="h", kind="hist"
    )
    assert _spec_layers(g_rng)[0]["range"] == [1, 2]

    g_pos = plt.FacetGrid({"x": [1, pd.NA, 3], "y": [4, 5, 6]}).map_dataframe(
        "scatter", "x", "y"
    )
    assert _spec_layers(g_pos)[0]["x"] == [1, 3]


def test_distinct_string_vs_int_keys_and_strict_length_validation() -> None:
    d = {"1": [10, 20], 1: [30, 40], "y": [1, 2]}
    g = plt.facet(d, x="1", y="y")
    assert _spec_layers(g)[0]["x"] == [10, 20]

    for bad in (
        {"p": ["A"], "x": [1, 2], "y": [3, 4]},
        {"p": ["A", "B"], "x": [1], "y": [3, 4]},
    ):
        with pytest.raises(ValueError, match="Inconsistent column lengths"):
            plt.FacetGrid(bad, col="p").map("scatter", "x", "y")


def test_wrapped_rc_abc_suppression_and_last_active_panel_ticks() -> None:
    w = {
        "x": [10, 20, 100, 250, 450, 640],
        "y": [1, 2, 3, 4, 5, 6],
        "p": list("AABBCC"),
    }
    with plt.rc.context({"abc": "(a)"}):
        g = plt.facet(w, x="x", y="y", col="p", col_wrap=2, abc="(a)")
        g.format(grid=True, abc="(A)").set_axis_labels("Time", "Mass")
        solved_axes = json.loads(g.fig.layout_json())["axes"]
        assert solved_axes[-1]["abc_label"] is None
        assert "(d)" not in g.to_svg()

    g2 = plt.facet(w, x="x", y="y", col="p", col_wrap=2)
    solved_axes2 = json.loads(g2.fig.layout_json())["axes"]
    assert solved_axes2[1]["show_x_ticklabels"] is True


def test_share_override_manual_ylabel_margin_template_and_repeated_legend() -> None:
    w = {
        "x": [10, 20, 100, 250, 450, 640],
        "y": [1, 2, 3, 4, 5, 6],
        "p": list("AABBCC"),
    }
    g_share = plt.facet(w, x="x", y="y", row="p", share=False, sharey=True)
    assert json.loads(g_share.to_json())["grid"]["share_x"] == "None"

    g_leg = plt.facet(
        {"x": [1, 2, 1, 2], "y": [1, 2, 10, 20], "h": ["a", "a", "b", "b"]},
        x="x",
        y="y",
        hue="h",
    ).add_legend(title="Group")
    assert len(json.loads(g_leg.fig.layout_json())["legends"]) == 1

    g_m = plt.facet(
        w, x="x", y="y", row="p", margin_titles=True, title_template="Group {row_name}"
    )
    assert "Group A" in g_m.to_svg()

    g_ylbl = (
        plt.FacetGrid(w, col="p").set_axis_labels(y_var="Mass").map("scatter", "x", "y")
    )
    assert _spec_axes(g_ylbl)[0]["config"]["ylabel"] == "Mass"


@pytest.mark.parametrize("kind", ["hist", "kde", "ecdf"])
def test_1d_stats_reject_both_x_and_y(kind: str) -> None:
    with pytest.raises(ValueError, match="1D distribution"):
        plt.facet({"x": [1, 2, 3], "y": [200, 800, 400]}, x="x", y="y", kind=kind)


def test_map_dataframe_datafirst_axisfirst_and_bound_method_rejection() -> None:
    d = {
        "x": [1, 2, 3, 4],
        "y": [10, 20, 30, 40],
        "group": ["A", "A", "B", "B"],
        "h": ["c", "d", "d", "d"],
    }

    def datafirst(
        data: Any, x: str, y: str, *, ax: Axes, color: str, label: str
    ) -> None:
        ax.scatter(data[x], data[y], color=color, label=label)

    def axisfirst(
        ax: Axes, data: Any, x: str, y: str, *, color: str, label: str
    ) -> None:
        ax.scatter(data[x], data[y], color=color, label=label)

    for fn in (datafirst, axisfirst):
        g_pos = plt.FacetGrid(d, col="group", hue="h").map_dataframe(fn, "x", "y")
        g_kw = plt.FacetGrid(d, col="group", hue="h").map_dataframe(fn, x="x", y="y")
        assert len(_spec_layers(g_pos, 0)) == 2
        assert len(_spec_layers(g_kw, 0)) == 2

    fg = plt.FacetGrid(d, col="group")
    for method in ("map", "map_dataframe"):
        with pytest.raises(TypeError, match="bound"):
            getattr(fg, method)(fg.axes_dict["A"].scatter, "x", "y")


@pytest.mark.parametrize("symbol", ["plt.facet", "plt.FacetGrid"])
def test_api_reference_examples_are_standalone_runnable(symbol: str) -> None:
    api_path = (
        Path(__file__).resolve().parents[2]
        / "website"
        / "src"
        / "data"
        / "api_reference.json"
    )
    api = json.loads(api_path.read_text(encoding="utf-8"))
    entry = next(s for s in api["python"]["top_level"] if s["symbol"] == symbol)
    ns: dict[str, Any] = {}
    exec(entry["example"], ns)  # noqa: S102
    assert isinstance(ns.get("svg"), str) and "<svg" in ns["svg"]


# ── 11. Round 2 QA Regression Suite ─────────────────────────────────────────


@pytest.mark.parametrize("shared", [False, True])
def test_xarray_unselected_dimension_shared_or_disjoint(shared: bool) -> None:
    xr = pytest.importorskip("xarray")
    aux = (("s", "j"), np.ones((3, 4))) if shared else ("j", np.ones(4))
    ds = xr.Dataset(
        {"aux": aux}, coords={"s": [1.0, 2.0, 3.0], "p": ("s", list("AAB"))}
    )
    g = plt.facet(ds, x="s", col="p", kind="hist", bins=3)
    assert [_spec_layers(g, i)[0]["values"] for i in (0, 1)] == [[1.0, 2.0], [3.0]]


@pytest.mark.parametrize("method", ["facet", "map", "map_dataframe"])
@pytest.mark.parametrize("as_var", [False, True])
def test_xarray_lazy_dimension_selection_for_mapped_cols(
    method: str, as_var: bool
) -> None:
    xr = pytest.importorskip("xarray")
    ds = xr.Dataset(
        {
            "signal": (("s", "time"), np.arange(6).reshape(2, 3)),
            "extra": (("s", "other"), np.ones((2, 5))),
        },
        coords={"p": ("s", ["A", "B"]), "time": [5, 10, 15]},
    )
    if as_var:
        ds = ds.reset_coords("p")
    if method == "facet":
        g = plt.facet(ds, col="p", x="time", y="signal")
    else:
        g = getattr(plt.FacetGrid(ds, col="p"), method)("scatter", "time", "signal")
    assert [_spec_layers(g, i)[0]["x"] for i in (0, 1)] == [[5.0, 10.0, 15.0]] * 2


@pytest.mark.parametrize("name", ["signal", 1, 0, ""])
def test_xarray_dataarray_exact_name_preserved(name: Any) -> None:
    xr = pytest.importorskip("xarray")
    da = xr.DataArray(
        [1.0, 2.0, 3.0],
        name=name,
        dims=["s"],
        coords={"s": [1, 2, 3], "p": ("s", list("AAB"))},
    )
    g = plt.facet(da, x="s", y=name, col="p")
    assert [_spec_layers(g, i)[0]["y"] for i in (0, 1)] == [[1.0, 2.0], [3.0]]


@pytest.mark.parametrize("axis", ["x", "y"])
def test_categorical_hist_global_code_alignment(axis: str) -> None:
    g = plt.facet(
        {"v": list("AABB"), "p": list("AABB")},
        col="p",
        kind="hist",
        bins=2,
        **{axis: "v"},
    )
    assert [_spec_layers(g, i)[0]["values"] for i in (0, 1)] == [[0.0, 0.0], [1.0, 1.0]]


@pytest.mark.parametrize("kind", ["bar", "barh"])
@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize(
    "heights",
    [[7, 8, 9], [np.nan, 8, np.nan], [7, np.nan, 9]],
    ids=["dense", "single", "gap"],
)
def test_datetime_bar_absolute_widths_and_pdna(
    kind: str, stacked: bool, heights: list[Any]
) -> None:
    pd = pytest.importorskip("pandas")
    d = {
        "day": pd.date_range("2025-01-01", periods=3).tolist() * 2,
        "value": [1, 2, 3, *heights],
        "h": list("AAABBB"),
    }
    x_col, y_col = ("day", "value") if kind == "bar" else ("value", "day")
    g = plt.facet(d, x=x_col, y=y_col, kind=kind, hue="h", stacked=stacked)
    widths = [s["width"] for s in _spec_layers(g, 0)]
    assert widths == pytest.approx([86400 * (0.8 if stacked else 0.36)] * 2)


def test_datetime_bar_pdna_and_dropped_hue_spacing() -> None:
    pd = pytest.importorskip("pandas")
    d_na = {
        "day": [pd.Timestamp("2025-01-01"), pd.NA, pd.Timestamp("2025-01-03")],
        "v": [1, 2, 3],
    }
    g_na = plt.facet(d_na, x="day", y="v", kind="bar", dropna=True)
    assert _spec_layers(g_na, 0)[0]["heights"] == [1.0, 3.0]

    dates = pd.date_range("2025-01-01", periods=3).tolist() * 2
    d = {"day": list(dates), "v": [1, 2, 3, 7, 8, 9], "h": list("AAABBB")}
    before = [
        s["positions"]
        for s in _spec_layers(
            plt.facet(d, x="day", y="v", kind="bar", hue="h", dropna=True), 0
        )
    ]
    d["day"].append(dates[0] + pd.Timedelta(seconds=1))
    d["v"].append(5)
    d["h"].append(None)
    after = [
        s["positions"]
        for s in _spec_layers(
            plt.facet(d, x="day", y="v", kind="bar", hue="h", dropna=True), 0
        )
    ]
    assert after == before


def test_inplace_atomic_legend_preserves_other_guides_twins_and_colorbars() -> None:
    d = {"x": [0, 1, 0, 1], "y": [1, 2, 3, 4], "p": list("AABB"), "h": list("abab")}

    def _legend_titles(g: FacetGrid) -> list[str]:
        return [
            gd["Legend"]["title"]
            for gd in json.loads(g.to_json())["guides"]
            if "Legend" in gd
        ]

    # Preserves local axes legend and extra figure legend
    g = plt.facet(d, x="x", y="y", col="p", hue="h")
    a = g.axes_dict["A"]
    a.plot([0, 1], [2, 1], label="Reference", color="green")
    a.legend(title="Local", loc="ul")
    g.fig.legend(title="Figure extra", loc="b")
    g.add_legend(title="Revised")
    assert sorted(_legend_titles(g)) == ["Figure extra", "Local", "Revised"]

    # Invalid loc is atomic (leaves prior legend intact)
    g_atom = plt.facet(d, x="x", y="y", col="p", hue="h")
    with pytest.raises(ValueError):
        g_atom.add_legend(loc="nowhere")
    assert _legend_titles(g_atom) == ["h"]

    # Live twinx / twiny handles stay attached after add_legend replacement
    for twin_kind in ("twinx", "twiny"):
        g_tw = plt.facet(d, x="x", y="y", col="p", hue="h")
        twin = getattr(g_tw.axes_dict["A"], twin_kind)()
        twin.plot([0, 1], [10, 30], label="First")
        g_tw.add_legend(title="New")
        twin.plot([0, 1], [30, 10], label="Second")
        key = "twin_x" if twin_kind == "twinx" else "twin_y"
        assert len(_spec_axes(g_tw)[0][key]["series"]) == 2

    # Colorbar handles remain live after add_legend replacement
    for target in ("fig", "ax"):
        g_cb = plt.facet(d, x="x", y="y", col="p", hue="h")
        ax_a = g_cb.axes_dict["A"]
        m = ax_a.scatter([0.2, 0.7], [1.5, 2.1], c=[1.0, 9.0], cmap="plasma")
        cb = (g_cb.fig if target == "fig" else ax_a).colorbar(m, label="Speed", loc="b")
        g_cb.add_legend(title="Revised")
        cb.set_label("Changed")
        cb_labels = [
            gd["Colorbar"]["label"]
            for gd in json.loads(g_cb.to_json())["guides"]
            if "Colorbar" in gd
        ]
        assert cb_labels == ["Changed"]
        assert _legend_titles(g_cb) == ["Revised"]


@pytest.mark.parametrize("wrap", [2, 3])
@pytest.mark.parametrize(
    "opts",
    [{"share": "all"}, {"sharex": "row"}, {"share": False, "sharex": "all"}],
)
def test_wrapped_preserves_explicit_share_modes_and_ticks(
    wrap: int, opts: dict[str, Any]
) -> None:
    w = {
        "x": [10, 20, 100, 250, 450, 640],
        "y": [1, 2, 3, 4, 5, 6],
        "p": list("AABBCC"),
    }
    g = plt.facet(w, x="x", y="y", col="p", col_wrap=wrap, margin_titles=True, **opts)
    solved_axes = json.loads(g.fig.layout_json())["axes"]
    a_b, b_b, c_b = [ax["x_bounds"] for ax in solved_axes[:3]]
    assert a_b == b_b
    if "all" in opts.values():
        assert b_b == c_b
    elif wrap == 2:
        assert a_b != c_b
    if wrap == 2:
        assert solved_axes[1]["show_x_ticklabels"] is True


@pytest.mark.parametrize(
    "method", ["facet", "map", "map_dataframe_pos", "map_dataframe_kw"]
)
def test_integer_column_keys_and_data_ax_callback(method: str) -> None:
    d = {0: [5, 6, 7], 1: [9, 10, 11]}
    if method == "facet":
        g = plt.facet(d, x=0, y=1)
    elif method == "map":
        g = plt.FacetGrid(d).map("scatter", 0, 1)
    elif method == "map_dataframe_pos":
        g = plt.FacetGrid(d).map_dataframe("scatter", 0, 1)
    else:
        g = plt.FacetGrid(d).map_dataframe("scatter", x=0, y=1)
    assert _spec_layers(g, 0)[0]["x"] == [5.0, 6.0, 7.0]
    assert _spec_layers(g, 0)[0]["y"] == [9.0, 10.0, 11.0]

    pd = pytest.importorskip("pandas")
    seen: list[Any] = []

    def visit(data: Any, x: Any, y: Any) -> None:
        del y
        seen.extend(data[x])

    plt.FacetGrid({0: [1, pd.NA, 3], 1: [4, 5, 6]}).map_dataframe(visit, 0, 1)
    assert seen == [1, 3]

    # Callback signature f(data, ax, x, y)
    d2 = {"x": [0, 1, 0, 1], "y": [1, 2, 3, 4], "p": list("AABB")}
    counts: list[tuple[int, int]] = []

    def data_ax_cb(data: Any, ax: Axes, x: str, y: str) -> None:
        del ax
        counts.append((len(data[x]), len(data[y])))

    for mode in ("positional", "keyword"):
        counts.clear()
        fg = plt.FacetGrid(d2, col="p")
        if mode == "positional":
            fg.map_dataframe(data_ax_cb, "x", "y")
        else:
            fg.map_dataframe(data_ax_cb, x="x", y="y")
        assert counts == [(2, 2), (2, 2)]


@pytest.mark.parametrize("method", ["facet", "map", "map_dataframe"])
@pytest.mark.parametrize(
    "kind,kwargs", [("hexbin", {}), ("scatter", {"color": "orange"})]
)
def test_hue_conflict_enforced_across_all_apis(
    method: str, kind: str, kwargs: dict[str, Any]
) -> None:
    d = {"x": [0, 1, 0, 1], "y": [1, 2, 3, 4], "h": list("abab")}
    with pytest.raises(ValueError, match="hue"):
        if method == "facet":
            plt.facet(d, x="x", y="y", hue="h", kind=kind, **kwargs)
        else:
            getattr(plt.FacetGrid(d, hue="h"), method)(kind, "x", "y", **kwargs)


# ── 12. Round 3 QA Regression Suite ─────────────────────────────────────────


@pytest.mark.parametrize("backend", ["dict", "xarray"])
@pytest.mark.parametrize("col", [None, "p"])
def test_xarray_callback_without_args_and_data_bearing_kwargs(
    backend: str, col: str | None
) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB"), "size": [3, 9, 15]}
    if backend == "xarray":
        xr = pytest.importorskip("xarray")
        data: Any = xr.Dataset({k: ("s", v) for k, v in d.items()})
    else:
        data = d

    seen: list[Any] = []

    def draw(sub: Any, ax: Axes) -> None:
        seen.extend(sub["x"])
        ax.scatter(sub["x"], sub["y"])

    g_cb = plt.FacetGrid(data, col=col).map_dataframe(draw)
    assert seen == [1, 2, 3]
    assert [v for a in _spec_axes(g_cb) for v in a["series"][0]["Scatter"]["x"]] == [
        1,
        2,
        3,
    ]

    g_sz = plt.FacetGrid(data, col=col).map_dataframe("scatter", "x", "y", s="size")
    assert [
        v for a in _spec_axes(g_sz) for v in a["series"][0]["Scatter"]["sizes"]
    ] == [3, 9, 15]


@pytest.mark.parametrize("backend", ["dict", "xarray"])
def test_map_dataframe_missing_column_names_raise_keyerror(backend: str) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    if backend == "xarray":
        xr = pytest.importorskip("xarray")
        data: Any = xr.Dataset({k: ("s", v) for k, v in d.items()})
    else:
        data = d

    with pytest.raises(KeyError):
        plt.FacetGrid(data).map_dataframe("scatter", "missing_x", "missing_y")


@pytest.mark.parametrize("auto", [False, True])
@pytest.mark.parametrize("queue", [False, True])
@pytest.mark.parametrize("other", ["legend", "colorbar"])
def test_add_legend_replacement_with_queued_guides(
    auto: bool, queue: bool, other: str
) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    g = plt.facet(d, x="x", y="y", hue="p", legend=auto)
    if other == "legend":
        g.fig.legend(title="Extra", loc="b", queue=queue)
    else:
        ax0 = next(iter(g.axes_dict.values()))
        m = ax0.scatter([1, 2], [5, 6], c=[1.0, 9.0], cmap="plasma")
        g.fig.colorbar(m, label="Speed", loc="b", queue=queue)

    g.add_legend(title="Revised").add_legend(title="Final")
    guides = json.loads(g.to_json())["guides"]
    names = sorted(v["Legend"]["title"] for v in guides if "Legend" in v)
    bars = [v["Colorbar"]["label"] for v in guides if "Colorbar" in v]
    if other == "legend":
        assert names == ["Extra", "Final"]
    else:
        assert bars == ["Speed"]
        assert names == ["Final"]


# ── 13. Round 4 QA Regression Suite ─────────────────────────────────────────


@pytest.mark.parametrize("col", [None, "p"])
@pytest.mark.parametrize("label", ["control", "aux"])
def test_xarray_style_kwargs_do_not_trigger_extra_dim_broadcast(
    col: str | None, label: str
) -> None:
    xr = pytest.importorskip("xarray")
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB"), "size": [3, 9, 15]}
    ds = xr.Dataset(
        {k: ("s", v) for k, v in d.items()} | {"aux": (("s", "j"), np.ones((3, 4)))}
    )
    g = plt.FacetGrid(ds, col=col).map_dataframe("scatter", "x", "y", label=label)
    total_pts = sum(len(s["Scatter"]["x"]) for a in _spec_axes(g) for s in a["series"])
    assert total_pts == 3


@pytest.mark.parametrize("col", [None, "p"])
def test_xarray_callback_ignores_auxiliary_dimension(col: str | None) -> None:
    xr = pytest.importorskip("xarray")
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB"), "size": [3, 9, 15]}
    ds = xr.Dataset(
        {k: ("s", v) for k, v in d.items()} | {"aux": (("s", "j"), np.ones((3, 4)))}
    )

    def draw(sub: Any, ax: Axes) -> None:
        ax.scatter(sub["x"], sub["y"])

    g = plt.FacetGrid(ds, col=col).map_dataframe(draw)
    total_pts = sum(len(s["Scatter"]["x"]) for a in _spec_axes(g) for s in a["series"])
    assert total_pts == 3


@pytest.mark.parametrize("queue", [False, True])
def test_add_legend_deferred_facet_replacement(queue: bool) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    g = plt.facet(d, x="x", y="y", hue="p")
    g.fig.legend(title="Extra", loc="b", queue=True)
    g.add_legend(title="Final", queue=queue)
    titles = [
        v["Legend"]["title"] for v in json.loads(g.to_json())["guides"] if "Legend" in v
    ]
    assert sorted(titles) == ["Extra", "Final"]

    # Repeated queued replacement + atomic failure rollback
    g2 = plt.facet(d, x="x", y="y", hue="p")
    g2.fig.legend(title="Extra", loc="b", queue=True)
    g2.add_legend(title="FirstQueued", queue=True)
    with pytest.raises(ValueError):
        g2.add_legend(loc="nowhere", queue=True)
    g2.add_legend(title="SecondQueued", queue=True)
    titles2 = [
        v["Legend"]["title"]
        for v in json.loads(g2.to_json())["guides"]
        if "Legend" in v
    ]
    assert sorted(titles2) == ["Extra", "SecondQueued"]


# ── 14. Round 5 QA Regression Suite ─────────────────────────────────────────


@pytest.mark.parametrize("flush", ["none", "to_json", "to_svg"])
@pytest.mark.parametrize("queued", [False, True])
def test_queued_facet_legend_replacement_after_flush(flush: str, queued: bool) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    g = plt.facet(d, x="x", y="y", hue="p")
    g.fig.legend(title="Extra", loc="b", queue=True)
    g.add_legend(title="First", queue=True)
    if flush != "none":
        getattr(g, flush)()
    g.add_legend(title="Final", queue=queued)
    titles = [
        v["Legend"]["title"] for v in json.loads(g.to_json())["guides"] if "Legend" in v
    ]
    assert sorted(titles) == ["Extra", "Final"]


def test_queued_legend_replacement_preserves_reused_user_slot() -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    g = plt.facet(d, x="x", y="y", hue="p")
    g.add_legend(title="First", queue=True)
    titles_before = [
        v["Legend"]["title"] for v in json.loads(g.to_json())["guides"] if "Legend" in v
    ]
    assert titles_before == ["First"]

    g.fig.legend(title="Extra", loc="r", queue=True)
    g.add_legend(title="Final", loc="l")
    titles_after = [
        v["Legend"]["title"] for v in json.loads(g.to_json())["guides"] if "Legend" in v
    ]
    assert sorted(titles_after) == ["Extra", "Final"]


@pytest.mark.parametrize("col", [None, "p"])
@pytest.mark.parametrize("first", [False, True])
def test_chained_xarray_calls_stay_independent(col: str | None, first: bool) -> None:
    xr = pytest.importorskip("xarray")
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    ds = xr.Dataset(
        {k: ("s", v) for k, v in d.items()}
        | {"aux": (("s", "j"), np.arange(12.0).reshape(3, 4))}
    )
    g = plt.FacetGrid(ds, col=col)
    if first:
        g.map_dataframe("scatter", "x", "aux")
    seen: list[Any] = []

    def draw(sub: Any, ax: Axes) -> None:
        seen.extend(sub["x"])
        ax.scatter(sub["x"], sub["y"])

    g.map_dataframe(draw)
    assert seen == [1, 2, 3]


@pytest.mark.parametrize("first", [False, True])
def test_chained_xarray_ungrouped_callback_reads_other_var(first: bool) -> None:
    xr = pytest.importorskip("xarray")
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    ds = xr.Dataset(
        {k: ("s", v) for k, v in d.items()}
        | {"aux": (("s", "j"), np.arange(12.0).reshape(3, 4))}
    )
    g = plt.FacetGrid(ds)
    if first:
        g.map_dataframe("scatter", "x", "y")
    seen: list[Any] = []

    def draw(sub: Any, ax: Axes) -> None:
        del ax
        seen.extend(sub["aux"])

    g.map_dataframe(draw)
    assert len(seen) == 12


# ── 15. Round 6 QA Regression Suite ─────────────────────────────────────────


@pytest.mark.parametrize("first", ["grid", "user"])
@pytest.mark.parametrize("loc", ["b", "r"])
@pytest.mark.parametrize("flush", [False, True])
def test_queued_user_and_facet_legend_same_location(
    first: str, loc: str, flush: bool
) -> None:
    d = {"x": [1, 2, 3], "y": [5, 6, 9], "p": list("AAB")}
    g = plt.facet(d, x="x", y="y", hue="p")

    def _add_user_legend() -> None:
        entry = plt.LegendEntry(label="Reference", color="green", kind="line")
        g.fig.legend(handles=[entry], title="User", loc=loc, queue=True)

    if first == "user":
        _add_user_legend()
    g.add_legend(title="First", queue=True, loc="r")
    if first == "grid":
        _add_user_legend()
    if flush:
        g.to_svg()
    g.add_legend(title="Final", loc="l")

    guides = json.loads(g.to_json())["guides"]
    labels = [
        e["label"] for v in guides if "Legend" in v for e in v["Legend"]["entries"]
    ]
    assert sorted(labels) == ["A", "B", "Reference"]
