"""Wave 3 behavioral tests for bio/_clustermap_tracks, _common, _clustermap_data, and _clustermap_render."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

import plotato as plt
from plotato.bio._clustermap_data import (
    _extract_2d_matrix,
    _is_polars_numeric_dtype,
    _normalize_axis_spec,
    _validate_metric_method,
)
from plotato.bio._clustermap_tracks import (
    _align_pandas_by_index,
    _parse_color_tracks,
    _series_to_track,
    _try_parse_color,
)
from plotato.bio._common import (
    apply_axes_post,
    coerce_color_list,
    column_to_list,
    dataframe_to_records,
    extract_col,
    pandas_non_range_index_labels,
    table_columns,
    to_bool_list,
    to_str_list,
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


def test_bio_common_table_and_coercion_helpers() -> None:
    """bio/_common covers pyarrow/polars-duck tables, column conversions, booleans, and axes post-processing."""
    pa_tbl = pa.table({"a": [1, 2], "b": [b"x", b""]})
    assert table_columns(pa_tbl) == ["a", "b"]
    assert table_columns(123) == []
    assert dataframe_to_records(pa_tbl) == [{"a": 1, "b": b"x"}, {"a": 2, "b": b""}]

    # Duck Polars DataFrame without to_dicts
    class _FakePolarsDF:
        __module__ = "polars.dataframe"
        columns = ["id", "v"]

        def get_column(self, c: str):
            return SimpleNamespace(
                to_list=lambda: ["r1", "r2"] if c == "id" else [1.0, 2.0]
            )

    assert dataframe_to_records(_FakePolarsDF()) == [
        {"id": "r1", "v": 1.0},
        {"id": "r2", "v": 2.0},
    ]

    # extract_col on DataFrame index name + missing column KeyError
    df = pd.DataFrame({"val": [1.0, 2.0]}, index=pd.Index(["g1", "g2"], name="gene"))
    assert list(extract_col(df, "gene")) == ["g1", "g2"]
    with pytest.raises(KeyError, match="missing"):
        extract_col(df, "missing")

    # column_to_list variants + TypeError
    assert column_to_list(np.array([[1, 2]])) == [1, 2]
    assert column_to_list(pa.array([3, 4])) == [3, 4]
    with pytest.raises(TypeError):
        column_to_list(123)

    # pandas_non_range_index_labels, to_str_list with bytes, to_bool_list, coerce_color_list
    assert pandas_non_range_index_labels(SimpleNamespace()) is None
    assert pandas_non_range_index_labels(pd.DataFrame({"a": [1, 2]})) is None
    assert to_str_list([b"geneA", b"   "], prefix="Row") == ["geneA", "Row2"]
    assert to_bool_list([None, "yes", "0", "True"]) == [False, True, False, True]
    assert coerce_color_list("#2563eb") == ["#2563eb"]
    assert len(coerce_color_list(np.array([[1.0, 0.0, 0.0, 1.0]]))) == 1

    # apply_axes_post on duck axes without .format() and with legend_kw
    calls: list[tuple[str, object]] = []
    duck_ax = SimpleNamespace(
        set_xlabel=lambda s: calls.append(("x", s)),
        set_ylabel=lambda s: calls.append(("y", s)),
        set_title=lambda s: calls.append(("t", s)),
        _maybe_add_guides=lambda m, legend=None, legend_kw=None: calls.append(
            ("leg", legend_kw)
        ),
    )
    apply_axes_post(
        duck_ax,
        xlabel="X",
        ylabel="Y",
        title="T",
        legend="ur",
        legend_kw={"frameon": False},
    )
    assert (
        ("x", "X") in calls
        and ("y", "Y") in calls
        and ("t", "T") in calls
        and ("leg", {"frameon": False}) in calls
    )


def test_clustermap_data_tracks_and_render_full_options() -> None:
    """clustermap data extraction, duck Polars, color tracks, custom string annotations, and validation work."""
    # _validate_metric_method and _normalize_axis_spec errors
    with pytest.raises(ValueError):
        _validate_metric_method("cosine", "ward")
    with pytest.raises(ValueError):
        _normalize_axis_spec(True, "z_score")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        _normalize_axis_spec(2, "z_score")
    with pytest.raises(ValueError):
        _normalize_axis_spec("depth", "z_score")
    assert _normalize_axis_spec("col", "z_score") == 1

    # _is_polars_numeric_dtype + duck Polars DataFrame with leading ID column and all-numeric columns
    assert _is_polars_numeric_dtype(None) is False
    assert _is_polars_numeric_dtype("Float64") is True
    assert _is_polars_numeric_dtype(SimpleNamespace(is_numeric=lambda: True)) is True

    class _FakePlSeries:
        __module__ = "polars.series"

        def __init__(self, name: str, vals: list, dtype: str) -> None:
            self.name = name
            self._vals = vals
            self.dtype = dtype

        def to_list(self):
            return list(self._vals)

        def to_numpy(self):
            return np.asarray(self._vals)

    class _FakePlDF:
        __module__ = "polars.dataframe"

        def __init__(self, cols: dict[str, tuple[list, str]]) -> None:
            self._cols = cols
            self.columns = list(cols.keys())
            self.height = len(next(iter(cols.values()))[0]) if cols else 0

        def get_column(self, c: str):
            vals, dt = self._cols[c]
            return _FakePlSeries(c, vals, dt)

        def select(self, names: list[str]):
            return _FakePlDF({c: self._cols[c] for c in names})

        def to_numpy(self):
            return np.column_stack([self._cols[c][0] for c in self.columns])

    pl_with_id = _FakePlDF(
        {
            "gene": (["G1", "G2"], "Utf8"),
            "s1": ([1.0, 2.0], "Float64"),
            "s2": ([3.0, 4.0], "Float64"),
        }
    )
    ext_id = _extract_2d_matrix(pl_with_id)
    assert ext_id.row_labels == ["G1", "G2"] and ext_id.values.shape == (2, 2)

    pl_num = _FakePlDF({"s1": ([1.0, 2.0], "Float64"), "s2": ([3.0, 4.0], "Float64")})
    assert _extract_2d_matrix(pl_num).values.shape == (2, 2)

    with pytest.raises(ValueError):
        _extract_2d_matrix(_FakePlDF({}))
    with pytest.raises(ValueError):
        _extract_2d_matrix(np.array([1.0, 2.0, 3.0]))

    # Color track helpers with Polars Series/DF ducks and pandas index alignment
    assert _try_parse_color(12345) is None
    s_pd = pd.Series(["#2563eb", "#dc2626"], index=["r1", "r2"], name="group")
    aligned = _align_pandas_by_index(s_pd, ["r1", "r2"], 2)
    assert list(aligned) == ["#2563eb", "#dc2626"]
    assert (
        _series_to_track(_FakePlSeries("grp", ["A", "B"], "Utf8"), 2, None, None)
        is not None
    )
    pl_tracks_df = _FakePlDF({"t1": (["#2563eb", "#dc2626"], "Utf8")})
    assert len(_parse_color_tracks(pl_tracks_df, 2, None, None, "row_colors")) == 1

    # End-to-end clustermap with custom string annotations, robust=True, dpi, xrotation/yrotation, colorbar loc='b'
    df_cm = pd.DataFrame(
        [[1.0, 2.0, 3.0], [2.5, 1.5, 0.5], [0.2, 3.5, 2.2]],
        index=["GeneA", "GeneB", "GeneC"],
        columns=["S1", "S2", "S3"],
    )
    annot_2d = np.array(
        [["a", "b", "c"], ["d", "", "f"], ["g", "h", None]], dtype=object
    )
    res = plt.bio.clustermap(
        df_cm,
        annot=annot_2d,
        robust=True,
        dpi=96,
        xrotation=45.0,
        yrotation=0.0,
        cbar_loc="b",
        row_colors=pd.Series(
            ["#2563eb", "#dc2626", "#16a34a"], index=df_cm.index, name="Path"
        ),
        aspect=None,
    )
    svg = res.fig.to_svg()
    assert "GeneA" in svg and "S1" in svg

    # Validation errors in _prepare_clustermap_inputs / _build_clustermap_figure
    with pytest.raises(ValueError, match="both"):
        plt.bio.clustermap(df_cm, z_score=0, standard_scale=1)
    with pytest.raises(ValueError):
        plt.bio.clustermap(df_cm, aspect="equal")
    with pytest.raises(ValueError):
        plt.bio.clustermap(df_cm, extent=[0, 1, 0, 1])
    with pytest.raises(ValueError):
        plt.bio.clustermap(df_cm, transpose=True)
    with pytest.raises(ValueError):
        plt.bio.clustermap(df_cm, annot=np.array([["x"]]))
    with pytest.raises(ValueError):
        plt.bio.clustermap(df_cm, figsize=(-1.0, 4.0))
