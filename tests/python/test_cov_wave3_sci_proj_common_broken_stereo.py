"""Wave 3 behavioral tests for sci_proj/_common, _broken_axis_format/_grid, and _stereonet_planes."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.sci_proj._broken_axis_grid import (
    _apply_despine_to_grid,
    _map_frac_span_to_segments,
    _resolve_2d_labels,
    _resolve_scatter_sizes,
)
from plotato.sci_proj._common import (
    FigureResultMixin,
    TupleResultMixin,
    _spec_color_to_rgba,
    coerce_nonneg_int,
    coerce_palette_color,
    coerce_single_color_str,
    fmt_clean_number,
    inspect_axes_theme,
    normalize_color_str,
    resolve_axes_handle,
    resolve_colormap,
    to_float64_ndarray,
)
from plotato.sci_proj._stereonet_planes import (
    _extract_angle_pair,
    _extract_directions_3d,
    _extract_table_columns,
    _resolve_kind,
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


def test_sci_proj_common_helpers_and_result_mixins(tmp_path: Path) -> None:
    """sci_proj/_common helpers, theme inspection, and FigureResultMixin/TupleResultMixin work."""
    fig, axs = plt.subplots(1, 1, figsize=(4.0, 2.8))
    ax = axs[0]
    ax.plot([0.0, 1.0], [1.0, 2.0])

    # resolve_axes_handle unwraps 1x1 AxesGrid
    target, handle, ax_id = resolve_axes_handle(axs, allow_1x1_grid=True)
    assert target is ax and handle is ax._handle and ax_id == ax._id

    assert coerce_single_color_str(None) is None
    assert normalize_color_str((0.2, 0.4, 0.6, 1.0)).startswith("#")
    assert coerce_palette_color("   ") is None
    assert coerce_palette_color((1.0, 0.0, 0.0, 0.5)).startswith("#ff0000")
    with pytest.raises(TypeError):
        coerce_palette_color(12345)  # type: ignore[arg-type]

    # to_float64_ndarray with object array containing None
    arr_obj = to_float64_ndarray(np.array([1.0, None, 3.0], dtype=object))
    assert arr_obj.dtype == np.float64 and np.isnan(arr_obj[1])

    # coerce_nonneg_int with float integer, non-integer float, and non-number
    assert coerce_nonneg_int(3.0, "n") == 3
    with pytest.raises(ValueError):
        coerce_nonneg_int(2.5, "n")
    with pytest.raises(TypeError):
        coerce_nonneg_int("3", "n")

    # resolve_colormap fallback without _register_cmap
    dummy_ax = SimpleNamespace()
    assert resolve_colormap(dummy_ax, None, default="Plasma") == "Plasma"
    assert isinstance(resolve_colormap(dummy_ax, plt.Colormap("viridis")), str)
    assert isinstance(resolve_colormap(dummy_ax, "magma"), str)

    assert fmt_clean_number(float("nan")) == ""
    assert _spec_color_to_rgba("#ff0000") == pytest.approx((1.0, 0.0, 0.0, 1.0))
    assert _spec_color_to_rgba("not-a-color") is None
    assert _spec_color_to_rgba(12345) is None

    # inspect_axes_theme on broken handle returns light fallback
    is_dark, bg, lbl, xl = inspect_axes_theme(
        SimpleNamespace(spec_meta_json=lambda: "{bad"), 0
    )
    assert is_dark is False and bg == "#ffffff" and xl is None

    # FigureResultMixin + TupleResultMixin methods
    class _DemoResult(FigureResultMixin, TupleResultMixin):
        _DICT_KEYS = ("fig", "value")
        _EXTRA_KEYS = ("extra",)
        _KEY_ALIASES = {"val": "value"}
        _TUPLE_ATTRS = ("fig", "value")

        def __init__(self, f: plt.Figure, v: int) -> None:
            self.fig = f
            self.value = v
            self.extra = "ok"

    res = _DemoResult(fig, 42)
    assert len(res) == 2 and res[0] is fig and res[1] == 42
    assert res["val"] == 42 and res.get("missing", -1) == -1
    assert res.to_dict()["value"] == 42
    with pytest.raises(IndexError):
        _ = res[5]
    with pytest.raises(KeyError):
        _ = res["unknown_key"]
    with pytest.raises(KeyError):
        _ = res[object()]

    out_svg = tmp_path / "res.svg"
    res.savefig(out_svg)
    assert out_svg.is_file()
    assert res.to_html().startswith("<!") or "<svg" in res.to_html()
    assert isinstance(res.to_typst(), str)


def test_broken_axis_format_and_grid_helpers() -> None:
    """BrokenAxes format guards, partial bounds, legends, despine, and grid helpers work."""
    bax = plt.sci_proj.broken_axes(
        xlims=((0.0, 5.0), (20.0, 25.0)),
        ylims=((0.0, 10.0), (50.0, 60.0)),
        tilt=45.0,
        despine=False,
        figsize=(5.5, 4.0),
    )
    bax.plot([1.0, 4.0, 21.0, 24.0], [2.0, 8.0, 52.0, 58.0], label="Signal")
    bax.format(
        supxlabel="Time ($t$)",
        supylabel="Amplitude ($y$)",
        abc="a.",
        abc_loc="ul",
        legend={"loc": "ur"},
    )
    with pytest.raises(ValueError, match="yreverse"):
        bax.format(yreverse=True)
    svg = bax.fig.to_svg()
    assert "Time" in svg and "Amplitude" in svg

    # 1D broken x-axis with partial unbroken ylim/ymax and yreverse flip
    bax_x = plt.sci_proj.broken_axes(
        xlims=((0.0, 5.0), (15.0, 20.0)), figsize=(5.0, 3.0)
    )
    bax_x.plot([1.0, 4.0, 16.0, 19.0], [1.0, 4.0, 2.0, 5.0], label="Curve")
    bax_x.format(ylim=(0.0, None), ymax=8.0, yreverse=True, legend=True)
    assert bax_x.fig.to_svg().startswith("<svg")

    # Direct grid helpers
    _apply_despine_to_grid(bax.axs, False)
    df_lbl = pd.DataFrame({"c1": [1.0], "c2": [2.0]})
    assert _resolve_2d_labels(df_lbl, None, 2) == ["c1", "c2"]
    s_scaled, _ = _resolve_scatter_sizes(
        [1.0, 4.0, 9.0],
        area_size=False,
        absolute_size=False,
        smin=10.0,
        smax=50.0,
        default_ms=6.0,
    )
    assert np.asarray(s_scaled).size == 3
    assert _map_frac_span_to_segments(0.8, 0.2, [1.0, 2.0])
    assert _map_frac_span_to_segments(0.0, 1.0, []) == []


def test_stereonet_planes_table_and_direction_extractors() -> None:
    """_stereonet_planes handles duck Polars, pandas, mappings, 3D object vectors, and validation errors."""
    fig, ax = plt.subplots()
    assert _resolve_kind(ax, "wulff") == "wulff"

    class _FakePolarsDF:
        __module__ = "polars.dataframe"
        columns = ["strike", "dip"]

        def get_column(self, c: str):
            return SimpleNamespace(to_numpy=lambda: np.array([30.0, 60.0]))

    cols_pl = _extract_table_columns(_FakePolarsDF(), 2, "planes")
    assert len(cols_pl) == 2

    with pytest.raises(ValueError):
        _extract_table_columns(pd.DataFrame({"a": [1.0]}), 2, "planes")
    with pytest.raises(ValueError):
        _extract_table_columns({"a": [1.0]}, 2, "planes")
    with pytest.raises(ValueError, match="equal length"):
        _extract_table_columns({"a": [1.0, 2.0], "b": [1.0]}, 2, "planes")

    # _extract_angle_pair errors
    with pytest.raises(ValueError):
        _extract_angle_pair(
            "s", None, data={"s": [10.0]}, first_name="strike", second_name="dip"
        )
    with pytest.raises(ValueError):
        _extract_angle_pair(
            pd.DataFrame({"a": [1.0]}),
            None,
            data=None,
            first_name="strike",
            second_name="dip",
        )

    # _extract_directions_3d: empty, to_numpy fallback, 1D 3-vector, object array rows, bad row len
    assert _extract_directions_3d([]) is None
    assert _extract_directions_3d(np.array([1.0, 0.0, 0.0])).shape == (1, 3)

    class _CopyNumpy:
        def to_numpy(self, zero_copy_only: bool = True):
            if zero_copy_only:
                raise ValueError("need copy")
            return np.array([[0.0, 1.0, 0.0]])

    assert _extract_directions_3d(_CopyNumpy()).shape == (1, 3)

    obj_single = np.array([1.0, 2.0, 3.0], dtype=object)
    assert _extract_directions_3d(obj_single).shape == (1, 3)
    obj_rows = np.empty(2, dtype=object)
    obj_rows[0] = (1.0, 0.0, 0.0)
    obj_rows[1] = (0.0, 1.0, 0.0)
    assert _extract_directions_3d(obj_rows).shape == (2, 3)
    with pytest.raises(ValueError):
        _extract_directions_3d(np.array([1.0, 2.0], dtype=object))
