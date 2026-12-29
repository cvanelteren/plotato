"""Wave 2 behavioral coverage for bio stats/upset/common, broken_axis format/grid, rc, and Formatter."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._tickers_formatter import Formatter
from plotato.bio._common import (
    column_to_list,
    dataframe_to_records,
    extract_col,
    pandas_non_range_index_labels,
    table_columns,
    to_str_list,
    validate_finite_scalar,
)
from plotato.bio._genomics_upset import _parse_upset_memberships, upset
from plotato.bio._survival_dose_stats import (
    _build_km_groups_from_vectors,
    _extract_km_groups,
    _parse_km_groups_container,
    fit_hill_4pl,
    logrank_test,
)
from plotato.rc import rc
from plotato.sci_proj import broken_axes
from plotato.sci_proj._broken_axis_grid import (
    _map_frac_span_to_segments,
    _resolve_scatter_sizes,
)
from plotato.sci_proj._common import (
    coerce_nonneg_int,
    coerce_palette_color,
    coerce_single_color_str,
    inspect_axes_theme,
    resolve_colormap,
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


def test_bio_common_survival_stats_and_upset_parsers() -> None:
    # bio._common helpers
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]}, index=["r1", "r2"])
    assert table_columns(df) == ["a", "b"]
    assert extract_col(df, "a") is not None
    assert column_to_list(df["b"]) == ["x", "y"]
    assert dataframe_to_records(df)[0]["a"] == 1.0
    assert pandas_non_range_index_labels(df) == ["r1", "r2"]
    assert to_str_list(["p", None, 3]) == ["p", "", "3"]
    assert validate_finite_scalar(2.5, "val") == 2.5
    with pytest.raises(ValueError):
        validate_finite_scalar(float("nan"), "val")

    # Survival KM parsers across DataFrame, dict-of-groups, and vectors + logrank_test + fit_hill_4pl
    df_km = pd.DataFrame(
        {
            "time": [1.0, 2.5, 4.0, 6.0, 1.5, 3.0, 5.0, 8.0],
            "event": [1, 1, 0, 1, 1, 0, 1, 1],
            "group": ["Ctrl", "Ctrl", "Ctrl", "Ctrl", "Drug", "Drug", "Drug", "Drug"],
        }
    )
    groups_df = _parse_km_groups_container(
        {
            "Ctrl": ([1.0, 2.5, 4.0, 6.0], [1, 1, 0, 1]),
            "Drug": ([1.5, 3.0, 5.0, 8.0], [1, 0, 1, 1]),
        }
    )
    assert len(groups_df) == 2
    groups_vec = _build_km_groups_from_vectors(
        df_km["time"].to_numpy(),
        df_km["event"].to_numpy(),
        df_km["group"].to_numpy(),
        label=None,
    )
    assert len(groups_vec) == 2
    groups_map = _extract_km_groups(
        (),
        data=df_km,
        time="time",
        event="event",
        group="group",
    )
    assert len(groups_map) == 2
    lr = logrank_test(
        [
            ([1.0, 2.5, 4.0, 6.0], [1, 1, 0, 1]),
            ([1.5, 3.0, 5.0, 8.0], [1, 0, 1, 1]),
        ]
    )
    assert lr is not None and 0.0 <= lr[1] <= 1.0
    doses = np.array([0.01, 0.1, 1.0, 10.0, 100.0])
    resp = np.array([5.0, 15.0, 50.0, 88.0, 96.0])
    hill = fit_hill_4pl(doses, resp)
    assert hill.ic50 > 0.0

    # UpSet parsers: DataFrame indicator, MultiIndex Series, 2D ndarray, bitmasks, iterable-of-sets
    ind_df = pd.DataFrame({"S1": [1, 1, 0, 1], "S2": [0, 1, 1, 1], "S3": [0, 0, 1, 1]})
    names_df, masks_df, _ = _parse_upset_memberships(ind_df, None)
    assert names_df == ["S1", "S2", "S3"] and len(masks_df) == 4

    mi = pd.MultiIndex.from_tuples(
        [(True, False), (True, True), (False, True)], names=["X", "Y"]
    )
    ser_mi = pd.Series([3, 5, 2], index=mi)
    names_mi, masks_mi, _ = _parse_upset_memberships(ser_mi, None)
    assert names_mi == ["X", "Y"] and len(masks_mi) == 10

    names_arr, masks_arr, _ = _parse_upset_memberships(
        np.array([[1, 0], [1, 1], [0, 1]]), None
    )
    assert names_arr == ["Set 0", "Set 1"] and len(masks_arr) == 3

    names_bm, masks_bm, _ = _parse_upset_memberships([1, 2, 3, 3], ["P", "Q"])
    assert names_bm == ["P", "Q"] and masks_bm == [1, 2, 3, 3]

    names_it, masks_it, _ = _parse_upset_memberships(
        [["A", "B"], "A", None, [b"B"]], None
    )
    assert names_it == ["A", "B"] and len(masks_it) == 4

    res_up = upset(ind_df, sort_by="degree", min_subset_size=1)
    assert "S1" in res_up.fig.to_svg()


def test_sci_proj_common_and_broken_axis_embedded_format_grid() -> None:
    # sci_proj._common helpers
    assert coerce_nonneg_int(3, "n") == 3
    with pytest.raises(ValueError):
        coerce_nonneg_int(-1, "n")
    with pytest.raises(TypeError):
        coerce_nonneg_int(True, "n")
    assert coerce_single_color_str((0.0, 0.5, 1.0)).startswith("#")
    assert coerce_palette_color("#dc2626") == "#dc2626"
    assert coerce_palette_color((0.0, 0.5, 1.0)) is not None
    fig_host, axs_host = plt.subplots(ncols=2, figsize=(7.5, 3.2))
    cm = resolve_colormap(axs_host[0], "viridis")
    assert cm is not None
    theme_info = inspect_axes_theme(fig_host._handle, axs_host[0]._id)
    assert isinstance(theme_info, tuple) and len(theme_info) == 4

    # Embedded BrokenAxes inside a multi-panel figure + format guards, tick routing, tilt slashes
    bax = axs_host[0].broken_axis(
        xlims=[(0.0, 5.0), (20.0, 25.0)],
        tilt=45.0,
        d=0.02,
    )
    x = np.concatenate([np.linspace(0.0, 5.0, 15), np.linspace(20.0, 25.0, 15)])
    bax.plot(x, np.sin(x), color="#2563eb", label="Signal")
    bax.scatter([1.0, 22.0], [0.5, -0.5], s=[25.0, 50.0], color="#dc2626")
    bax.format(
        xlabel="Time ($t$)",
        ylabel="Amplitude ($A$)",
        title="Embedded Break",
        abc="a)",
        xticks=[0.0, 2.5, 5.0, 20.0, 22.5, 25.0],
        xticklabels=["0", "2.5", "5", "20", "22.5", "25"],
        yreverse=True,
        grid=True,
    )
    with pytest.raises(ValueError, match="cannot be set on an embedded"):
        bax.format(suptitle="Forbidden")
    with pytest.raises(ValueError, match="Cannot pass a single 'xlim'"):
        bax.format(xlim=(0.0, 10.0))
    with pytest.raises(ValueError, match="Cannot toggle"):
        bax.format(xreverse=True)
    with pytest.raises(ValueError, match="length"):
        bax.format(xticks=[1.0, 2.0], xticklabels=["only1"])

    # Standalone broken_axes + set_xlabel/set_ylabel/set_title + grid helpers
    bax2 = broken_axes(ylims=[(0.0, 10.0), (50.0, 60.0)], refwidth=3.5)
    bax2.plot([0.0, 1.0, 2.0], [2.0, 8.0, 55.0], color="#16a34a")
    bax2.set_xlabel("Step ($k$)")
    bax2.set_ylabel("Value ($v$)")
    bax2.set_title("Standalone Break")
    assert "Standalone Break" in bax2.fig.to_svg()
    assert "Embedded Break" in fig_host.to_svg()

    spans = _map_frac_span_to_segments(0.1, 0.9, [0.5, 0.5])
    assert len(spans) == 2
    sz, is_area = _resolve_scatter_sizes(
        np.array([10.0, 20.0, 30.0]),
        area_size=True,
        absolute_size=False,
        smin=10.0,
        smax=50.0,
        default_ms=6.0,
    )
    assert sz is not None and isinstance(is_area, bool)


def test_rc_configurator_validation_load_save_and_formatter_factory(
    tmp_path: Path,
) -> None:
    # rc configurator validation, context find, setdefault, update, delitem, save/load
    orig_size = rc["font.size"]
    try:
        assert "font.size" in rc
        assert rc.font_size == orig_size
        with pytest.raises(AttributeError):
            _ = rc.definitely_missing_rc_attr_xyz
        with pytest.raises(ValueError, match="Invalid text.mode"):
            rc["text.mode"] = "bogus_mode"
        with pytest.raises(ValueError, match="Invalid text.mode"):
            rc["text.mode"] = 123
        with pytest.raises(ValueError, match="Invalid text.usetypst"):
            rc["text.usetypst"] = "yes"
        with pytest.raises(ValueError, match="Invalid text.typst.preamble"):
            rc["text.typst.preamble"] = 42
        with pytest.raises(ValueError, match="Invalid cycle"):
            rc["cycle"] = 12345

        with rc.context({"font.size": 11.5}):
            assert rc.find("font.size", context=True) == 11.5
            assert rc.find("axes.linewidth", context=True) is None
            rc.update([("axes.linewidth", 1.1)], grid=True)
            assert rc["axes.linewidth"] == pytest.approx(1.1)

        with pytest.raises(TypeError, match="at most 1"):
            rc.update({}, {})

        rc["custom.wave2_tmp"] = 7
        assert rc.setdefault("custom.wave2_tmp", 99) == 7
        del rc["custom.wave2_tmp"]
        assert "custom.wave2_tmp" not in rc
        assert rc.setdefault("custom.wave2_tmp2", 42) == 42
        assert rc.pop("custom.wave2_tmp2") == 42

        cfg_path = tmp_path / "plotatorc"
        cfg_path.write_text(
            "# comment\nfont.size: 10.5\ngrid: True\n", encoding="utf-8"
        )
        with rc.context():
            rc.load(cfg_path)
            assert rc["font.size"] == pytest.approx(10.5)
    finally:
        rc["font.size"] = orig_size

    # Formatter factory exhaustive branch coverage
    for spec in (
        None,
        True,
        False,
        "auto",
        "null",
        "simple",
        "sci",
        "log",
        "logit",
        "sigfig",
        "pi",
        "e",
        "tau",
        "deg",
        "dms",
        "lon",
        "dmslon",
        "lat",
        "dmslat",
        "discreteminor",
        "concise",
        "cfdatetime",
        "percent",
        "%Y-%m-%d",
        "%.2f",
        "{x:.1f}",
        ["A", "B", "C"],
        np.array(["X", "Y"]),
        ("sigfig", 3),
        lambda x, pos=None: f"v={x:.0f}",
    ):
        fmt = Formatter(spec)
        assert fmt is not None
        assert repr(fmt)

    fmt_idx = Formatter("index", ["One", "Two"])
    assert fmt_idx.format_data(1) == "Two"
    assert Formatter(fmt_idx) is fmt_idx
    with pytest.raises(ValueError, match="Unknown formatter"):
        Formatter("totally_unknown_formatter_xyz")
    with pytest.raises(TypeError, match="Unsupported formatter"):
        Formatter(12345)
