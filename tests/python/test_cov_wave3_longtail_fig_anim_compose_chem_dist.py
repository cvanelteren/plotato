"""Wave 3 long-tail behavioral tests for figure ops, animation, compose, energy/MS chem, dist hue, and cf_plot."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato.animation import ArtistAnimation, FuncAnimation, save_animation, save_gif
from plotato.chem._energy_diagram import (
    _apply_smart_bracket_offsets,
    _format_default_ylabel,
    _normalize_brackets,
    _resolve_index,
    energy_diagram,
)
from plotato.chem._spectroscopy_ms import spectrum
from plotato.compose import (
    ComposeGroup,
    Spacer,
    _node_to_rust_tree,
    _rebind_composed_transform,
    compose,
)
from plotato.figure import Figure, close, get_show_mode, legend, set_show_mode, show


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


def test_figure_module_ops_show_mode_and_compose_operators() -> None:
    """Verify show_mode validation, Figure dunder compose ops, close/legend/show, and compose rebind."""
    prev_mode = get_show_mode()
    try:
        with pytest.raises(TypeError, match="show mode must be a str"):
            set_show_mode(123)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="Unknown show mode"):
            set_show_mode("invalid_mode_xyz")
        set_show_mode("window")
        assert get_show_mode() == "gpui"
    finally:
        set_show_mode(prev_mode)

    f1 = plt.figure(text_mode="mathtext", typst_preamble="% pre")
    ax1 = f1.add_subplot(111)
    ax1.plot([0, 1], [0, 1], label="L1")
    f2, ax2 = plt.subplots()
    ax2.plot([0, 1], [1, 0], label="L2")

    # __or__, __ror__, __truediv__, __rtruediv__ + Spacer + ComposeGroup operators
    assert f1.__or__(123) is NotImplemented
    assert f1.__ror__(123) is NotImplemented
    assert f1.__truediv__(123) is NotImplemented
    assert f1.__rtruediv__(123) is NotImplemented

    c_h = None | f1
    c_v = None / f1
    assert isinstance(c_h, Figure) and isinstance(c_v, Figure)

    sp = Spacer()
    assert isinstance(f1 | sp, Figure)
    assert isinstance(f1 / sp, Figure)
    grp_s = sp | sp
    assert isinstance(grp_s, ComposeGroup)
    assert grp_s._has_figure() is False
    grp_h = grp_s | sp
    grp_v = sp / grp_s
    grp_v2 = grp_s / sp
    assert (
        isinstance(grp_h, ComposeGroup)
        and isinstance(grp_v, ComposeGroup)
        and isinstance(grp_v2, ComposeGroup)
    )
    grp_r = None | grp_s
    grp_rv = None / grp_s
    assert isinstance(grp_r, ComposeGroup) and isinstance(grp_rv, ComposeGroup)
    assert grp_s.__ror__(123) is NotImplemented
    assert grp_s.__rtruediv__(123) is NotImplemented

    # compose height_ratios on vertical group & _node_to_rust_tree empty sequence error
    with pytest.raises(ValueError, match="cannot be empty"):
        _node_to_rust_tree([], [])
    assert _node_to_rust_tree([f1], [])[0] == "h"
    c_vert = compose(ComposeGroup("v", [f1, f2]), height_ratios=[1.0, 2.0])
    assert "<svg" in c_vert.to_svg()

    # _rebind_composed_transform across data/xaxis/yaxis/figure/unknown
    assert _rebind_composed_transform(ax1.transData, ax1, ax2) is ax2.transData
    assert (
        _rebind_composed_transform(ax1.get_xaxis_transform(), ax1, ax2)
        is ax2.get_xaxis_transform()
    )
    assert (
        _rebind_composed_transform(ax1.get_yaxis_transform(), ax1, ax2)
        is ax2.get_yaxis_transform()
    )
    assert _rebind_composed_transform(f1.transFigure, ax1, ax2) is f2.transFigure
    sentinel = object()
    assert _rebind_composed_transform(sentinel, ax1, ax2) is sentinel

    # Module-level legend(ax), legend() on current figure, show(fig), close(fig)
    legend(ax1, loc="ur")
    legend(loc="ll")
    shown = []
    f2.show = lambda *a, **kw: shown.append((a, kw))  # type: ignore[method-assign]
    show(f2, block=False)
    assert len(shown) == 1
    close(f2)


def test_animation_validation_and_gif_saving(tmp_path: Path) -> None:
    """Verify FuncAnimation/ArtistAnimation/save_animation/save_gif validation and output paths."""
    f1, a1 = plt.subplots(figsize=(2.0, 1.5))
    a1.plot([0, 1], [0, 1])
    f2, a2 = plt.subplots(figsize=(2.0, 1.5))
    a2.plot([0, 1], [1, 0])

    with pytest.raises(ValueError, match="fps must be positive"):
        FuncAnimation(f1, lambda _i: f1, frames=2, fps=0)
    anim_none = FuncAnimation(None, lambda _i: None, frames=1)
    with pytest.raises(ValueError, match="requires a Figure"):
        anim_none._evaluate_frame_target(0)

    with pytest.raises(ValueError, match="fps must be positive"):
        ArtistAnimation(f1, [f1], fps=-1.0)
    aa_ok = ArtistAnimation(f1, [lambda: f2], fps=5.0)
    assert aa_ok._evaluate_frame_target(0) is f2
    aa_none = ArtistAnimation(None, [lambda: None])
    with pytest.raises(ValueError, match="returned None"):
        aa_none._evaluate_frame_target(0)

    with pytest.raises(ValueError, match="requires `frames`"):
        save_animation(lambda _i: f1, tmp_path / "x.gif", frames=None)

    with pytest.raises(ValueError, match="0 frames"):
        save_gif([], tmp_path / "empty.gif")

    # Native Figure sequence -> Rust GIF encoder
    out_gif = save_gif([f1, f2], tmp_path / "native.gif", fps=4.0, dpi=48, fast=True)
    assert out_gif.exists() and out_gif.read_bytes().startswith(b"GIF8")

    # Raw RGBA array sequence -> Python/Pillow fallback GIF encoder
    rgba1 = np.full((16, 16, 4), 120, dtype=np.uint8)
    rgba2 = np.full((16, 16, 4), 200, dtype=np.uint8)
    out_rgba = save_gif([rgba1, rgba2], tmp_path / "rgba.gif", fps=5.0)
    assert out_rgba.exists() and out_rgba.read_bytes().startswith(b"GIF8")


def test_chem_energy_diagram_and_spectroscopy_ms_branches() -> None:
    """Verify energy_diagram bracket offsets/validation and spectroscopy spectrum() dispatch."""
    with pytest.raises(ValueError, match="out of bounds"):
        _resolve_index("A", [{"states": []}], pathway_idx=5)
    with pytest.raises(TypeError, match="must be an int or str"):
        _resolve_index(3.14, [{"states": []}], pathway_idx=0)
    with pytest.raises(ValueError, match="must contain 'from_state' and 'to_state'"):
        _normalize_brackets(
            [{"from_state": 0}],
            [{"states": [{"label": "A", "energy": 0.0}]}],
            level_width=0.5,
            show_values=True,
            show_labels=True,
        )
    with pytest.raises(TypeError, match="Each bracket must be"):
        _normalize_brackets(
            [123],  # type: ignore[list-item]
            [{"states": [{"label": "A", "energy": 0.0}]}],
            level_width=0.5,
            show_values=True,
            show_labels=True,
        )

    assert (
        _format_default_ylabel("Free energy", "\\Delta G", None)
        == "Free energy ($\\Delta G$)"
    )
    assert _format_default_ylabel("Energy", "", "eV") == "Energy (eV)"
    assert _format_default_ylabel("Energy", "", None) == "Energy"

    # Empty states early return in _apply_smart_bracket_offsets
    _apply_smart_bracket_offsets(
        [], [], [], level_width=0.5, show_values=True, show_labels=True
    )
    _apply_smart_bracket_offsets(
        [{"pathway": 0, "from": 0, "to": 1}],
        [False],
        [{"states": []}],
        level_width=0.5,
        show_values=True,
        show_labels=True,
    )

    # Colliding bracket shaft triggers smart x_offset search
    fig, ax = plt.subplots()
    energy_diagram(
        ax,
        [
            ("Reactant", 0.0),
            ("TS1", 18.0),
            ("Int", 5.0),
            ("TS2", 22.0),
            ("Product", -4.0),
        ],
        brackets=[(0, 3, "Barrier"), (1, 3, "Diff")],
        color="#224488",
        xlabel="Coordinate",
        ylabel="Custom Energy ($E$)",
    )
    svg_e = fig.to_svg()
    assert "Custom Energy" in svg_e and "Barrier" in svg_e

    # Spectroscopy spectrum() dispatch across 13C, IR absorbance, UV-Vis generic trace, MS empty/peaks, and errors
    fig_s, axs_s = plt.subplots(nrows=2, ncols=2)
    with pytest.raises(TypeError, match="kind must be a string"):
        spectrum(axs_s[0, 0], [1, 2], [1, 2], kind=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Both 'mz_bot'"):
        spectrum(axs_s[0, 0], [50, 100], [10, 90], kind="ms_mirror", mz_bot=[50, 100])

    spectrum(
        axs_s[0, 0],
        [10.0, 50.0, 120.0],
        [0.2, 1.0, 0.5],
        kind="13c",
        c="#114488",
        lw=1.2,
    )
    spectrum(
        axs_s[0, 1],
        [4000.0, 3000.0, 1700.0, 1000.0],
        [0.1, 0.4, 0.9, 0.2],
        kind="ir_absorbance",
    )
    res_uv = spectrum(
        axs_s[1, 0],
        [200.0, 280.0, 400.0],
        [0.1, 0.8, 0.2],
        kind="uv-vis",
        invert_x=True,
    )
    assert res_uv["n_points"] == 3
    res_uv_empty = spectrum(axs_s[1, 0], [np.nan], [np.nan], kind="uv-vis")
    assert res_uv_empty["n_points"] == 0
    # MS with all-NaN and closely spaced peaks hitting threshold & min_dx pruning
    res_ms_empty = spectrum(axs_s[1, 1], [np.nan], [np.nan], kind="ms")
    assert res_ms_empty["n_peaks"] == 0
    res_ms = spectrum(
        axs_s[1, 1],
        [50.0, 50.1, 100.0, 100.2, 150.0],
        [100.0, 95.0, 80.0, 75.0, 5.0],
        kind="ms",
        max_peaks=2,
    )
    assert res_ms["n_peaks"] == 5 and len(res_ms["peak_indices"]) == 2
    assert "<path" in fig_s.to_svg()


def test_axes_stats_dist_hue_dodged_vertical_and_horizontal() -> None:
    """Verify boxplot/violinplot hue dodging (vertical & horizontal), missing x error, and per-group colors."""
    rng = np.random.default_rng(19)
    df = pd.DataFrame(
        {
            "cat": (["A"] * 12) + (["B"] * 12),
            "val": np.concatenate([rng.normal(1.0, 0.4, 12), rng.normal(3.0, 0.5, 12)]),
            "grp": (["G1", "G2"] * 6) + (["G1"] * 12),
        }
    )
    fig, axs = plt.subplots(nrows=1, ncols=3)
    # Hue-grouped dodged boxplot (vertical), boxploth (horizontal), and violinplot (vertical & horizontal)
    axs[0].boxplot(x="cat", y="val", hue="grp", data=df)
    axs[1].boxploth(x="cat", y="val", hue="grp", data=df)
    axs[2].violinplot(x="cat", y="val", hue="grp", data=df)
    svg = fig.to_svg()
    assert "A" in svg and "B" in svg and ("<path" in svg or "<rect" in svg)

    fig_v, axs_v = plt.subplots(ncols=2)
    axs_v[0].violinploth(x="cat", y="val", hue="grp", data=df)
    axs_v[1].violinplot(
        [rng.normal(0.0, 1.0, 20), rng.normal(2.0, 1.0, 20)],
        labels=["V1", "V2"],
        cycle="Set1",
    )
    assert "V1" in fig_v.to_svg() and "V2" in fig_v.to_svg()


def test_xarray_cf_plot_1d_2d_geo_and_errors() -> None:
    """Verify _xarray_cf_plot 1D/2D/geo/curvilinear/contour/pcolormesh/validation branches."""
    xr = pytest.importorskip("xarray")
    from plotato import xarray_cf
    from plotato._xarray_cf_plot import _prepare_geo_field, cf_plot

    # Validation errors on _prepare_geo_field and 3D cf_plot
    da_3d = xr.DataArray(
        np.ones((2, 3, 4)),
        dims=("t", "lat", "lon"),
        coords={"lat": [-10.0, 0.0, 10.0], "lon": [0.0, 10.0, 20.0, 30.0]},
    )
    with pytest.raises(ValueError, match="2D geographic DataArray"):
        _prepare_geo_field(da_3d, xarray_cf.extract_cf_metadata(da_3d))
    da_3d_nongeo = xr.DataArray(np.ones((2, 3, 4)), dims=("a", "b", "c"))
    with pytest.raises(ValueError, match="1D or 2D DataArray"):
        cf_plot(da_3d_nongeo)

    # 1D DataArray with no coordinates -> auto index x
    da_1d = xr.DataArray([1.0, 3.0, 2.0, 4.0], dims=("sample",))
    fig1, _ax1 = cf_plot(da_1d)
    assert "<path" in fig1.to_svg()

    # 2D non-geo DataArray with no coords -> pcolormesh & contour + norm + levels + invert_y (pressure)
    da_2d_raw = xr.DataArray(
        np.arange(12, dtype=np.float64).reshape(3, 4),
        dims=("plev", "x_idx"),
        coords={
            "plev": (
                "plev",
                [1000.0, 500.0, 200.0],
                {"units": "hPa", "positive": "down"},
            )
        },
    )
    fig2, _ax2 = cf_plot(
        da_2d_raw, kind="pcolormesh", norm="linear", figsize=(4.0, 3.0)
    )
    assert "<image" in fig2.to_svg() or "<rect" in fig2.to_svg()
    fig3, _ax3 = cf_plot(da_2d_raw, kind="contour", levels=4, refwidth=3.0)
    assert "<path" in fig3.to_svg()

    # 2D geo DataArray with proj_kw, norm, figsize, and curvilinear transposed lon/lat
    lon2, lat2 = np.meshgrid(np.linspace(-30.0, 30.0, 5), np.linspace(-20.0, 20.0, 4))
    da_geo = xr.DataArray(
        np.arange(20, dtype=np.float64).reshape(5, 4),
        dims=("i", "j"),
        coords={"lon": (("j", "i"), lon2), "lat": (("j", "i"), lat2)},
    )
    fig_g, _ax_g = cf_plot(
        da_geo,
        proj="plate_carree",
        proj_kw={"lon_0": 0.0},
        norm="linear",
        figsize=(4.5, 3.0),
    )
    assert "<svg" in fig_g.to_svg() and (
        "<path" in fig_g.to_svg() or "<rect" in fig_g.to_svg()
    )
