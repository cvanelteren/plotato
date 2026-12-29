"""Wave 2 behavioral coverage for tri/surface facecolors, broken-axis guides, data_raw, and grammar."""

from __future__ import annotations

import types
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato._data_raw import coerce_1d, raw_to_numpy_array
from plotato._grammar import grammar
from plotato.sci_proj import broken_axes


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


def test_tri_objects_surface_facecolors_and_swiss_hillshade() -> None:
    # Triangulation duck object with .x, .y, .triangles + data= dict + positional levels
    tri = types.SimpleNamespace(
        x=np.array([0.0, 1.0, 0.5, 1.5, 1.0]),
        y=np.array([0.0, 0.0, 1.0, 1.0, 2.0]),
        triangles=np.array([[0, 1, 2], [1, 3, 2], [2, 3, 4]]),
    )
    z_tri = np.array([0.0, 1.0, 0.5, 1.5, 2.0])

    fig, axs = plt.subplots(ncols=2, figsize=(7.0, 3.2))
    m_tc = axs[0].tricontourf(tri, z_tri, 5, cmap="viridis")
    assert m_tc is not None
    axs[1].tripcolor(
        "x",
        "y",
        "z",
        data={"x": tri.x, "y": tri.y, "z": z_tri},
        cmap="plasma",
    )
    with pytest.raises(TypeError, match="requires z values"):
        axs[0].tricontourf(tri)
    assert "<path" in fig.to_svg() or "<polygon" in fig.to_svg()

    # 3D plot_surface with (nrows-1, ncols-1, 3) quad facecolors, invalid shape, and shade="swiss"
    fig3, axs3 = plt.subplots(ncols=2, proj="3d", figsize=(7.0, 3.2))
    gx, gy = np.meshgrid(np.linspace(-2.0, 2.0, 6), np.linspace(-2.0, 2.0, 6))
    gz = np.exp(-0.5 * (gx**2 + gy**2))
    quad_fc = np.full((5, 5, 3), [0.2, 0.5, 0.9], dtype=np.float64)
    axs3[0].plot_surface(gx, gy, gz, facecolors=quad_fc)
    axs3[1].plot_surface(gx, gy, gz, shade="swiss")
    with pytest.raises(ValueError, match="incompatible"):
        axs3[0].plot_surface(gx, gy, gz, facecolors=np.zeros((2, 2, 3)))
    assert "<line" in fig3.to_svg() or "<path" in fig3.to_svg()


def test_broken_axis_guides_legend_colorbar_and_save(tmp_path: Path) -> None:
    # Standalone BrokenAxes: legend variants (loc str, handles+labels, handle list), colorbar, save
    bax = broken_axes(xlims=[(0.0, 5.0), (20.0, 25.0)], refwidth=4.0)
    h1 = bax.plot(
        [0.0, 4.0, 21.0, 24.0], [1.0, 3.0, 2.0, 4.0], color="#2563eb", label="Run A"
    )
    m = bax.scatter([1.0, 22.0], [2.0, 3.0], c=[0.2, 0.8], cmap="viridis")
    bax.legend("ul")
    bax.legend([h1], ["Custom Run"])
    bax.legend(h1)
    with pytest.raises(TypeError):
        bax.legend(1, 2, 3)  # type: ignore[arg-type]
    bax.colorbar(m, loc="r", label="Intensity")
    out_svg = tmp_path / "bax_guide.svg"
    bax.save(out_svg)
    assert out_svg.exists()
    svg_txt = out_svg.read_text(encoding="utf-8")
    assert "Intensity" in svg_txt and "Custom Run" in svg_txt

    # Embedded BrokenAxes: legend & colorbar routed to host axes
    fig_emb, axs_emb = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    bax_e = axs_emb[0].broken_axis(xlims=[(0.0, 3.0), (10.0, 13.0)])
    bax_e.plot(
        [0.0, 2.0, 11.0, 12.0], [0.5, 1.5, 1.0, 2.0], color="#dc2626", label="Emb"
    )
    m_e = bax_e.scatter([1.0, 11.5], [1.0, 1.5], c=[1.0, 2.0], cmap="plasma")
    bax_e.legend(loc="ur")
    bax_e.colorbar(m_e, loc="b")
    assert "Emb" in fig_emb.to_svg()


def test_data_raw_coercions_and_grammar_aes_chaining() -> None:
    # raw_to_numpy_array on MaskedArray (real + complex), .to_numpy fallback to .to_list, .values wrapper
    ma_real = np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False])
    out_r = raw_to_numpy_array(ma_real)
    assert np.isnan(out_r[1]) and out_r[0] == 1.0

    ma_cplx = np.ma.array([1.0 + 2j, 3.0 + 4j], mask=[False, True])
    out_c = raw_to_numpy_array(ma_cplx)
    assert np.isnan(out_c[1].real)

    class _FallbackToList:
        def to_numpy(self, *args, **kwargs):
            raise TypeError("cannot convert directly")

        def to_list(self):
            return [4.0, 5.0, 6.0]

    assert np.allclose(raw_to_numpy_array(_FallbackToList()), [4.0, 5.0, 6.0])

    class _ValuesObj:
        values = np.array([7.0, 8.0])

    assert np.allclose(raw_to_numpy_array(_ValuesObj()), [7.0, 8.0])

    # coerce_1d edge branches: allow_none_empty, None error, bool/string TypeError, allow_scalar
    assert coerce_1d(None, name="x", allow_none_empty=True).size == 0
    with pytest.raises(ValueError, match="must not be None"):
        coerce_1d(None, name="x")
    with pytest.raises(TypeError):
        coerce_1d("not-numeric", name="x")
    assert np.allclose(coerce_1d(5.5, name="x", allow_scalar=True), [5.5])

    # Grammar Plot.aes() covering x, y, color/hue, size, shape, group, ymin, ymax, label
    data = {
        "t": [0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        "val": [1.0, 2.5, 2.0, 1.5, 3.0, 2.8],
        "lo": [0.7, 2.1, 1.6, 1.2, 2.6, 2.4],
        "hi": [1.3, 2.9, 2.4, 1.8, 3.4, 3.2],
        "grp": ["A", "A", "A", "B", "B", "B"],
        "sz": [20.0, 35.0, 50.0, 25.0, 40.0, 55.0],
        "lbl": ["p0", "p1", "p2", "q0", "q1", "q2"],
    }
    p = (
        grammar(data)
        .aes(
            x="t",
            y="val",
            hue="grp",
            size="sz",
            shape="grp",
            group="grp",
            ymin="lo",
            ymax="hi",
            label="lbl",
        )
        .geom_line()
        .geom_point()
    )
    fig_g = p.build()
    svg_g = fig_g.to_svg()
    assert "<path" in svg_g and ("<circle" in svg_g or "<rect" in svg_g)
