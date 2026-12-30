"""Regression tests for descending DiscreteNorm serialization, rendering, and colorbar parity."""

from __future__ import annotations

import io
import json
import re

import numpy as np
from PIL import Image
import plotato as plt
import pytest


def _render_rgb(fig: plt.Figure, dpi: int = 120) -> np.ndarray:
    """Render a figure to an RGB uint8 numpy array."""
    png_bytes = fig.to_png(dpi=dpi)
    with Image.open(io.BytesIO(png_bytes)) as img:
        return np.asarray(img.convert("RGB"), dtype=np.uint8)


def _sample_axes_rgb(
    fig: plt.Figure,
    rgb: np.ndarray,
    data_x: float,
    data_y: float,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> np.ndarray:
    """Sample median RGB in a 3x3 neighborhood at `(data_x, data_y)` inside axes 0."""
    layout = json.loads(fig.layout_json())
    fig_w = float(layout["figure_width_pt"])
    fig_h = float(layout["figure_height_pt"])
    ax_box = layout["axes"][0]["plot_box"]
    ax_x, ax_y, ax_w, ax_h = (
        float(ax_box["x"]),
        float(ax_box["y"]),
        float(ax_box["width"]),
        float(ax_box["height"]),
    )
    u = (data_x - xlim[0]) / (xlim[1] - xlim[0])
    v = (data_y - ylim[0]) / (ylim[1] - ylim[0])
    px_pt = ax_x + u * ax_w
    py_pt = ax_y + (1.0 - v) * ax_h
    h_px, w_px, _ = rgb.shape
    cx = int(round(px_pt / fig_w * w_px))
    cy = int(round(py_pt / fig_h * h_px))
    patch = rgb[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2, :]
    return np.median(patch.reshape(-1, 3), axis=0).astype(np.int64)


def _sample_colorbar_rgb(
    fig: plt.Figure,
    rgb: np.ndarray,
    frac_from_bottom: float,
) -> np.ndarray:
    """Sample median RGB along a vertical right-hand colorbar at `frac_from_bottom` in `[0, 1]`."""
    layout = json.loads(fig.layout_json())
    fig_w = float(layout["figure_width_pt"])
    fig_h = float(layout["figure_height_pt"])
    colorbars = layout["colorbars"]
    assert colorbars, f"expected colorbar entry in layout: {layout.keys()}"
    cb = colorbars[0]["bar_rect"]
    cx_pt = float(cb["x"]) + 0.5 * float(cb["width"])
    cy_pt = float(cb["y"]) + (1.0 - frac_from_bottom) * float(cb["height"])
    h_px, w_px, _ = rgb.shape
    cx = int(round(cx_pt / fig_w * w_px))
    cy = int(round(cy_pt / fig_h * h_px))
    patch = rgb[max(0, cy - 1) : cy + 2, max(0, cx - 1) : cx + 2, :]
    return np.median(patch.reshape(-1, 3), axis=0).astype(np.int64)


def _sample_callable_reference_rgbs(
    t_vals: np.ndarray, cmap: str = "RdBu_r", dpi: int = 150
) -> np.ndarray:
    """Render normalized scalar coordinates directly via continuous `imshow`."""
    n = int(t_vals.size)
    fig, ax = plt.subplots(figwidth=4.0, refaspect=1.0)
    ax.imshow(
        np.tile(t_vals.reshape(1, n), (n, 1)),
        cmap=cmap,
        discrete=False,
        vmin=0.0,
        vmax=1.0,
        extent=(0.0, float(n), 0.0, float(n)),
        origin="lower",
    )
    rgb = _render_rgb(fig, dpi=dpi)
    return np.stack(
        [
            _sample_axes_rgb(
                fig, rgb, i + 0.5, 0.5 * n, (0.0, float(n)), (0.0, float(n))
            )
            for i in range(n)
        ],
        axis=0,
    )


def _draw_2d_with_colorbar(
    kind: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    z_grid: np.ndarray,
    norm_obj: object,
    cb_owner: str,
    cmap: str = "RdBu_r",
) -> tuple[plt.Figure, object]:
    """Render a 2D field with `norm_obj` and attach a right-hand colorbar."""
    fig, ax = plt.subplots(figwidth=4.5, refaspect=1.0)
    if kind == "contourf":
        m = ax.contourf(x_grid, y_grid, z_grid, norm=norm_obj, cmap=cmap)
    elif kind == "pcolormesh":
        m = ax.pcolormesh(x_grid, y_grid, z_grid, norm=norm_obj, cmap=cmap)
    elif kind == "imshow":
        m = ax.imshow(
            z_grid,
            norm=norm_obj,
            cmap=cmap,
            extent=(
                float(x_grid.min()),
                float(x_grid.max()),
                float(y_grid.min()),
                float(y_grid.max()),
            ),
            origin="lower",
        )
    else:
        raise ValueError(f"unsupported kind: {kind}")

    if cb_owner == "fig":
        fig.colorbar(m, ax=ax, loc="r")
    else:
        ax.colorbar(m, loc="r")
    return fig, m


def test_descending_plain_discrete_norm_matches_callable_across_2d_and_colorbars() -> (
    None
):
    """Plain descending `DiscreteNorm(edges[::-1])` matches `m.norm(centers)` across 2D plots and colorbars."""
    xs = np.linspace(-1.0, 1.0, 121)
    x_grid, y_grid = np.meshgrid(xs, xs, indexing="xy")
    edges = np.linspace(-1.0, 1.0, 16)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = centers.size

    fig_asc, _ = _draw_2d_with_colorbar(
        "contourf", x_grid, y_grid, x_grid, plt.DiscreteNorm(edges), "fig"
    )
    rgb_asc = _render_rgb(fig_asc, dpi=150)

    for kind in ("contourf", "pcolormesh", "imshow"):
        for cb_owner in ("fig", "ax"):
            desc_norm = plt.DiscreteNorm(edges[::-1])
            fig, m = _draw_2d_with_colorbar(
                kind, x_grid, y_grid, x_grid, desc_norm, cb_owner
            )
            rgb = _render_rgb(fig, dpi=150)

            t_vals = np.asarray(m.norm(centers), dtype=np.float64)
            expected_rgbs = _sample_callable_reference_rgbs(t_vals)

            for i, center in enumerate(centers):
                frac = (i + 0.5) / n_bins
                field_rgb = _sample_axes_rgb(
                    fig, rgb, float(center), 0.0, (-1.0, 1.0), (-1.0, 1.0)
                )
                cb_rgb = _sample_colorbar_rgb(fig, rgb, frac)
                err_field = int(np.max(np.abs(field_rgb - expected_rgbs[i])))
                err_cb = int(np.max(np.abs(cb_rgb - expected_rgbs[i])))
                assert err_field <= 1, (
                    f"{kind}/{cb_owner} bin {i} field mismatch: got={field_rgb.tolist()} "
                    f"expected={expected_rgbs[i].tolist()}"
                )
                assert err_cb <= 1, (
                    f"{kind}/{cb_owner} bin {i} colorbar mismatch: got={cb_rgb.tolist()} "
                    f"expected={expected_rgbs[i].tolist()}"
                )

            if kind == "contourf" and cb_owner == "fig":
                left_asc = _sample_axes_rgb(
                    fig_asc, rgb_asc, float(centers[0]), 0.0, (-1.0, 1.0), (-1.0, 1.0)
                )
                left_desc = _sample_axes_rgb(
                    fig, rgb, float(centers[0]), 0.0, (-1.0, 1.0), (-1.0, 1.0)
                )
                assert int(np.max(np.abs(left_asc - left_desc))) > 100


@pytest.mark.parametrize("inner_cls", [plt.DivergingNorm, plt.TwoSlopeNorm])
@pytest.mark.parametrize("bounds", [(-0.5, 1.0), (-2.0, 2.0)])
def test_descending_discrete_norm_with_inner_norm_matches_callable(
    inner_cls: type[plt.DivergingNorm] | type[plt.TwoSlopeNorm],
    bounds: tuple[float, float],
) -> None:
    """Descending `DiscreteNorm(edges[::-1], norm=...)` matches `m.norm(centers)` for inner norms."""
    xs = np.linspace(-1.0, 1.0, 121)
    x_grid, y_grid = np.meshgrid(xs, xs, indexing="xy")
    z_grid = -0.5 + 1.5 * 0.5 * (x_grid + 1.0)
    edges = np.linspace(-0.5, 1.0, 16)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = centers.size
    lo_b, hi_b = bounds

    for kind in ("contourf", "pcolormesh", "imshow"):
        for cb_owner in ("fig", "ax"):
            inner = inner_cls(0.0, vmin=lo_b, vmax=hi_b)
            desc_norm = plt.DiscreteNorm(edges[::-1], norm=inner)
            fig, m = _draw_2d_with_colorbar(
                kind, x_grid, y_grid, z_grid, desc_norm, cb_owner
            )
            rgb = _render_rgb(fig, dpi=150)

            t_vals = np.asarray(m.norm(centers), dtype=np.float64)
            expected_rgbs = _sample_callable_reference_rgbs(t_vals)

            for i, center in enumerate(centers):
                x_pos = -1.0 + 2.0 * (float(center) + 0.5) / 1.5
                frac = (i + 0.5) / n_bins
                field_rgb = _sample_axes_rgb(
                    fig, rgb, x_pos, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                )
                cb_rgb = _sample_colorbar_rgb(fig, rgb, frac)
                err_field = int(np.max(np.abs(field_rgb - expected_rgbs[i])))
                err_cb = int(np.max(np.abs(cb_rgb - expected_rgbs[i])))
                assert err_field <= 1, (
                    f"{inner_cls.__name__} {bounds} {kind}/{cb_owner} bin {i} field mismatch: "
                    f"got={field_rgb.tolist()} expected={expected_rgbs[i].tolist()}"
                )
                assert err_cb <= 1, (
                    f"{inner_cls.__name__} {bounds} {kind}/{cb_owner} bin {i} cb mismatch: "
                    f"got={cb_rgb.tolist()} expected={expected_rgbs[i].tolist()}"
                )


def test_descending_uneven_discrete_norm_preserves_uniform_bin_midpoints() -> None:
    """Descending plain `DiscreteNorm` with uneven boundaries mirrors uniform bin midpoints."""
    xs = np.linspace(0.0, 10.0, 121)
    x_grid, y_grid = np.meshgrid(xs, xs, indexing="xy")
    edges = np.array([0.0, 0.5, 2.0, 10.0], dtype=np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    n_bins = centers.size

    for kind in ("contourf", "pcolormesh", "imshow"):
        desc_norm = plt.DiscreteNorm(edges[::-1])
        fig, m = _draw_2d_with_colorbar(kind, x_grid, y_grid, x_grid, desc_norm, "fig")
        rgb = _render_rgb(fig, dpi=150)

        t_vals = np.asarray(m.norm(centers), dtype=np.float64)
        np.testing.assert_allclose(
            t_vals, [5.0 / 6.0, 3.0 / 6.0, 1.0 / 6.0], atol=1e-12
        )
        expected_rgbs = _sample_callable_reference_rgbs(t_vals)

        for i, center in enumerate(centers):
            frac = (i + 0.5) / n_bins
            field_rgb = _sample_axes_rgb(
                fig, rgb, float(center), 5.0, (0.0, 10.0), (0.0, 10.0)
            )
            cb_rgb = _sample_colorbar_rgb(fig, rgb, frac)
            assert int(np.max(np.abs(field_rgb - expected_rgbs[i]))) <= 1
            assert int(np.max(np.abs(cb_rgb - expected_rgbs[i]))) <= 1


def test_descending_discrete_norm_vector_exports_reverse_swatch_order() -> None:
    """SVG, PDF, and Typst exports preserve descending DiscreteNorm colorbar swatch order."""
    xs = np.linspace(-1.0, 1.0, 61)
    x_grid, y_grid = np.meshgrid(xs, xs, indexing="xy")
    edges = np.linspace(-1.0, 1.0, 6)

    fig_asc, _ = _draw_2d_with_colorbar(
        "contourf", x_grid, y_grid, x_grid, plt.DiscreteNorm(edges), "fig"
    )
    fig_desc, _ = _draw_2d_with_colorbar(
        "contourf", x_grid, y_grid, x_grid, plt.DiscreteNorm(edges[::-1]), "fig"
    )

    svg_asc = fig_asc.to_svg()
    svg_desc = fig_desc.to_svg()
    stop_pat = re.compile(r'stop-color="([^"]+)"')
    asc_stops = stop_pat.findall(svg_asc)
    desc_stops = stop_pat.findall(svg_desc)
    assert len(asc_stops) == 10
    assert desc_stops == list(reversed(asc_stops))

    typ_asc = fig_asc.to_typst()
    typ_desc = fig_desc.to_typst()
    assert stop_pat.findall(typ_desc) == list(reversed(stop_pat.findall(typ_asc)))

    pdf_asc = fig_asc.to_pdf()
    pdf_desc = fig_desc.to_pdf()
    assert pdf_asc.startswith(b"%PDF") and pdf_desc.startswith(b"%PDF")
    assert pdf_asc != pdf_desc
