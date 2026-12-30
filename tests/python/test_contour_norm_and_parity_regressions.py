"""Regression tests for 2D auto-diverging norms, scale-aware levels, per-level contour linewidths, clabel inline spacing, and mathtext Vert delimiters."""

from __future__ import annotations

import hashlib
import io
import json
import re
import warnings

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


def test_contourf_tiny_negative_roundoff_does_not_shift_diverging_cmap() -> None:
    """A single `-1e-12` roundoff entry must not shift non-negative `contourf` into the warm half of `RdBu_r`."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z_clean = 0.5 * (X + 1.0)
    Z_eps = Z_clean.copy()
    Z_eps[0, 0] = -1e-12
    levels = np.linspace(0.0, 1.0, 21)

    fig_clean, ax_clean = plt.subplots(figwidth=4, refaspect=1)
    cf_clean = ax_clean.contourf(X, Y, Z_clean, levels=levels, cmap="RdBu_r")
    fig_clean.colorbar(cf_clean, ax=ax_clean, loc="r")

    fig_eps, ax_eps = plt.subplots(figwidth=4, refaspect=1)
    cf_eps = ax_eps.contourf(X, Y, Z_eps, levels=levels, cmap="RdBu_r")
    fig_eps.colorbar(cf_eps, ax=ax_eps, loc="r")

    assert isinstance(cf_clean.norm, plt.DiscreteNorm)
    assert cf_clean.norm.norm is None
    assert isinstance(cf_eps.norm, plt.DiscreteNorm)
    assert cf_eps.norm.norm is None

    rgb_clean = _render_rgb(fig_clean)
    rgb_eps = _render_rgb(fig_eps)

    for x_pos in (-0.8, -0.75, 0.75, 0.8):
        c_cl = _sample_axes_rgb(
            fig_clean, rgb_clean, x_pos, 0.0, (-1.0, 1.0), (-1.0, 1.0)
        )
        c_ep = _sample_axes_rgb(fig_eps, rgb_eps, x_pos, 0.0, (-1.0, 1.0), (-1.0, 1.0))
        assert np.max(np.abs(c_ep - c_cl)) <= 2
        if x_pos < 0:
            assert c_ep[2] > c_ep[0] + 80
        else:
            assert c_ep[0] > c_ep[2] + 80

    c_low_eps = _sample_axes_rgb(fig_eps, rgb_eps, -0.75, 0.0, (-1.0, 1.0), (-1.0, 1.0))
    c_high_eps = _sample_axes_rgb(fig_eps, rgb_eps, 0.75, 0.0, (-1.0, 1.0), (-1.0, 1.0))
    assert (
        np.max(np.abs(c_low_eps - _sample_colorbar_rgb(fig_eps, rgb_eps, 0.125))) <= 2
    )
    assert (
        np.max(np.abs(c_high_eps - _sample_colorbar_rgb(fig_eps, rgb_eps, 0.875))) <= 2
    )

    plt.close(fig_clean)
    plt.close(fig_eps)


@pytest.mark.parametrize(
    ("scale", "offset", "noise", "levels_arg"),
    [
        (1.0, 0.0, -5e-10, None),
        (1.0, 0.0, -5e-10, 20),
        (0.005, 0.0, -1e-12, None),
        (0.005, 0.0, -1e-12, 20),
        (-1.0, 0.0, 5e-10, None),
        (-1.0, 0.0, 5e-10, 20),
    ],
)
def test_auto_levels_clamp_inferred_near_zero_roundoff_both_signs(
    scale: float, offset: float, noise: float, levels_arg: int | None
) -> None:
    """Inferred near-zero roundoff (< 1e-9 * span) is clamped before automatic level generation."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z_clean = offset + scale * 0.5 * (X + 1.0)
    Z_noisy = Z_clean.copy()
    Z_noisy[0, 0] = noise

    for method in ("contourf", "pcolormesh", "contour", "imshow"):
        kw: dict[str, object] = {"cmap": "RdBu_r"}
        if levels_arg is not None and method != "imshow":
            kw["levels"] = levels_arg

        f_clean, a_clean = plt.subplots(figwidth=4, refaspect=1)
        f_noisy, a_noisy = plt.subplots(figwidth=4, refaspect=1)
        if method == "imshow":
            m_clean = a_clean.imshow(Z_clean, extent=(-1, 1, -1, 1), **kw)  # type: ignore[arg-type]
            m_noisy = a_noisy.imshow(Z_noisy, extent=(-1, 1, -1, 1), **kw)  # type: ignore[arg-type]
        else:
            m_clean = getattr(a_clean, method)(X, Y, Z_clean, **kw)
            m_noisy = getattr(a_noisy, method)(X, Y, Z_noisy, **kw)

        assert not isinstance(m_noisy.norm, plt.DivergingNorm)
        assert getattr(m_noisy.norm, "norm", None) is None
        assert m_noisy.vmin == pytest.approx(m_clean.vmin)
        assert m_noisy.vmax == pytest.approx(m_clean.vmax)
        if scale > 0:
            assert m_noisy.vmin == pytest.approx(0.0)
        else:
            assert m_noisy.vmax == pytest.approx(0.0)

        if method in ("contourf", "pcolormesh", "imshow"):
            rgb_clean = _render_rgb(f_clean, dpi=120)
            rgb_noisy = _render_rgb(f_noisy, dpi=120)
            c_clean = _sample_axes_rgb(
                f_clean, rgb_clean, -0.75, 0.0, (-1.0, 1.0), (-1.0, 1.0)
            )
            c_noisy = _sample_axes_rgb(
                f_noisy, rgb_noisy, -0.75, 0.0, (-1.0, 1.0), (-1.0, 1.0)
            )
            assert np.max(np.abs(c_noisy - c_clean)) <= 2, (
                method,
                scale,
                noise,
                levels_arg,
                c_noisy,
                c_clean,
            )

        plt.close(f_clean)
        plt.close(f_noisy)


def test_tiny_and_huge_symmetric_fields_scale_aware_levels_and_colorbar_parity() -> (
    None
):
    """Fields at `1e-11` and `1e11` generate strictly monotonic auto levels and match 20/20 bands on colorbars."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")

    # (a) Automatic levels on tiny (1e-11) and huge (1e11) symmetric fields must never collapse
    for mag in (1e-11, 1e11):
        Z = X * mag
        for method in ("contourf", "pcolormesh"):
            fig, ax = plt.subplots(figwidth=4, refaspect=1)
            m = getattr(ax, method)(X, Y, Z, cmap="RdBu_r")
            fig.colorbar(m, ax=ax, loc="r")
            assert m.levels is not None and len(m.levels) >= 5
            assert all(m.levels[i] < m.levels[i + 1] for i in range(len(m.levels) - 1))
            assert isinstance(m.norm, plt.DiscreteNorm)
            assert isinstance(m.norm.norm, plt.DivergingNorm)
            png = fig.to_png(dpi=96)
            assert png[:8] == b"\x89PNG\r\n\x1a\n"
            plt.close(fig)

    # (b) Explicit 21 levels on [-1e-11, 1e-11] with DivergingNorm(0) match all 20/20 bands
    Z_tiny = X * 1e-11
    levels_tiny = np.linspace(-1e-11, 1e-11, 21)
    for method in ("contourf", "pcolormesh", "imshow"):
        for guide_api in ("figure", "axes"):
            fig, ax = plt.subplots(figwidth=4, refaspect=1)
            if method == "imshow":
                m = ax.imshow(
                    Z_tiny,
                    extent=(-1.0, 1.0, -1.0, 1.0),
                    levels=levels_tiny,
                    norm=plt.DivergingNorm(vcenter=0.0),
                    cmap="RdBu_r",
                )
            else:
                m = getattr(ax, method)(
                    X,
                    Y,
                    Z_tiny,
                    levels=levels_tiny,
                    norm=plt.DivergingNorm(vcenter=0.0),
                    cmap="RdBu_r",
                )
            if guide_api == "figure":
                fig.colorbar(m, ax=ax, loc="r")
            else:
                ax.colorbar(m, loc="r")

            rgb = _render_rgb(fig, dpi=180)
            for b in range(20):
                frac = (b + 0.5) / 20.0
                data_x = -1.0 + 2.0 * frac
                c_plot = _sample_axes_rgb(
                    fig, rgb, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                )
                c_bar = _sample_colorbar_rgb(fig, rgb, frac)
                assert np.max(np.abs(c_plot - c_bar)) <= 3, (
                    method,
                    guide_api,
                    b,
                    c_plot,
                    c_bar,
                )
            plt.close(fig)


def test_explicit_inner_norm_bounds_propagate_to_rendered_plot_and_colorbars() -> None:
    """Python `m.norm(centers)`, rendered `contourf`, and both colorbars agree within <= 1 RGB unit for DivergingNorm and TwoSlopeNorm."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z = -0.5 + 1.5 * 0.5 * (X + 1.0)
    levels = np.linspace(-0.5, 1.0, 16)
    centers = 0.5 * (levels[:-1] + levels[1:])

    for norm_cls in (plt.DivergingNorm, plt.TwoSlopeNorm):
        png_hashes: list[str] = []
        lumas: list[float] = []
        for lo, hi in [(-0.5, 1.0), (-2.0, 2.0), (-10.0, 10.0)]:
            for guide_api in ("figure", "axes"):
                fig, ax = plt.subplots(figwidth=4, refaspect=1)
                m = ax.contourf(
                    X,
                    Y,
                    Z,
                    levels=levels,
                    norm=norm_cls(0.0, vmin=lo, vmax=hi),
                    cmap="RdBu_r",
                )
                if guide_api == "figure":
                    fig.colorbar(m, ax=ax, loc="r")
                else:
                    ax.colorbar(m, loc="r")
                png = fig.to_png(dpi=180)
                rgb = np.asarray(
                    Image.open(io.BytesIO(png)).convert("RGB"), dtype=np.uint8
                )

                # Direct callable check via the same renderer (imshow with discrete=False on [0, 1])
                norm_vals = np.asarray(m.norm(centers), dtype=np.float64)
                inner_vals = np.asarray(m.norm.norm(centers), dtype=np.float64)
                assert np.allclose(norm_vals, inner_vals, atol=1e-12)

                fig_ref, ax_ref = plt.subplots(figwidth=4, refaspect=1)
                ax_ref.imshow(
                    np.tile(norm_vals, (15, 1)),
                    extent=(0.0, 15.0, 0.0, 15.0),
                    cmap="RdBu_r",
                    discrete=False,
                    vmin=0.0,
                    vmax=1.0,
                )
                rgb_ref = _render_rgb(fig_ref, dpi=180)

                for b in range(15):
                    frac = (b + 0.5) / 15.0
                    data_x = -1.0 + 2.0 * frac
                    c_plot = _sample_axes_rgb(
                        fig, rgb, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                    )
                    c_bar = _sample_colorbar_rgb(fig, rgb, frac)
                    c_ref = _sample_axes_rgb(
                        fig_ref, rgb_ref, b + 0.5, 7.5, (0.0, 15.0), (0.0, 15.0)
                    )
                    assert np.max(np.abs(c_plot - c_bar)) <= 1, (
                        norm_cls.__name__,
                        lo,
                        hi,
                        guide_api,
                        b,
                        c_plot,
                        c_bar,
                    )
                    assert np.max(np.abs(c_plot - c_ref)) <= 1, (
                        norm_cls.__name__,
                        lo,
                        hi,
                        guide_api,
                        b,
                        c_plot,
                        c_ref,
                    )

                if guide_api == "figure":
                    png_hashes.append(hashlib.sha256(png).hexdigest())
                    top_x = -1.0 + 2.0 * (14.5 / 15.0)
                    c_top = _sample_axes_rgb(
                        fig, rgb, top_x, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                    )
                    lumas.append(
                        0.2126 * float(c_top[0])
                        + 0.7152 * float(c_top[1])
                        + 0.0722 * float(c_top[2])
                    )
                plt.close(fig_ref)
                plt.close(fig)

        assert len(set(png_hashes)) == 3, (norm_cls.__name__, png_hashes)
        assert lumas[0] + 40.0 < lumas[1] and lumas[1] + 40.0 < lumas[2], (
            norm_cls.__name__,
            lumas,
        )

    # Direct keyword vmin=0, vmax=1 with raw -0.5 outlier stays linear on [0, 1]
    Z_out = 0.5 * (X + 1.0)
    Z_out[0, 0] = -0.5
    fig_kw, ax_kw = plt.subplots(figwidth=4, refaspect=1)
    m_kw = ax_kw.contourf(
        X, Y, Z_out, levels=np.linspace(0.0, 1.0, 11), vmin=0.0, vmax=1.0, cmap="RdBu_r"
    )
    assert isinstance(m_kw.norm, plt.DiscreteNorm)
    assert m_kw.norm.norm is None
    rgb_kw = _render_rgb(fig_kw)
    c_kw_low = _sample_axes_rgb(fig_kw, rgb_kw, -0.8, 0.0, (-1.0, 1.0), (-1.0, 1.0))
    assert c_kw_low[2] > c_kw_low[0] + 80
    plt.close(fig_kw)


def test_translation_invariance_large_offset_preserves_all_bands_across_backends() -> (
    None
):
    """Explicit 21 levels shifted by `base = 1e11` retain all 20 distinct bands across PNG, SVG, PDF, and Typst."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")

    for method in ("contourf", "pcolormesh", "imshow"):
        rgbs_by_base: dict[float, tuple[plt.Figure, np.ndarray]] = {}
        for base in (0.0, 1e11):
            levels = np.linspace(base - 0.5, base + 0.5, 21)
            Z = base + 0.5 * X
            for guide_api in ("figure", "axes"):
                fig, ax = plt.subplots(figwidth=4, refaspect=1)
                if method == "imshow":
                    m = ax.imshow(
                        Z,
                        extent=(-1.0, 1.0, -1.0, 1.0),
                        levels=levels,
                        norm=plt.DivergingNorm(base),
                        cmap="RdBu_r",
                    )
                else:
                    m = getattr(ax, method)(
                        X,
                        Y,
                        Z,
                        levels=levels,
                        norm=plt.DivergingNorm(base),
                        cmap="RdBu_r",
                    )
                if guide_api == "figure":
                    fig.colorbar(m, ax=ax, loc="r")
                else:
                    ax.colorbar(m, loc="r")

                rgb = _render_rgb(fig, dpi=180)
                band_colors: set[tuple[int, int, int]] = set()
                for b in range(20):
                    frac = (b + 0.5) / 20.0
                    data_x = -1.0 + 2.0 * frac
                    c_plot = _sample_axes_rgb(
                        fig, rgb, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                    )
                    c_bar = _sample_colorbar_rgb(fig, rgb, frac)
                    assert np.max(np.abs(c_plot - c_bar)) <= 2, (
                        method,
                        base,
                        guide_api,
                        b,
                        c_plot,
                        c_bar,
                    )
                    band_colors.add((int(c_bar[0]), int(c_bar[1]), int(c_bar[2])))
                assert len(band_colors) == 20, (
                    method,
                    base,
                    guide_api,
                    len(band_colors),
                )

                if guide_api == "figure":
                    rgbs_by_base[base] = (fig, rgb)
                    if method == "contourf" and base == 1e11:
                        svg = fig.to_svg()
                        assert svg.startswith("<svg")
                        # Colorbar linearGradient has 40 stops (2 per bin for 20 bands)
                        assert len(re.findall(r"<stop\s+", svg)) >= 40
                        pdf = fig.to_pdf()
                        assert pdf.startswith(b"%PDF-") and len(pdf) > 1000
                        typ = fig.to_typst()
                        assert len(re.findall(r"<stop\s+", typ)) >= 40
                else:
                    plt.close(fig)

        fig0, rgb0 = rgbs_by_base[0.0]
        fig1, rgb1 = rgbs_by_base[1e11]
        for b in range(20):
            frac = (b + 0.5) / 20.0
            data_x = -1.0 + 2.0 * frac
            c0 = _sample_axes_rgb(fig0, rgb0, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0))
            c1 = _sample_axes_rgb(fig1, rgb1, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0))
            assert np.max(np.abs(c0 - c1)) <= 2, (method, b, c0, c1)
        plt.close(fig0)
        plt.close(fig1)


def test_default_line_contours_use_resolved_bounds_not_raw_extrema() -> None:
    """Default `ax.contour(..., levels=None)` derives levels from resolved/clamped bounds, not raw noisy extrema."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")

    # (a) [-1, 0] + 5e-10 and [-0.005, 0] + 1e-12 must match clean controls identically in central plot
    for scale, noise in [(-1.0, 5e-10), (-0.005, 1e-12)]:
        Z_clean = scale * 0.5 * (X + 1.0)
        Z_noisy = Z_clean.copy()
        Z_noisy[0, 0] = noise

        f0, a0 = plt.subplots(figwidth=4, refaspect=1)
        m0 = a0.contour(X, Y, Z_clean, cmap="RdBu_r")
        f0.colorbar(m0, ax=a0, loc="r")

        f1, a1 = plt.subplots(figwidth=4, refaspect=1)
        m1 = a1.contour(X, Y, Z_noisy, cmap="RdBu_r")
        f1.colorbar(m1, ax=a1, loc="r")

        spec0 = json.loads(f0.to_json())["axes"][0]["series"][0]["Contour"]
        spec1 = json.loads(f1.to_json())["axes"][0]["series"][0]["Contour"]
        assert spec1["levels"] == pytest.approx(spec0["levels"])
        assert spec1["levels"][-1] == pytest.approx(0.0)

        rgb0 = _render_rgb(f0, dpi=180)
        rgb1 = _render_rgb(f1, dpi=180)
        h, w, _ = rgb0.shape
        # Central half avoids the single modified corner cell at (0, 0)
        mid0 = rgb0[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :]
        mid1 = rgb1[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :]
        assert np.array_equal(mid0, mid1), (
            scale,
            noise,
            int(np.sum(np.any(mid0 != mid1, axis=-1))),
        )

        plt.close(f0)
        plt.close(f1)

    # (b) Explicit vmin=0, vmax=1 with -0.5 outlier must not generate a -0.5 contour level
    Z_clean_pos = 0.5 * (X + 1.0)
    Z_out_pos = Z_clean_pos.copy()
    Z_out_pos[0, 0] = -0.5

    fc, ac = plt.subplots(figwidth=4, refaspect=1)
    mc = ac.contour(X, Y, Z_clean_pos, vmin=0.0, vmax=1.0, cmap="RdBu_r")
    fc.colorbar(mc, ax=ac, loc="r")

    fo, ao = plt.subplots(figwidth=4, refaspect=1)
    mo = ao.contour(X, Y, Z_out_pos, vmin=0.0, vmax=1.0, cmap="RdBu_r")
    fo.colorbar(mo, ax=ao, loc="r")

    levels_c = json.loads(fc.to_json())["axes"][0]["series"][0]["Contour"]["levels"]
    levels_o = json.loads(fo.to_json())["axes"][0]["series"][0]["Contour"]["levels"]
    assert levels_o == pytest.approx(levels_c)
    assert min(levels_o) >= 0.0

    rgb_c = _render_rgb(fc, dpi=180)
    rgb_o = _render_rgb(fo, dpi=180)
    h, w, _ = rgb_c.shape
    assert np.array_equal(
        rgb_c[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :],
        rgb_o[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, :],
    )

    plt.close(fc)
    plt.close(fo)


def test_descending_and_non_monotonic_explicit_levels_raise_value_error() -> None:
    """Descending or duplicate explicit `levels` raise ValueError consistently across 2D methods."""
    xs = np.linspace(-1.0, 1.0, 21)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z = -0.5 + 1.5 * 0.5 * (X + 1.0)

    for bad_levels in (np.linspace(1.0, -0.5, 16), [0.0, 0.5, 0.5, 1.0]):
        for method in ("contourf", "contour", "pcolormesh", "imshow"):
            fig, ax = plt.subplots()
            with pytest.raises(ValueError, match="strictly increasing"):
                if method == "imshow":
                    ax.imshow(Z, levels=bad_levels, cmap="RdBu_r")
                else:
                    getattr(ax, method)(X, Y, Z, levels=bad_levels, cmap="RdBu_r")
            plt.close(fig)


def test_continuous_contour_lines_preserve_continuous_norm_on_colorbars() -> None:
    """`ax.contour(..., discrete=False)` keeps a continuous colorbar matching stroke colors."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z = -0.5 + 1.5 * 0.5 * (X + 1.0)
    levels = np.linspace(-0.5, 1.0, 16)

    for guide_api in ("figure", "axes"):
        fig, ax = plt.subplots(figwidth=4, refaspect=1)
        cs = ax.contour(
            X,
            Y,
            Z,
            levels=levels,
            norm=plt.DivergingNorm(0.0),
            discrete=False,
            cmap="RdBu_r",
            linewidths=4.0,
        )
        if guide_api == "figure":
            fig.colorbar(cs, ax=ax, loc="r")
        else:
            ax.colorbar(cs, loc="r")

        spec = json.loads(fig.to_json())
        cb_guides = [g["Colorbar"] for g in spec["guides"] if "Colorbar" in g]
        assert cb_guides
        assert "Diverging" in cb_guides[0]["norm"], cb_guides[0]["norm"]
        assert "Discrete" not in cb_guides[0]["norm"]

        rgb = _render_rgb(fig, dpi=180)
        # Level 0.8 lies at frac = (0.8 - (-0.5)) / 1.5 = 1.3 / 1.5
        frac = (0.8 - (-0.5)) / 1.5
        data_x = -1.0 + 2.0 * frac
        c_line = _sample_axes_rgb(fig, rgb, data_x, 0.0, (-1.0, 1.0), (-1.0, 1.0))
        c_bar = _sample_colorbar_rgb(fig, rgb, frac)
        assert np.max(np.abs(c_line - c_bar)) <= 4, (guide_api, c_line, c_bar)
        plt.close(fig)


def test_contour_per_level_linewidths_sequence_cycling_and_validation() -> None:
    """`ax.contour` supports scalar and per-level sequence `linewidths` with cycling and strict real validation."""
    xs = np.linspace(-1.0, 1.0, 31)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    Z = 0.5 * (X + 1.0)
    levels = [0.1, 0.3, 0.5, 0.7, 0.9]

    fig, ax = plt.subplots(figwidth=4, refaspect=1)
    widths = [0.7, 0.7, 2.2, 0.7, 0.7]
    ax.contour(X, Y, Z, levels=levels, colors="#111827", linewidths=widths)
    spec = json.loads(fig.to_json())
    contour_spec = spec["axes"][0]["series"][0]["Contour"]
    assert contour_spec["linewidths"] == pytest.approx(widths)
    svg = fig.to_svg()
    assert 'stroke-width="0.70"' in svg
    assert 'stroke-width="2.20"' in svg
    png = fig.to_png(dpi=96)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    plt.close(fig)

    fig2, axs2 = plt.subplots(ncols=2, figwidth=6, refaspect=1, share=False)
    axs2[0].contour(X, Y, Z, levels=levels, colors="#1e293b", linewidths=(0.6, 2.4))
    axs2[1].contour(
        X,
        Y,
        Z,
        levels=levels,
        colors="#1e293b",
        linewidths=np.array([0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5]),
    )
    svg2 = fig2.to_svg()
    assert 'stroke-width="0.60"' in svg2
    assert 'stroke-width="2.40"' in svg2
    assert 'stroke-width="1.50"' in svg2
    assert 'stroke-width="2.50"' in svg2
    plt.close(fig2)

    fig3, ax3 = plt.subplots()
    with pytest.raises(ValueError, match="empty"):
        ax3.contour(X, Y, Z, levels=levels, linewidths=[])
    with pytest.raises(ValueError, match="positive"):
        ax3.contour(X, Y, Z, levels=levels, linewidths=[0.7, 0.0, 1.2])
    with pytest.raises(ValueError, match="positive"):
        ax3.contour(X, Y, Z, levels=levels, linewidths=[0.7, -1.0])
    with pytest.raises(ValueError, match="finite"):
        ax3.contour(X, Y, Z, levels=levels, linewidths=[0.7, float("nan")])
    with pytest.raises(ValueError, match="1D"):
        ax3.contour(X, Y, Z, levels=levels, linewidths=np.ones((2, 2)))
    with pytest.raises(TypeError):
        ax3.contour(X, Y, Z, levels=levels, linewidths=[True, 1.0])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        ax3.contour(X, Y, Z, levels=levels, linewidths="1.5")  # type: ignore[arg-type]

    # Complex scalars and sequences must raise TypeError with zero ComplexWarning
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for bad_complex in (
            2 + 1j,
            np.complex128(2 + 1j),
            [2 + 1j],
            [np.complex128(2 + 1j)],
            np.array([2 + 1j]),
        ):
            with pytest.raises(TypeError):
                ax3.contour(X, Y, Z, levels=levels, linewidths=bad_complex)  # type: ignore[arg-type]
    plt.close(fig3)


def test_clabel_inline_and_inline_spacing_control_rendered_clearance() -> None:
    """`ax.clabel` honors `inline=True`/`False` and scales halo clearance with `inline_spacing`."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")

    fig_tight, ax_tight = plt.subplots(figwidth=4, refaspect=1)
    cs_tight = ax_tight.contour(
        X, Y, Y, levels=[-0.45, 0.05, 0.55], colors="#cf2211", linewidths=2.0
    )
    ax_tight.clabel(
        cs_tight,
        inline=True,
        inline_spacing=1.0,
        fmt="%.2f",
        fontsize=14,
        colors="#111111",
    )

    fig_wide, ax_wide = plt.subplots(figwidth=4, refaspect=1)
    cs_wide = ax_wide.contour(
        X, Y, Y, levels=[-0.45, 0.05, 0.55], colors="#cf2211", linewidths=2.0
    )
    ax_wide.clabel(
        cs_wide,
        inline=True,
        inline_spacing=20.0,
        fmt="%.2f",
        fontsize=14,
        colors="#111111",
    )

    fig_off, ax_off = plt.subplots(figwidth=4, refaspect=1)
    cs_off = ax_off.contour(
        X, Y, Y, levels=[-0.45, 0.05, 0.55], colors="#cf2211", linewidths=2.0
    )
    ax_off.clabel(
        cs_off,
        inline=False,
        inline_spacing=5.0,
        fmt="%.2f",
        fontsize=14,
        colors="#111111",
    )

    ann_tight = json.loads(fig_tight.to_json())["axes"][0]["annotations"]
    ann_wide = json.loads(fig_wide.to_json())["axes"][0]["annotations"]
    ann_off = json.loads(fig_off.to_json())["axes"][0]["annotations"]
    assert len(ann_tight) >= 2 and len(ann_wide) >= 2 and len(ann_off) >= 2
    assert ann_wide[0]["border_width"] > ann_tight[0]["border_width"] > 0.0
    assert all((t.get("border_width") or 0.0) == 0.0 for t in ann_off)

    png_tight = fig_tight.to_png(dpi=144)
    png_wide = fig_wide.to_png(dpi=144)
    assert png_tight != png_wide
    rgb_tight = np.asarray(Image.open(io.BytesIO(png_tight)).convert("RGB"))
    rgb_wide = np.asarray(Image.open(io.BytesIO(png_wide)).convert("RGB"))
    # Larger inline_spacing clears more of the red contour line around the labels
    red_tight = int(
        np.sum(
            (rgb_tight[:, :, 0] > 180)
            & (rgb_tight[:, :, 1] < 80)
            & (rgb_tight[:, :, 2] < 80)
        )
    )
    red_wide = int(
        np.sum(
            (rgb_wide[:, :, 0] > 180)
            & (rgb_wide[:, :, 1] < 80)
            & (rgb_wide[:, :, 2] < 80)
        )
    )
    assert red_wide < red_tight, (red_wide, red_tight)

    with pytest.raises(ValueError, match="inline_spacing"):
        ax_off.clabel(cs_off, inline_spacing=-1.0)

    plt.close(fig_tight)
    plt.close(fig_wide)
    plt.close(fig_off)


def test_mathtext_vert_and_escaped_double_bar_render_double_bar() -> None:
    """Mathtext `\\Vert`, `\\lVert`, `\\rVert`, and `\\|` render `\\u2016` instead of literal `Vert`."""
    fig, ax = plt.subplots(figwidth=4, refaspect=1)
    ax.plot([0.0, 1.0], [0.0, 1.0])
    ax.format(
        xlabel=r"$\Vert x \Vert_2$",
        ylabel=r"$\|y\|_2$",
        title=r"$\lVert A x \rVert$",
    )
    svg = fig.to_svg()
    assert "‖" in svg
    assert not re.search(r"\bVert\b", svg), "literal 'Vert' leaked into SVG output"
    plt.close(fig)


def test_plain_discrete_norm_and_default_nonnegative_match_callable_reference() -> None:
    """Plain `DiscreteNorm(edges)` and default nonnegative plots match `m.norm(centers)` within <= 1 RGB unit."""
    xs = np.linspace(-1.0, 1.0, 51)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    cases = [
        (-0.5 + 1.5 * 0.5 * (X + 1.0), np.linspace(-0.5, 1.0, 16), True),
        (0.5 * (X + 1.0), np.linspace(0.0, 1.0, 16), False),
    ]
    for Z, edges, pass_explicit_norm in cases:
        centers = 0.5 * (edges[:-1] + edges[1:])
        for method in ("contourf", "pcolormesh", "imshow"):
            for guide_api in ("figure", "axes"):
                fig, ax = plt.subplots(figwidth=4, refaspect=1)
                kw: dict[str, object] = {"levels": edges, "cmap": "RdBu_r"}
                if pass_explicit_norm:
                    kw["norm"] = plt.DiscreteNorm(edges)
                if method == "imshow":
                    m = ax.imshow(Z, extent=(-1.0, 1.0, -1.0, 1.0), **kw)  # type: ignore[arg-type]
                else:
                    m = getattr(ax, method)(X, Y, Z, **kw)
                if guide_api == "figure":
                    fig.colorbar(m, ax=ax, loc="r")
                else:
                    ax.colorbar(m, loc="r")

                rgb = _render_rgb(fig, dpi=180)
                norm_vals = np.asarray(m.norm(centers), dtype=np.float64)
                assert np.allclose(norm_vals, (np.arange(15) + 0.5) / 15.0)

                g, ref = plt.subplots(figwidth=4, refaspect=1)
                ref.imshow(
                    np.tile(norm_vals, (15, 1)),
                    extent=(0.0, 15.0, 0.0, 15.0),
                    cmap="RdBu_r",
                    discrete=False,
                    vmin=0.0,
                    vmax=1.0,
                )
                rgb_ref = _render_rgb(g, dpi=180)

                for b in range(15):
                    frac = (b + 0.5) / 15.0
                    c_plot = _sample_axes_rgb(
                        fig, rgb, -1.0 + 2.0 * frac, 0.0, (-1.0, 1.0), (-1.0, 1.0)
                    )
                    c_bar = _sample_colorbar_rgb(fig, rgb, frac)
                    c_ref = _sample_axes_rgb(
                        g, rgb_ref, b + 0.5, 7.5, (0.0, 15.0), (0.0, 15.0)
                    )
                    assert np.max(np.abs(c_plot - c_bar)) <= 1, (method, guide_api, b)
                    assert np.max(np.abs(c_plot - c_ref)) <= 1, (method, guide_api, b)
                plt.close(g)
                plt.close(fig)
