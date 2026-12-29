"""Wave 2 behavioral coverage for figure lifecycle/export, geo_raster/contour, patch curves, and codemode exec."""

from __future__ import annotations

import re
import types
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

import plotato as plt
from plotato._codemode_exec import (
    _apply_rust_patch,
    _execute_plot,
    _validate_output_path,
)
from plotato._patches_curves import (
    _ellipse_points,
    _fancy_bbox_vertices,
    _parse_arrowstyle_tail_width,
    _parse_style_spec,
    _wedge_vertices,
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


def test_figure_delaxes_render_to_tiff_embed_html_and_geo_raster() -> None:
    fig, axs = plt.subplots(ncols=2, figsize=(6.0, 3.0), dpi=72)
    axs[0].plot([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], color="#2563eb")
    axs[1].plot([0.0, 1.0, 2.0], [1.0, 0.5, 2.0], color="#dc2626")

    # delaxes removes one axes cleanly
    removed_ax = axs[1]
    fig.delaxes(removed_ax)
    assert removed_ax not in fig.axes
    assert len(fig.axes) == 1

    # render() across formats + to_tiff() + to_embed_html()
    svg_out = fig.render("svg")
    assert isinstance(svg_out, str) and "<svg" in svg_out and "#2563eb" in svg_out
    png_bytes = fig.render("cpu", dpi=72)
    assert isinstance(png_bytes, bytes) and png_bytes.startswith(b"\x89PNG")
    tiff_bytes = fig.to_tiff(dpi=72)
    assert tiff_bytes[:2] in (b"II", b"MM") and len(tiff_bytes) > 100
    html_embed = fig.to_embed_html()
    assert 'class="plotato-embed"' in html_embed
    assert "data-plotato-uid=" in html_embed
    assert re.search(r"<path\b[^>]*#2563eb", html_embed) is not None
    assert "#dc2626" not in html_embed

    # geo_raster + geo_contourf + coastlines on geo projection
    fig_g, ax_g = plt.subplots(proj="plate_carree", figsize=(4.5, 2.8))
    lon = np.linspace(-60.0, 60.0, 12)
    lat = np.linspace(-30.0, 30.0, 8)
    z = np.sin(np.deg2rad(lon))[None, :] * np.cos(np.deg2rad(lat))[:, None]
    ax_g.geo_raster(z, extent=(-60.0, 60.0, -30.0, 30.0), cmap="viridis", alpha=0.8)
    ax_g.coastlines(color="#0f172a", linewidth=0.7)
    da_g = types.SimpleNamespace(
        values=z,
        dims=("lat", "lon"),
        coords={
            "lat": types.SimpleNamespace(values=lat, attrs={"units": "degrees_north"}),
            "lon": types.SimpleNamespace(values=lon, attrs={"units": "degrees_east"}),
        },
        attrs={"long_name": "Field", "units": "K"},
    )
    ax_g.geo_contour(da_g, levels=5, colors="#1e293b")
    svg_g = fig_g.to_svg()
    assert "<image" in svg_g and "<path" in svg_g


def test_patch_curves_geometry_and_codemode_exec(tmp_path: Path) -> None:
    # _ellipse_points (full closed, arc, rotated, polar_angles)
    pts_full = _ellipse_points(1.0, 2.0, 4.0, 2.0, angle=30.0, closed_full=True)
    assert len(pts_full) >= 32
    pts_arc = _ellipse_points(
        0.0, 0.0, 2.0, 4.0, theta1=0.0, theta2=180.0, polar_angles=True
    )
    assert len(pts_arc) >= 10

    # _wedge_vertices (full sector and annular ring with width)
    w_full = _wedge_vertices(0.0, 0.0, 2.0, 0.0, 90.0)
    w_ring = _wedge_vertices(0.0, 0.0, 2.0, 0.0, 120.0, width=0.6)
    assert len(w_full) >= 10 and len(w_ring) > len(w_full)

    # _fancy_bbox_vertices across box styles
    for style in (
        "square,pad=0.2",
        "round,pad=0.2,rounding_size=0.1",
        "round4,pad=0.2",
        "larrow,pad=0.2",
        "rarrow,pad=0.2",
        "darrow,pad=0.2",
        "sawtooth,pad=0.2",
        "roundtooth,pad=0.2",
        "circle,pad=0.2",
    ):
        verts = _fancy_bbox_vertices(0.0, 0.0, 4.0, 2.0, style)
        assert len(verts) >= 4

    name, params = _parse_style_spec("round,pad=0.3,rounding_size=0.15")
    assert name == "round" and params["pad"] == pytest.approx(0.3)
    assert _parse_arrowstyle_tail_width("simple,tail_width=0.6") == pytest.approx(0.6)
    assert _parse_arrowstyle_tail_width("->") is None

    # Codemode execution, patching, and output path validation
    ok_path = _validate_output_path(
        str(tmp_path / "out.svg"), allowed_output_dir=tmp_path
    )
    assert ok_path == (tmp_path / "out.svg").resolve()
    with pytest.raises(PermissionError, match="disabled"):
        _validate_output_path(str(tmp_path / "out.svg"), allow_file_write=False)
    with pytest.raises(ValueError, match="non-empty"):
        _validate_output_path("   ")
    with pytest.raises(IsADirectoryError):
        _validate_output_path(str(tmp_path))
    with pytest.raises(PermissionError, match="escapes"):
        _validate_output_path(
            str(tmp_path.parent / "escape.svg"), allowed_output_dir=tmp_path
        )

    res, cached = _execute_plot(
        "fig, ax = plt.subplots(figsize=(3.0, 2.0))\n"
        "ax.plot([0, 1, 2], [1, 3, 2], color='#2563eb')\n"
        "ax.set_title('Codemode Exec')\n",
        output_format="svg",
        output_path=str(tmp_path / "cm_out.svg"),
        allowed_output_dir=tmp_path,
        include_spec=True,
        include_qa=True,
    )
    assert res["ok"] is True and cached is not None
    assert (tmp_path / "cm_out.svg").exists()
    assert "Codemode Exec" in (tmp_path / "cm_out.svg").read_text(encoding="utf-8")

    # _apply_rust_patch updates spec title cleanly
    fig_p, ax_p = plt.subplots(figsize=(3.0, 2.0))
    ax_p.plot([0.0, 1.0], [0.0, 1.0])
    spec_json = fig_p.to_json()
    patched, n_ops = _apply_rust_patch(
        spec_json, [{"op": "replace", "path": "/suptitle", "value": "Patched Title"}]
    )
    assert n_ops >= 1 and "Patched Title" in patched
