"""Regression and security hardening tests for SVG and RGB/RGBA image primitives."""

from __future__ import annotations

import io
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import plotato as plt

try:
    import fitz as _fitz
except ImportError:
    _fitz = None

_HAS_RESVG = shutil.which("resvg") is not None


def _canvas() -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(refwidth=2)
    ax.set_axis_off()
    return fig, ax


def _pixels_png(fig: plt.Figure, backend: str = "cpu") -> np.ndarray:
    data = fig.to_png(dpi=72, backend=backend)
    return np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))


def _pixels_pdf(fig: plt.Figure) -> np.ndarray | None:
    if _fitz is None:
        return None
    doc = _fitz.open(stream=fig.to_pdf(), filetype="pdf")
    try:
        pix = doc[0].get_pixmap(dpi=72, alpha=False)
        return (
            np.frombuffer(pix.samples, dtype=np.uint8)
            .reshape(pix.height, pix.width, 3)
            .copy()
        )
    finally:
        doc.close()


def _pixels_svg(fig: plt.Figure, tmp_path: Path) -> np.ndarray | None:
    if not _HAS_RESVG:
        return None
    sp = tmp_path / "out.svg"
    pp = tmp_path / "out.png"
    sp.write_text(fig.to_svg(), encoding="utf-8")
    subprocess.run(["resvg", "--dpi", "72", str(sp), str(pp)], check=True)
    return np.asarray(Image.open(pp).convert("RGB"))


def _all_renders(fig: plt.Figure, tmp_path: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {
        "cpu": _pixels_png(fig, "cpu"),
        "wgpu": _pixels_png(fig, "wgpu"),
    }
    pdf = _pixels_pdf(fig)
    if pdf is not None:
        out["pdf"] = pdf
    svg = _pixels_svg(fig, tmp_path)
    if svg is not None:
        out["svg"] = svg
    return out


def _center(arr: np.ndarray) -> tuple[int, int, int]:
    px = arr[arr.shape[0] // 2, arr.shape[1] // 2]
    return int(px[0]), int(px[1]), int(px[2])


def _close_rgb(
    actual: tuple[int, int, int], expected: tuple[int, int, int], tol: int = 3
) -> bool:
    return all(abs(a - e) <= tol for a, e in zip(actual, expected, strict=True))


def test_b1_log_and_symlog_axes_register_raster_pixels_to_data(tmp_path: Path) -> None:
    quad = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
        dtype=np.uint8,
    )
    black = np.zeros((1, 1, 3), dtype=np.uint8)

    fig, ax = _canvas()
    ax.imshow(quad, extent=(1, 101, 1, 101), interpolation="nearest")
    ax.format(xlim=(1, 101), ylim=(1, 101), xscale="log", yscale="log")
    ax.add_image(black, xy=(51, 51), size=5, transform=ax.transData, zorder=5)

    for backend, arr in _all_renders(fig, tmp_path).items():
        ys, xs = np.where(
            (arr[:, :, 0] < 30) & (arr[:, :, 1] < 30) & (arr[:, :, 2] < 30)
        )
        assert len(xs) > 0, f"{backend}: marker at (51, 51) missing"
        cy, cx = int(np.mean(ys)), int(np.mean(xs))
        assert _close_rgb(tuple(map(int, arr[cy - 8, cx - 8])), (255, 0, 0)), backend
        assert _close_rgb(tuple(map(int, arr[cy - 8, cx + 8])), (0, 255, 0)), backend
        assert _close_rgb(tuple(map(int, arr[cy + 8, cx - 8])), (0, 0, 255)), backend
        assert _close_rgb(tuple(map(int, arr[cy + 8, cx + 8])), (255, 255, 0)), backend

    # Log-X + linear-Y: upper row extends past x=110 on left of x=51
    fig2, ax2 = _canvas()
    ax2.imshow(quad, extent=(1, 101, 1, 101), interpolation="nearest")
    ax2.format(xlim=(1, 101), ylim=(1, 101), xscale="log")
    for backend, arr in _all_renders(fig2, tmp_path).items():
        assert _close_rgb(tuple(map(int, arr[40, 110])), (255, 0, 0)), backend
        assert _close_rgb(tuple(map(int, arr[40, 136])), (0, 255, 0)), backend

    # Symlog axes with negative-to-positive extent
    fig3, ax3 = _canvas()
    ax3.imshow(quad, extent=(-100, 100, -100, 100), interpolation="nearest")
    ax3.format(xlim=(-100, 100), ylim=(-100, 100), xscale="symlog", yscale="symlog")
    for backend, arr in _all_renders(fig3, tmp_path).items():
        cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
        assert _close_rgb(tuple(map(int, arr[cy - 20, cx - 20])), (255, 0, 0)), backend
        assert _close_rgb(tuple(map(int, arr[cy - 20, cx + 20])), (0, 255, 0)), backend
        assert _close_rgb(tuple(map(int, arr[cy + 20, cx - 20])), (0, 0, 255)), backend
        assert _close_rgb(tuple(map(int, arr[cy + 20, cx + 20])), (255, 255, 0)), (
            backend
        )


def test_b2_twin_axis_media_renders_for_both_clip_states(tmp_path: Path) -> None:
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    for clip in (True, False):
        fig, ax = _canvas()
        twin = ax.twinx()
        twin.add_image(
            red, xy=(0.5, 0.5), size=30, transform=twin.transAxes, clip_on=clip
        )
        twin.add_icon(
            "sun", xy=(0.22, 0.25), size=25, transform=twin.transAxes, clip_on=clip
        )
        svg = fig.to_svg()
        assert svg.count("<image ") == 1
        assert svg.count("<path ") >= 2
        for backend, arr in _all_renders(fig, tmp_path).items():
            assert _close_rgb(_center(arr), (255, 0, 0)), (clip, backend)

    # Verify clip_on=False on twin actually draws outside plot_box
    fig_out, ax_out = plt.subplots(refwidth=2)
    twin_out = ax_out.twinx()
    twin_out.add_image(
        red, xy=(0.0, 0.5), size=30, transform=twin_out.transAxes, clip_on=False
    )
    for backend, arr in _all_renders(fig_out, tmp_path).items():
        red_xs = np.where(
            (arr[:, :, 0] > 200) & (arr[:, :, 1] < 50) & (arr[:, :, 2] < 50)
        )[1]
        assert int(red_xs.max() - red_xs.min() + 1) >= 28, backend


def test_m1_unclipped_layer_honors_zorder_relative_to_clipped_layers(
    tmp_path: Path,
) -> None:
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    blue = red[..., ::-1]
    for clip in (True, False):
        fig, ax = _canvas()
        ax.add_image(
            red, xy=(0.5, 0.5), size=60, transform=ax.transAxes, zorder=1, clip_on=clip
        )
        ax.add_image(blue, xy=(0.5, 0.5), size=40, transform=ax.transAxes, zorder=10)
        for backend, arr in _all_renders(fig, tmp_path).items():
            assert _close_rgb(_center(arr), (0, 0, 255)), (clip, backend)


def test_m2_rotated_svg_extent_matches_rotated_image_extent(tmp_path: Path) -> None:
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    box = '<svg viewBox="0 0 2 1"><rect width="2" height="1" fill="red"/></svg>'
    dims_by_fn: dict[str, dict[str, tuple[int, int]]] = {}
    for fn, obj in (("add_svg", box), ("add_image", red)):
        fig, ax = _canvas()
        getattr(ax, fn)(
            obj,
            extent=(0.2, 0.8, 0.4, 0.6),
            transform=ax.transAxes,
            rotation=90,
            clip_on=False,
        )
        dims_by_fn[fn] = {}
        for backend, arr in _all_renders(fig, tmp_path).items():
            y, x = np.where(arr.min(axis=2) < 230)
            w_px, h_px = int(np.ptp(x) + 1), int(np.ptp(y) + 1)
            dims_by_fn[fn][backend] = (w_px, h_px)
            assert abs(w_px - 29) <= 2 and abs(h_px - 87) <= 2, (
                fn,
                backend,
                w_px,
                h_px,
            )
    assert dims_by_fn["add_svg"] == dims_by_fn["add_image"]


def test_m3_wgpu_and_all_backends_honor_evenodd_and_nonzero_fill_rules(
    tmp_path: Path,
) -> None:
    for rule, expected in (("evenodd", (255, 255, 255)), ("nonzero", (255, 0, 0))):
        fig, ax = _canvas()
        ring = (
            f'<svg viewBox="0 0 10 10"><path fill="red" fill-rule="{rule}" '
            'd="M0 0H10V10H0Z M2 2H8V8H2Z"/></svg>'
        )
        ax.add_svg(ring, xy=(0.5, 0.5), size=80, transform=ax.transAxes)
        for backend, arr in _all_renders(fig, tmp_path).items():
            assert _close_rgb(_center(arr), expected), (rule, backend, _center(arr))


def test_m4_bilinear_transparent_edge_has_zero_color_leak_and_keeps_partial_alpha(
    tmp_path: Path,
) -> None:
    edge = np.array([[[255, 0, 0, 255], [0, 0, 255, 0]]] * 2, dtype=np.uint8)
    fig, ax = _canvas()
    ax.imshow(edge, interpolation="bilinear")
    for backend, arr in _all_renders(fig, tmp_path).items():
        c = _center(arr)
        assert _close_rgb(c, (255, 128, 128), tol=4), (backend, c)
        assert abs(c[1] - c[2]) <= 2, f"{backend}: blue channel leaked into {c}"

    # Verify constant partial alpha remains exact across global alpha 0, 0.5, 1
    expected_map = {0.0: (255, 255, 255), 0.5: (241, 204, 216), 1.0: (227, 152, 177)}
    px = np.array([[[200, 50, 100, 128]]], dtype=np.uint8)
    for ga, exp in expected_map.items():
        fig_a, ax_a = _canvas()
        ax_a.imshow(px, alpha=ga, interpolation="bilinear")
        for backend, arr in _all_renders(fig_a, tmp_path).items():
            assert _close_rgb(_center(arr), exp, tol=3), (ga, backend, _center(arr))


def test_m5_inset_resvg_fallback_preserves_nearest_neighbor_pixels() -> None:
    quad = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
        dtype=np.uint8,
    )
    fig, ax = _canvas()
    ax.imshow(quad, interpolation="nearest")
    before = tuple(map(int, _pixels_png(fig, "cpu")[45, 64]))
    ax.inset_axes([0.8, 0.8, 0.1, 0.1]).set_axis_off()
    after = tuple(map(int, _pixels_png(fig, "cpu")[45, 64]))
    assert before == (255, 0, 0)
    assert after == (255, 0, 0)


def test_m6_isolated_group_opacity_and_placement_alpha_avoid_overlap_darkening(
    tmp_path: Path,
) -> None:
    g_group_op = (
        '<svg viewBox="0 0 10 5"><g opacity="0.5" fill="red">'
        '<rect width="7" height="5"/><rect x="3" width="7" height="5"/>'
        "</g></svg>"
    )
    g_opaque = (
        '<svg viewBox="0 0 10 5"><g fill="red">'
        '<rect width="7" height="5"/><rect x="3" width="7" height="5"/>'
        "</g></svg>"
    )
    for markup, alpha in ((g_group_op, 1.0), (g_opaque, 0.5)):
        fig, ax = _canvas()
        ax.add_svg(markup, xy=(0.5, 0.5), size=100, alpha=alpha, transform=ax.transAxes)
        for backend, arr in _all_renders(fig, tmp_path).items():
            left = tuple(map(int, arr[76, 41]))
            mid = _center(arr)
            assert _close_rgb(left, (255, 128, 128), tol=4), (backend, left)
            assert _close_rgb(mid, (255, 128, 128), tol=4), (backend, mid)
            assert _close_rgb(left, mid, tol=2), (backend, left, mid)


def test_m1_minor_invalid_origin_raises_value_error() -> None:
    quad = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
        dtype=np.uint8,
    )
    for fn_name in ("imshow", "add_image"):
        _, ax = _canvas()
        with pytest.raises(ValueError, match="origin"):
            getattr(ax, fn_name)(quad, origin="junk")


def test_m2_minor_zero_size_viewbox_renders_nothing(tmp_path: Path) -> None:
    fig, ax = _canvas()
    ax.add_svg(
        '<svg viewBox="0 0 0 0"><rect width="2" height="1" fill="red"/></svg>',
        xy=(0.5, 0.5),
        size=50,
        transform=ax.transAxes,
    )
    for backend, arr in _all_renders(fig, tmp_path).items():
        assert _center(arr) == (255, 255, 255), backend


def test_security_sanitization_and_icon_traversal_and_symlink_escape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Malicious SVG elements and attributes must be stripped without leaking into output
    sanitized_cases = [
        '<svg viewBox="0 0 10 10"><script>alert(1)</script><rect width="10" height="10" fill="red"/></svg>',
        '<svg viewBox="0 0 10 10" onload="alert(1)"><rect width="10" height="10" fill="red" onclick="evil()"/></svg>',
        '<svg viewBox="0 0 10 10"><foreignObject width="10" height="10"><body/></foreignObject><rect width="10" height="10" fill="red"/></svg>',
        '<svg viewBox="0 0 10 10"><image href="https://example.invalid/x.png" width="10" height="10"/></svg>',
        '<svg viewBox="0 0 10 10"><image href="file:///etc/passwd" width="10" height="10"/></svg>',
        '<svg viewBox="0 0 10 10"><use href="file:///etc/passwd#x"/></svg>',
        '<svg viewBox="0 0 10 10"><rect width="10" height="10" style="fill:url(https://example.invalid/a.svg#g)"/></svg>',
    ]
    forbidden_tokens = (
        "<script",
        "onload=",
        "onclick=",
        "foreignobject",
        "example.invalid",
        "/etc/passwd",
        "file://",
    )
    for markup in sanitized_cases:
        fig, ax = _canvas()
        ax.add_svg(markup, xy=(0.5, 0.5), size=20, transform=ax.transAxes)
        svg_out = fig.to_svg().lower()
        for tok in forbidden_tokens:
            assert tok not in svg_out

    # 2. XXE / billion-laughs DOCTYPE/ENTITY and excessive nesting must be rejected
    xxe = (
        '<?xml version="1.0"?>'
        '<!DOCTYPE lolz [<!ENTITY lol "lol"><!ENTITY lol2 "&lol;&lol;">]>'
        '<svg viewBox="0 0 10 10"><rect width="10" height="10" fill="red"/></svg>'
    )
    _, ax_xxe = _canvas()
    with pytest.raises(Exception, match="DTD/DOCTYPE/ENTITY"):
        ax_xxe.add_svg(xxe, xy=(0.5, 0.5), size=20, transform=ax_xxe.transAxes)

    deep = (
        '<svg viewBox="0 0 10 10">'
        + "<g>" * 80
        + '<rect width="10" height="10" fill="red"/>'
        + "</g>" * 80
        + "</svg>"
    )
    _, ax_deep = _canvas()
    with pytest.raises(Exception, match="nesting depth"):
        ax_deep.add_svg(deep, xy=(0.5, 0.5), size=20, transform=ax_deep.transAxes)

    # 3. Path traversal in icon names must be rejected
    for bad_name in ("../secret", "a/b", "a\\b", ".hidden"):
        with pytest.raises(ValueError):
            plt.get_icon_svg(bad_name)

    # 4. Symlink escaping PLOTATO_ICON_DIR must be ignored
    outside_svg = tmp_path / "outside.svg"
    outside_svg.write_text(
        '<svg viewBox="0 0 10 10"><rect width="10" height="10" fill="red"/></svg>',
        encoding="utf-8",
    )
    icon_dir = tmp_path / "icons"
    icon_dir.mkdir()
    (icon_dir / "escaped.svg").symlink_to(outside_svg)
    (icon_dir / "safe_local.svg").write_text(
        '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4" fill="blue"/></svg>',
        encoding="utf-8",
    )
    monkeypatch.setenv("PLOTATO_ICON_DIR", str(icon_dir))
    names = plt.list_icons()
    assert "safe_local" in names
    assert "escaped" not in names
    with pytest.raises(KeyError):
        plt.get_icon_svg("escaped")


def test_b1a_large_nonlinear_images_and_subprocess_pdf_export(tmp_path: Path) -> None:
    for shape in ((2, 1023, 3), (2, 1024, 3), (2, 1025, 3), (1025, 2, 3)):
        for interp in ("nearest", "bilinear"):
            fig, ax = _canvas()
            ax.imshow(
                np.full(shape, [255, 0, 0], dtype=np.uint8),
                extent=(1, 101, 1, 101),
                interpolation=interp,
            )
            ax.format(xscale="log", xlim=(1, 101), ylim=(1, 101))
            for backend, arr in _all_renders(fig, tmp_path).items():
                assert _close_rgb(_center(arr), (255, 0, 0)), (shape, interp, backend)

    # Subprocess PDF export ensures any future panic/abort surfaces as a test failure
    script = (
        "import numpy as np, plotato as plt\n"
        "for shp in ((2, 1025, 3), (1025, 2, 3)):\n"
        "  for interp in ('nearest', 'bilinear'):\n"
        "    f, a = plt.subplots(refwidth=2); a.set_axis_off()\n"
        "    a.imshow(np.full(shp, [255, 0, 0], np.uint8), extent=(1, 101, 1, 101), interpolation=interp)\n"
        "    a.format(xscale='log', xlim=(1, 101), ylim=(1, 101))\n"
        "    pdf = f.to_pdf()\n"
        "    assert pdf.startswith(b'%PDF-')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, f"subprocess PDF failed: {proc.stderr}"


def test_b1b_nonpositive_log_extent_preserves_visible_data(tmp_path: Path) -> None:
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    quad = np.array(
        [[[255, 0, 0], [0, 255, 0]], [[0, 0, 255], [255, 255, 0]]],
        dtype=np.uint8,
    )
    for lo in (-10, 0, 0.1):
        for api in ("imshow", "add_image"):
            fig, ax = _canvas()
            if api == "imshow":
                ax.imshow(red, extent=(lo, 101, 1, 101))
            else:
                ax.add_image(red, extent=(lo, 101, 1, 101), transform=ax.transData)
            ax.format(xscale="log", xlim=(1, 101), ylim=(1, 101))
            for backend, arr in _all_renders(fig, tmp_path).items():
                assert _close_rgb(_center(arr), (255, 0, 0)), (lo, api, backend)

        fig_y, ax_y = _canvas()
        ax_y.imshow(red, extent=(1, 101, lo, 101))
        ax_y.format(yscale="log", xlim=(1, 101), ylim=(1, 101))
        for backend, arr in _all_renders(fig_y, tmp_path).items():
            assert _close_rgb(_center(arr), (255, 0, 0)), ("y", lo, backend)

    # 2x2 quad with (-10, 101) preserves exact full-extent UV split at x=45.5
    for interp in ("nearest", "bilinear"):
        fig_q, ax_q = _canvas()
        ax_q.imshow(quad, extent=(-10, 101, 1, 101), interpolation=interp)
        ax_q.format(xscale="log", xlim=(1, 101), ylim=(1, 101))
        for backend, arr in _all_renders(fig_q, tmp_path).items():
            assert _close_rgb(tuple(map(int, arr[35, 90])), (255, 0, 0)), (
                interp,
                backend,
            )
            assert _close_rgb(tuple(map(int, arr[35, 140])), (0, 255, 0)), (
                interp,
                backend,
            )

    # Wholly nonpositive extent renders cleanly empty
    fig_neg, ax_neg = _canvas()
    ax_neg.imshow(red, extent=(-10, -1, 1, 101))
    ax_neg.format(xscale="log", xlim=(1, 101), ylim=(1, 101))
    for backend, arr in _all_renders(fig_neg, tmp_path).items():
        assert _center(arr) == (255, 255, 255), backend


def test_m2_log_data_svg_extent_rotation_matches_image(tmp_path: Path) -> None:
    red = np.array([[[255, 0, 0]]], dtype=np.uint8)
    box = '<svg viewBox="0 0 2 1"><rect width="2" height="1" fill="red"/></svg>'
    for rot in (0, 45, 90, -35):
        boxes: dict[str, dict[str, tuple[int, int, int, int]]] = {}
        for fn, obj in (("add_svg", box), ("add_image", red)):
            fig, ax = _canvas()
            ax.format(xlim=(1, 100), ylim=(1, 100), xscale="log")
            getattr(ax, fn)(
                obj,
                extent=(2, 50, 40, 60),
                rotation=rot,
                transform=ax.transData,
                clip_on=False,
            )
            boxes[fn] = {}
            for backend, arr in _all_renders(fig, tmp_path).items():
                y, x = np.where(arr[:, :, 1] < 128)
                boxes[fn][backend] = (
                    int(x.min()),
                    int(y.min()),
                    int(np.ptp(x) + 1),
                    int(np.ptp(y) + 1),
                )
        for backend in boxes["add_svg"]:
            sb = boxes["add_svg"][backend]
            ib = boxes["add_image"][backend]
            for i in range(4):
                assert abs(sb[i] - ib[i]) <= 1, (rot, backend, sb, ib)


def test_m4_pdf_bilinear_varying_alpha_and_mixed_neighbors(tmp_path: Path) -> None:
    for alpha in (0, 1, 64):
        edge = np.array([[[255, 0, 0, 255], [0, 0, 255, alpha]]] * 2, dtype=np.uint8)
        fig, ax = _canvas()
        ax.imshow(edge, interpolation="bilinear")
        renders = _all_renders(fig, tmp_path)
        cpu_mid = tuple(map(int, renders["cpu"][76, 76]))
        for backend, arr in renders.items():
            mid = tuple(map(int, arr[76, 76]))
            assert _close_rgb(mid, cpu_mid, tol=2), (alpha, backend, mid, cpu_mid)

    # 3x3 red / transparent-green / blue must keep transparent center white and clean
    # transitions on both sides across ALL 4 backends plus inset-triggered CPU fallback (M3.1)
    tri = np.array(
        [[[255, 0, 0, 255], [0, 255, 0, 0], [0, 0, 255, 255]]] * 3, dtype=np.uint8
    )
    fig_tri, ax_tri = _canvas()
    ax_tri.imshow(tri, interpolation="bilinear")
    renders_tri = _all_renders(fig_tri, tmp_path)
    for backend, arr in renders_tri.items():
        left = tuple(map(int, arr[104, 52]))
        mid = tuple(map(int, arr[104, 76]))
        right = tuple(map(int, arr[104, 100]))
        assert _close_rgb(left, (255, 128, 128), tol=3), (backend, left)
        assert _close_rgb(mid, (255, 255, 255), tol=2), (backend, mid)
        assert _close_rgb(right, (128, 128, 255), tol=3), (backend, right)
        assert abs(left[1] - left[2]) <= 2, f"{backend}: color cast in {left}"
        assert abs(right[0] - right[1]) <= 2, f"{backend}: color cast in {right}"

    ax_tri.inset_axes([0.8, 0.8, 0.1, 0.1]).set_axis_off()
    inset_arr = _pixels_png(fig_tri, "cpu")
    assert _close_rgb(tuple(map(int, inset_arr[104, 52])), (255, 128, 128), tol=3)
    assert _close_rgb(tuple(map(int, inset_arr[104, 76])), (255, 255, 255), tol=2)
    assert _close_rgb(tuple(map(int, inset_arr[104, 100])), (128, 128, 255), tol=3)


def test_m6_shape_level_opacity_matches_group_opacity_on_fill_stroke_overlap(
    tmp_path: Path,
) -> None:
    rect = (
        '<rect x="2" y="1" width="6" height="3" fill="red" stroke="blue" '
        'stroke-width="1" fill-opacity=".6" stroke-opacity=".8"/>'
    )
    samples: dict[str, dict[str, tuple[int, int, int]]] = {}
    for label, body in (
        ("shape", rect.replace("<rect ", '<rect opacity=".5" ')),
        ("group", f'<g opacity=".5">{rect}</g>'),
    ):
        fig, ax = _canvas()
        ax.add_svg(
            f'<svg viewBox="0 0 10 5">{body}</svg>',
            xy=(0.5, 0.5),
            size=100,
            transform=ax.transAxes,
        )
        samples[label] = {
            backend: tuple(map(int, arr[76, 48]))
            for backend, arr in _all_renders(fig, tmp_path).items()
        }
    for backend in samples["shape"]:
        assert samples["shape"][backend] == samples["group"][backend], (
            backend,
            samples,
        )
        assert _close_rgb(samples["shape"][backend], (153, 138, 240), tol=2), (
            backend,
            samples["shape"][backend],
        )


def test_b3_1_zoomed_nonlinear_raster_preserves_narrow_strip_and_alternating_columns(
    tmp_path: Path,
) -> None:
    strip = np.full((2, 2048, 3), 255, dtype=np.uint8)
    strip[:, 1021:1024] = [255, 0, 0]
    for scale in ("log", "symlog"):
        for interp in ("nearest", "bilinear"):
            fig, ax = _canvas()
            ax.imshow(
                strip, extent=(1, 101, 1, 101), interpolation=interp, aspect="auto"
            )
            ax.format(xlim=(50, 52), ylim=(1, 101), xscale=scale)
            for backend, arr in _all_renders(fig, tmp_path).items():
                assert _close_rgb(tuple(map(int, arr[76, 71])), (255, 0, 0)), (
                    scale,
                    interp,
                    backend,
                )
                assert int(arr[..., 1].min()) == 0, (scale, interp, backend)
                width_px = int((arr[76, :, 1] < 128).sum())
                assert 9 <= width_px <= 12, (scale, interp, backend, width_px)

    # Alternating columns under log zoom must preserve all visible interior transitions
    alt = np.full((2, 2048, 3), 255, dtype=np.uint8)
    alt[:, ::2] = [255, 0, 0]
    fig_alt, ax_alt = _canvas()
    ax_alt.imshow(alt, extent=(1, 101, 1, 101), interpolation="nearest", aspect="auto")
    ax_alt.format(xlim=(50, 52), ylim=(1, 101), xscale="log")
    for backend, arr in _all_renders(fig_alt, tmp_path).items():
        is_red = arr[76, 10:143, 1] < 128
        transitions = int(np.sum(is_red[1:] != is_red[:-1]))
        assert transitions >= 35, (backend, transitions)

    # Unclipped zoomed log image must also retain narrow strip
    fig_unclip, ax_unclip = _canvas()
    ax_unclip.add_image(
        strip, extent=(1, 101, 1, 101), interpolation="nearest", clip_on=False
    )
    ax_unclip.format(xlim=(50, 52), ylim=(1, 101), xscale="log")
    for backend, arr in _all_renders(fig_unclip, tmp_path).items():
        assert _close_rgb(tuple(map(int, arr[76, 71])), (255, 0, 0)), backend


def test_b3_2_pdf_varying_alpha_bilinear_prefilter_under_zoom(tmp_path: Path) -> None:
    for n in (2048, 4096):
        arr = np.full((2, n, 4), 255, dtype=np.uint8)
        arr[..., 3] = 0
        arr[:, n // 2 - 1 : n // 2 + 1] = [255, 0, 0, 255]
        fig, ax = _canvas()
        ax.imshow(arr, extent=(1, 101, 1, 101), interpolation="bilinear", aspect="auto")
        ax.format(xlim=(50, 52), ylim=(1, 101))
        for backend, img in _all_renders(fig, tmp_path).items():
            assert _close_rgb(tuple(map(int, img[76, 76])), (255, 0, 0)), (n, backend)
            assert int(img[..., 1].min()) == 0, (n, backend)

    # Rotated varying-alpha bilinear image preserves exact premultiplied midpoint on PDF
    edge = np.array([[[255, 0, 0, 255], [0, 0, 255, 64]]] * 2, dtype=np.uint8)
    fig_rot, ax_rot = _canvas()
    ax_rot.add_image(
        edge,
        extent=(0.2, 0.8, 0.4, 0.6),
        transform=ax_rot.transAxes,
        rotation=90,
        interpolation="bilinear",
        clip_on=False,
    )
    renders_rot = _all_renders(fig_rot, tmp_path)
    cpu_mid = tuple(map(int, renders_rot["cpu"][76, 76]))
    for backend, img in renders_rot.items():
        assert _close_rgb(tuple(map(int, img[76, 76])), cpu_mid, tol=3), (
            backend,
            img[76, 76],
            cpu_mid,
        )


def test_b4_1_unclipped_off_axes_strip_and_full_page_bounds(tmp_path: Path) -> None:
    expected = {
        "linear": (293, 309),
        "log": (284, 299),
        "symlog": (284, 299),
    }
    for scale, (exp_lo, exp_hi) in expected.items():
        for tight in (False, True):
            fig = plt.figure(figsize=(6, 2))
            ax = fig.add_axes([0.1, 0.15, 0.2, 0.7])
            ax.set_axis_off()
            data = np.zeros((2, 2048, 4), dtype=np.uint8)
            data[:, 1122:1130] = [255, 0, 0, 255]
            extent = (1.0, 101.0, 1.0, 101.0)
            if tight:
                data = data[:, 1122:1130]
                extent = (
                    1.0 + 100.0 * 1122 / 2048,
                    1.0 + 100.0 * 1130 / 2048,
                    1.0,
                    101.0,
                )
            ax.add_image(data, extent=extent, interpolation="bilinear", clip_on=False)
            ax.format(xlim=(50, 52), ylim=(1, 101), xscale=scale)
            renders = _all_renders(fig, tmp_path)
            ax.inset_axes([0.8, 0.8, 0.1, 0.1], zoom=False).set_axis_off()
            renders["fallback"] = _pixels_png(fig)
            for backend, img in renders.items():
                cols = np.where(img[72, :, 1] < 128)[0]
                assert len(cols) > 0, (scale, tight, backend)
                assert abs(int(cols[0]) - exp_lo) <= 1, (scale, tight, backend, cols)
                assert abs(int(cols[-1]) - exp_hi) <= 1, (scale, tight, backend, cols)

        # Solid-red unclipped control with a single off-screen transparent column
        # must span the full 432 px (0..431) page width on every backend.
        fig_full = plt.figure(figsize=(6, 2))
        ax_full = fig_full.add_axes([0.1, 0.15, 0.2, 0.7])
        ax_full.set_axis_off()
        solid = np.full((2, 2048, 4), [255, 0, 0, 255], dtype=np.uint8)
        solid[:, 0, 3] = 0
        ax_full.add_image(
            solid, extent=(1, 101, 1, 101), interpolation="bilinear", clip_on=False
        )
        ax_full.format(xlim=(50, 52), ylim=(1, 101), xscale=scale)
        for backend, img in _all_renders(fig_full, tmp_path).items():
            cols = np.where(img[72, :, 1] < 128)[0]
            assert int(cols[0]) == 0 and int(cols[-1]) == 431, (
                scale,
                backend,
                cols[0],
                cols[-1],
            )

    # Clipped control must keep the off-axes strip strictly hidden
    fig_clip = plt.figure(figsize=(6, 2))
    ax_clip = fig_clip.add_axes([0.1, 0.15, 0.2, 0.7])
    ax_clip.set_axis_off()
    strip = np.zeros((2, 2048, 4), dtype=np.uint8)
    strip[:, 1122:1130] = [255, 0, 0, 255]
    ax_clip.add_image(
        strip, extent=(1, 101, 1, 101), interpolation="bilinear", clip_on=True
    )
    ax_clip.format(xlim=(50, 52), ylim=(1, 101), xscale="log")
    for backend, img in _all_renders(fig_clip, tmp_path).items():
        assert len(np.where(img[72, :, 1] < 128)[0]) == 0, backend


def test_m4_1_pdf_separable_bilinear_both_orientations(tmp_path: Path) -> None:
    probes = [52, 64, 76, 88, 100]
    for n in (1536, 1537, 2048, 4096):
        # 2 x n: horizontal minification must preserve vertical bilinear gradient
        fig_v, ax_v = _canvas()
        data_v = np.empty((2, n, 4), dtype=np.uint8)
        data_v[0] = [255, 0, 0, 255]
        data_v[1] = [0, 255, 0, 0]
        ax_v.imshow(data_v, interpolation="bilinear", aspect="auto")
        renders_v = _all_renders(fig_v, tmp_path)
        cpu_v = renders_v["cpu"][probes, 76, 1].astype(int)
        for backend, img in renders_v.items():
            got = img[probes, 76, 1].astype(int)
            assert int(np.max(np.abs(got - cpu_v))) <= 1, (
                "vertical",
                n,
                backend,
                got.tolist(),
                cpu_v.tolist(),
            )

        # n x 2: vertical minification must preserve horizontal bilinear gradient
        fig_h, ax_h = _canvas()
        data_h = np.empty((n, 2, 4), dtype=np.uint8)
        data_h[:, 0] = [255, 0, 0, 255]
        data_h[:, 1] = [0, 255, 0, 0]
        ax_h.imshow(data_h, interpolation="bilinear", aspect="auto")
        renders_h = _all_renders(fig_h, tmp_path)
        cpu_h = renders_h["cpu"][76, probes, 1].astype(int)
        for backend, img in renders_h.items():
            got = img[76, probes, 1].astype(int)
            assert int(np.max(np.abs(got - cpu_h))) <= 1, (
                "horizontal",
                n,
                backend,
                got.tolist(),
                cpu_h.tolist(),
            )


def test_m5_1_pdf_fractional_box_average_uniform_alternating() -> None:
    fitz = pytest.importorskip("fitz")
    for n in (3072, 3073, 3074):
        for transpose in (False, True):
            if transpose:
                data = np.zeros((n, 2, 4), dtype=np.uint8)
                data[::2, :] = [255, 0, 0, 255]
            else:
                data = np.zeros((2, n, 4), dtype=np.uint8)
                data[:, ::2] = [255, 0, 0, 255]
            fig, ax = _canvas()
            ax.imshow(data, interpolation="bilinear", aspect="auto")
            with fitz.open(stream=fig.to_pdf(), filetype="pdf") as doc:
                page = doc[0]
                mask = fitz.Pixmap(doc, page.get_images()[0][1])
                alpha = np.frombuffer(mask.samples, dtype=np.uint8).reshape(
                    mask.height, mask.width
                )
                assert int(alpha.min()) >= 127 and int(alpha.max()) <= 128, (
                    n,
                    transpose,
                    int(alpha.min()),
                    int(alpha.max()),
                )
                pix = page.get_pixmap(dpi=72)
                green = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                    pix.height, pix.width, 3
                )[:, :, 1]
                g_pair = (
                    green[[32, 120], 76].tolist()
                    if transpose
                    else green[76, [32, 120]].tolist()
                )
                assert abs(g_pair[0] - g_pair[1]) <= 2, (n, transpose, g_pair)
                assert 124 <= g_pair[0] <= 129 and 124 <= g_pair[1] <= 129, (
                    n,
                    transpose,
                    g_pair,
                )
