"""Wave 3 long-tail behavioral tests for codemode worker, basemaps, rc theme, grammar scales, export spec, geo warp, and facet helpers."""

from __future__ import annotations

import builtins
import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import plotato as plt
from plotato._codemode_worker import (
    _apply_posix_limits,
    _render_figure,
    _run_payload,
    main as worker_main,
)
from plotato._facet_helpers import (
    _callable_accepts,
    _format_abc_label,
    _is_unbound_axes_method,
    _resolve_hue_palette,
    _share_is_disabled,
    _t_critical_95,
)
from plotato.basemaps import (
    _decode_png_stdlib,
    _decode_tile_rgba,
    _default_http_fetcher,
    _infer_axes_lonlat_extent,
    _resolve_provider,
    _select_basemap_zoom,
    add_basemap,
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


def test_codemode_worker_render_limits_and_payload_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _codemode_worker rendering, posix limits, figure discovery, and error boundary."""
    import base64

    from PIL import Image as PilImage

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], color="#1d4ed8")
    png_res = _render_figure(fig, output_format="png", dpi=72.0, backend=None)
    raw_b64 = png_res.get("data_base64")
    assert isinstance(raw_b64, str) and len(raw_b64) > 20
    decoded_png = base64.b64decode(raw_b64, validate=True)
    with PilImage.open(io.BytesIO(decoded_png)) as im:
        im.load()
        assert im.size == (int(png_res["width_px"]), int(png_res["height_px"]))
        assert im.size[0] > 50 and im.size[1] > 50
        arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
        assert int(np.ptp(arr)) > 50

    # _apply_posix_limits with mocked setrlimit so the live pytest worker is not given a 12s CPU kill limit
    import resource

    recorded_limits: list[tuple[int, tuple[int, int]]] = []
    monkeypatch.setattr(
        resource,
        "setrlimit",
        lambda kind, lim: recorded_limits.append(
            (int(kind), (int(lim[0]), int(lim[1])))
        ),
    )
    _apply_posix_limits(10.0)
    assert len(recorded_limits) == 1 and recorded_limits[0][1][0] <= 12

    # _run_payload discovering figure via shown_figures, via Axes variable, and via nested container
    r_show = _run_payload(
        {
            "code": "import plotato as plt\nf, a = plt.subplots()\na.plot([0,1],[0,1])\nf.show()",
            "output_format": "svg",
            "dpi": 72.0,
            "unsafe": True,
        }
    )
    assert r_show["ok"] is True and "<svg" in str(
        r_show.get("text", r_show.get("svg", ""))
    )

    r_ax_only = _run_payload(
        {
            "code": "import plotato as plt\n_, my_ax = plt.subplots()\nmy_ax.plot([0,1],[1,0])\ndel _",
            "output_format": "svg",
            "dpi": 72.0,
            "unsafe": True,
        }
    )
    assert r_ax_only["ok"] is True

    r_nested = _run_payload(
        {
            "code": "import plotato as plt\nbag = [plt.subplots()[0]]\nbag[0].axes[0].plot([0,1],[0,1])",
            "output_format": "svg",
            "dpi": 72.0,
            "unsafe": True,
        }
    )
    assert r_nested["ok"] is True

    # main() top-level JSON error boundary
    buf_in = io.StringIO("{invalid json")
    buf_out = io.StringIO()
    monkeypatch.setattr(sys, "stdin", buf_in)
    monkeypatch.setattr(sys, "stdout", buf_out)
    rc_code = worker_main()
    parsed = json.loads(buf_out.getvalue())
    assert rc_code != 0 or parsed.get("ok") is False


def test_basemaps_zoom_provider_decoder_and_add_basemap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify basemap zoom selection, provider errors, stdlib PNG fallback, mocked HTTP fetcher, and add_basemap."""
    assert _select_basemap_zoom((-180.0, 180.0), (-80.0, 80.0), max_tiles=4) <= 2
    with pytest.raises(ValueError, match="Unknown basemap provider"):
        _resolve_provider("unknown_provider_xyz")
    with pytest.raises(ValueError, match="extent must be"):
        _infer_axes_lonlat_extent(plt.subplots()[1], extent=(0.0, 1.0))  # type: ignore[arg-type]

    # Build a small valid PNG tile using Plotato itself
    f_tile, a_tile = plt.subplots(figsize=(0.5, 0.5))
    a_tile.plot([0, 1], [0, 1])
    tile_png = f_tile.to_png(dpi=32)

    # Exercise _decode_tile_rgba fallback to _decode_png_stdlib when PIL is unavailable
    real_import = builtins.__import__

    def block_pil(name: str, *args: object, **kwargs: object) -> object:
        if name == "PIL" or name.startswith("PIL."):
            raise ImportError("no PIL")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_pil)
    decoded = _decode_tile_rgba(tile_png)
    assert decoded.ndim == 3 and decoded.shape[2] == 4
    monkeypatch.setattr(builtins, "__import__", real_import)

    # _decode_png_stdlib error on unsupported bit depth (16-bit IHDR)
    import struct
    import zlib

    ihdr_data = struct.pack(">IIBBBBB", 1, 1, 16, 2, 0, 0, 0)
    ihdr_chunk = (
        struct.pack(">I", len(ihdr_data))
        + b"IHDR"
        + ihdr_data
        + struct.pack(">I", zlib.crc32(b"IHDR" + ihdr_data) & 0xFFFFFFFF)
    )
    bad_png = b"\x89PNG\r\n\x1a\n" + ihdr_chunk
    with pytest.raises(ValueError, match="8-bit PNGs only"):
        _decode_png_stdlib(bad_png)

    # Mocked urllib urlopen for _default_http_fetcher
    class FakeResp:
        def __enter__(self) -> FakeResp:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self) -> bytes:
            return b"tile-bytes"

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: FakeResp())
    assert (
        _default_http_fetcher(
            "https://example.invalid/tile.png", timeout=2.0, user_agent="test"
        )
        == b"tile-bytes"
    )

    # add_basemap on Cartesian axes (auto-promotes to merc), invalid extent/zoom/max_tiles, tile resize, attribution_kw
    fig, ax = plt.subplots()
    monkeypatch.setattr(
        "plotato.basemaps._default_http_fetcher", lambda _u, **_kw: tile_png
    )
    with pytest.raises(ValueError, match="Invalid geographic extent"):
        add_basemap(ax, extent=(10.0, 10.0, 0.0, 10.0), cache_dir=tmp_path)
    with pytest.raises(ValueError, match="zoom must be an integer or 'auto'"):
        add_basemap(
            ax, extent=(-10.0, 10.0, -10.0, 10.0), zoom="bad", cache_dir=tmp_path
        )
    with pytest.raises(ValueError, match="tiles at zoom="):
        add_basemap(
            ax,
            extent=(-170.0, 170.0, -70.0, 70.0),
            zoom=8,
            max_tiles=4,
            cache_dir=tmp_path,
        )

    # Variable tile size forces nearest-neighbor resize branch
    f_big, a_big = plt.subplots(figsize=(0.6, 0.6))
    a_big.plot([0, 1], [1, 0])
    big_png = f_big.to_png(dpi=40)
    calls = {"n": 0}

    def varied_fetcher(_url: str, **_kw: object) -> bytes:
        calls["n"] += 1
        return tile_png if calls["n"] == 1 else big_png

    monkeypatch.setattr("plotato.basemaps._default_http_fetcher", varied_fetcher)
    add_basemap(
        ax,
        extent=(-30.0, 30.0, -20.0, 20.0),
        zoom=1,
        cache_dir=tmp_path / "cache2",
        attribution_kw={"fontsize": 6.0},
    )
    assert "<image" in fig.to_svg()


def test_rc_theme_grammar_scales_export_spec_and_facet_helpers() -> None:
    """Verify rc.to_theme_override, Grammar scales/lims/labs/theme, apply_patch/update_series, and facet helpers."""
    with plt.rc.context(
        {
            "font.size": "10pt",
            "title.size": "large",
            "title.color": "none",
            "label.color": "not-a-color-xyz",
            "grid.which": "both",
            "font.family": "sans-serif",
            "font.sans-serif": "DejaVu Sans, Arial",
        }
    ):
        ov = plt.rc.to_theme_override()
        assert ov.get("axes_grid") is True and ov.get("axes_grid_minor") is True
        as_dict = plt.rc.to_dict()
        assert isinstance(as_dict, dict) and "grid.which" in as_dict

    with plt.rc.context({"grid.which": "minor", "font.family": "CustomFontName"}):
        ov2 = plt.rc.to_theme_override()
        assert ov2.get("axes_grid_minor") is True

    # Grammar scales / lims / labs / theme
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "y": [2.0, 3.0, 4.0, 5.0],
            "g": ["A", "B", "A", "B"],
            "r": ["R1", "R1", "R2", "R2"],
        }
    )
    g = (
        plt.ggplot(df, plt.aes(x="x", y="y", color="g"))
        .geom_point()
        .facet_grid(rows="r", cols="g", row_order=["R2", "R1"], col_order=["B", "A"])
        .scale_x(limits=(0.0, 5.0))
        .scale_y(limits=(0.0, 6.0))
        .scale_color(colors=["#cc0000", "#0055cc"], order=["B", "A"], limits=(0.0, 1.0))
        .scale_size(10.0, 80.0)
        .labs(shape="ShapeLbl")
        .xlabel("X Axis ($x$)")
        .ylabel("Y Axis ($y$)")
        .theme(grid=True, figsize=(5.0, 4.0), refwidth=2.0, aspect=1.2, dpi=96.0)
    )
    spec = g.to_spec_dict()
    assert spec["scales"]["xlim"] == [0.0, 5.0]
    assert spec["scales"]["size_range"] == [10.0, 80.0]

    g_wrap = (
        plt.ggplot(df, plt.aes(x="x", y="y"))
        .geom_point()
        .facet_wrap("g", order=["B", "A"])
    )
    assert g_wrap.to_spec_dict()["facet"]["order"] == ["B", "A"]

    with pytest.raises(ValueError, match="x limits must have 2 values"):
        g.lims(x=(1.0,))
    with pytest.raises(ValueError, match="y limits must have 2 values"):
        g.lims(y=(1.0,))

    # Figure export spec: apply_patch TypeError, _sync_from_native_spec with twins/spines/patches, update_series guards
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1])
    _ = ax.spines["bottom"]
    ax.twinx().plot([0, 1], [1, 0])
    fig.add_artist(plt.patches.Rectangle((0.1, 0.1), 0.1, 0.1))
    fig._sync_from_native_spec()
    with pytest.raises(TypeError, match="patch must be"):
        fig.apply_patch(123)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="axes_idx must be"):
        fig.update_series(True, 0, x=[0, 1], y=[1, 2])
    with pytest.raises(ValueError, match="axes_idx must be non-negative"):
        fig.update_series(-1, 0, x=[0, 1], y=[1, 2])
    with pytest.raises(TypeError, match="series_idx must be"):
        fig.update_series(0, True, x=[0, 1], y=[1, 2])
    with pytest.raises(IndexError, match="series_idx must be non-negative"):
        fig.update_series(0, -1, x=[0, 1], y=[1, 2])

    # _facet_helpers branches
    pal = _resolve_hue_palette([1, 2], {"1": "#cc0000"})
    assert pal[1] == "#cc0000" and pal[2].startswith("#")
    with pytest.raises(ValueError, match="at least one color"):
        _resolve_hue_palette(["a"], [])
    with pytest.raises(TypeError, match="Unsupported `palette` type"):
        _resolve_hue_palette(["a"], 123)  # type: ignore[arg-type]

    assert _format_abc_label(True, 0) != ""
    assert _format_abc_label("1)", 2) == "3)"
    assert _format_abc_label(":", 1) == "b:"
    assert _t_critical_95(1) > 10.0
    assert _t_critical_95(200) == pytest.approx(1.96)
    assert 1.96 < _t_critical_95(35) < 2.2
    has_vk, kw_names, pos_names = _callable_accepts(len)
    assert has_vk is False and kw_names == set() and pos_names == ["obj"]
    assert _callable_accepts(lambda a, /, b=1: a + b)[2][0] == "a"
    assert _is_unbound_axes_method(123) is False
    assert _share_is_disabled(False) is True and _share_is_disabled(0) is True


def test_geo_io_warp_pyproj_reproject_and_errors() -> None:
    """Verify pyproj-backed coordinate/GeoJSON reprojection and raster warp error/pole branches."""
    pytest.importorskip("pyproj")
    from plotato._geo_io_warp import (
        _get_pyproj_transformer,
        reproject_coords_to_wgs84,
        reproject_geojson_to_wgs84,
        warp_raster_to_wgs84_pyproj,
    )

    # Geographic passthrough
    xs, ys = reproject_coords_to_wgs84(np.array([10.0]), np.array([20.0]), crs=None)
    assert xs[0] == 10.0 and ys[0] == 20.0

    # Valid projected reprojection (Web Mercator EPSG:3857 -> WGS84)
    lon_w, lat_w = reproject_coords_to_wgs84(
        np.array([0.0, 1113194.9]), np.array([0.0, 1118889.9]), crs="EPSG:3857"
    )
    assert lon_w[0] == pytest.approx(0.0, abs=1e-4) and lat_w[1] == pytest.approx(
        10.0, abs=0.2
    )

    # CF grid_mapping destination CRS & invalid CRS error
    tf = _get_pyproj_transformer(
        "EPSG:3857", {"grid_mapping_name": "latitude_longitude"}, context="test"
    )
    assert tf is not None
    with pytest.raises(ValueError, match="unsupported or invalid projected CRS"):
        _get_pyproj_transformer("NOT_A_VALID_CRS_XYZ", "EPSG:4326", context="test")

    # GeoJSON reprojection with empty coords, None geometry, GeometryCollection
    gj = {
        "type": "FeatureCollection",
        "features": [
            {"type": "Feature", "geometry": None, "properties": {}},
            {
                "type": "Feature",
                "geometry": {
                    "type": "GeometryCollection",
                    "geometries": [
                        {"type": "Point", "coordinates": [0.0, 0.0]},
                        {"type": "LineString", "coordinates": []},
                    ],
                },
                "properties": {},
            },
        ],
    }
    gj_out = reproject_geojson_to_wgs84(gj, crs="EPSG:3857")
    assert gj_out["type"] == "FeatureCollection"

    # Polar stereographic raster covering North Pole triggers pole-extension branch
    arr = np.arange(16, dtype=np.float64).reshape(4, 4)
    warped, ext = warp_raster_to_wgs84_pyproj(
        arr,
        crs="EPSG:3413",
        affine=(-200000.0, 100000.0, 0.0, 200000.0, 0.0, -100000.0),
        out_shape=(8, 8),
        context="pole_test",
    )
    assert (
        warped.shape[0] >= 8 and warped.shape[1] >= 8 and ext[3] == pytest.approx(90.0)
    )
