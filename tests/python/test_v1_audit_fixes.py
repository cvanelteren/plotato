"""Regression tests for Wave-2 audit fixes across Python modules."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import plotato as mp
from plotato import backends, rc
from plotato.data import extract_grouped_hue
from plotato.external import (
    ExternalSlotPayload,
    embed_matplotlib,
    inject_external_overlays_into_json,
    matplotlib_axes_context,
)
from plotato.norms import BoundaryNorm, PowerNorm
from plotato.rc import RcConfigurator, _parse_rc_scalar
from plotato.scales import CutoffScale


class TestRcAuditFixes:
    def test_parse_rc_scalar_strips_inline_comments_before_keyword_checks(self) -> None:
        assert _parse_rc_scalar("false # disable grid") is False
        assert _parse_rc_scalar("true # enable grid") is True
        assert _parse_rc_scalar("TRUE\t# tab comment") is True
        assert _parse_rc_scalar("null # default") is None
        assert _parse_rc_scalar("none # default") is None
        assert _parse_rc_scalar("~ # yaml null") is None
        assert _parse_rc_scalar("  # comment only") is None
        assert _parse_rc_scalar("150.0 # dpi") == 150.0
        assert _parse_rc_scalar("[1, 2, 3] # list comment") == [1, 2, 3]
        # Hex colors and '#' inside quotes remain intact
        assert _parse_rc_scalar("'#FFFFFF' # white") == "#FFFFFF"
        assert _parse_rc_scalar('"#123456" # hex') == "#123456"
        assert _parse_rc_scalar("#FFFFFF") == "#FFFFFF"
        assert _parse_rc_scalar("'hello # world'") == "hello # world"
        assert _parse_rc_scalar("'false' # quoted literal") == "false"

    def test_rc_load_inline_comment_on_boolean(self, tmp_path: Path) -> None:
        rcfile = tmp_path / "plotatorc"
        rcfile.write_text(
            "grid: false # turn off grid\n"
            "gridminor: true # turn on minor grid\n"
            "cmap.discrete: none # auto\n"
            "figure.facecolor: '#FAF8F5' # warm paper\n",
            encoding="utf-8",
        )
        cfg = RcConfigurator()
        cfg.load(rcfile)
        assert cfg["grid"] is False
        assert cfg["gridminor"] is True
        assert cfg["cmap.discrete"] is None
        assert cfg["figure.facecolor"] == "#FAF8F5"

    def test_rc_context_rolls_back_on_validation_failure(self) -> None:
        cfg = RcConfigurator()
        orig_dpi = cfg["dpi"]
        orig_grid = cfg["grid"]
        orig_explicit = set(cfg._explicit)
        assert len(cfg._context_stack) == 0

        with pytest.raises(ValueError, match="Invalid cycle specification"):
            with cfg.context({"dpi": 333.0, "grid": False, "cycle": 12345}):
                pass

        # Context stack and all partial updates must be fully rolled back
        assert len(cfg._context_stack) == 0
        assert cfg["dpi"] == orig_dpi
        assert cfg["grid"] == orig_grid
        assert cfg._explicit == orig_explicit


class TestBackendsAuditFixes:
    def test_unregister_backend_normalizes_alias_and_resets_via_set_backend(
        self,
    ) -> None:
        import importlib

        fig_mod = importlib.import_module("plotato.figure")
        prev_backend = backends.get_backend()
        prev_rc_backend = rc.get("backend")
        mpl_spec = backends.get_backend_spec("matplotlib")
        try:
            # 1. Alias in rc["backend"] (e.g., "MPL") is normalized when unregistering "matplotlib"
            rc["backend"] = "  MPL  "
            assert fig_mod.get_backend is backends.get_backend
            backends.unregister_backend("matplotlib")
            assert backends.get_backend() == "wgpu"
            assert rc["backend"] == "wgpu"
            assert fig_mod.get_backend() == "wgpu"
        finally:
            if "matplotlib" not in backends.list_backends():
                backends.register_backend(
                    mpl_spec.name,
                    mpl_spec.renderer,
                    mime_type=mpl_spec.mime_type,
                    file_ext=mpl_spec.file_ext,
                    interactive=mpl_spec.interactive,
                    description=mpl_spec.description,
                )
            backends.set_backend(prev_backend)
            rc["backend"] = prev_rc_backend

    def test_unregister_custom_backend_with_uppercase_rc_key(self) -> None:
        prev_backend = backends.get_backend()
        prev_rc_backend = rc.get("backend")
        try:
            backends.register_backend("audit_tmp", lambda fig, **kw: b"ok")
            rc["backend"] = "  AUDIT_TMP "
            backends.unregister_backend("audit_tmp")
            assert backends.get_backend() == "wgpu"
            assert rc["backend"] == "wgpu"
        finally:
            if "audit_tmp" in backends.list_backends():
                backends.unregister_backend("audit_tmp")
            backends.set_backend(prev_backend)
            rc["backend"] = prev_rc_backend


class TestNormsAuditFixes:
    def test_boundary_norm_preserves_nan(self) -> None:
        bn = BoundaryNorm([0.0, 1.0, 2.0, 3.0])
        assert math.isnan(bn(float("nan")))

        out = bn(np.array([-1.0, 0.5, np.nan, 1.5, 2.5, 10.0]))
        assert out.shape == (6,)
        assert np.isnan(out[2])
        assert np.allclose(out[[0, 1, 3, 4, 5]], [0.0, 0.0, 0.5, 1.0, 1.0])

        # Single-bin BoundaryNorm also preserves NaN
        bn1 = BoundaryNorm([0.0, 1.0])
        out1 = bn1(np.array([0.2, np.nan, 0.8]))
        assert out1[0] == 0.0
        assert np.isnan(out1[1])
        assert out1[2] == 0.0

    def test_power_norm_preserves_nan(self) -> None:
        pn = PowerNorm(gamma=0.5, vmin=0.0, vmax=16.0)
        assert math.isnan(pn(float("nan")))

        out = pn(np.array([-4.0, 0.0, 4.0, np.nan, 16.0]))
        assert out.shape == (5,)
        assert np.isnan(out[3])
        assert np.allclose(out[[0, 1, 2, 4]], [0.0, 0.0, 0.5, 1.0])

        # Degenerate zero span and clip=True also preserve NaN
        pn_zero = PowerNorm(gamma=2.0, vmin=5.0, vmax=5.0, clip=True)
        out_zero = pn_zero(np.array([5.0, np.nan]))
        assert out_zero[0] == 0.0
        assert np.isnan(out_zero[1])

        # All-NaN input with auto vmin/vmax returns NaN cleanly
        pn_auto = PowerNorm(gamma=0.5)
        out_all_nan = pn_auto(np.array([np.nan, np.nan]))
        assert np.all(np.isnan(out_all_nan))


class TestCutoffScaleVectorization:
    @staticmethod
    def _reference_forward(scale: CutoffScale, arr: np.ndarray) -> np.ndarray:
        threshs = np.asarray(scale.thresholds, dtype=np.float64)
        scales = np.asarray(scale.scales, dtype=np.float64)
        dists = scale._dists
        out = arr.copy()
        for idx, val in np.ndenumerate(arr):
            j = int(np.searchsorted(threshs, val))
            if j > 0:
                out[idx] = dists[:j].sum() + (val - threshs[j - 1]) / scales[j - 1]
        return out

    @staticmethod
    def _reference_inverse(scale: CutoffScale, arr: np.ndarray) -> np.ndarray:
        y_thresh = np.cumsum(scale._dists)
        inv_scales = 1.0 / np.asarray(scale.scales, dtype=np.float64)
        orig_thresh = np.asarray(scale.thresholds, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_diffs = np.diff(y_thresh) / inv_scales[:-1]
        for i, sc_val in enumerate(scale.scales[:-1]):
            if not math.isfinite(sc_val):
                inv_diffs[i] = orig_thresh[i + 1] - orig_thresh[i]
        inv_dists = np.concatenate(
            (np.asarray([y_thresh[0]], dtype=np.float64), inv_diffs)
        )
        out = arr.copy()
        for idx, val in np.ndenumerate(arr):
            j = int(np.searchsorted(y_thresh, val))
            if j > 0:
                out[idx] = (
                    inv_dists[:j].sum() + (val - y_thresh[j - 1]) / inv_scales[j - 1]
                )
        return out

    @pytest.mark.parametrize(
        "args",
        [
            (10.0, 2.0),
            (10.0, 2.0, 20.0, 0.5, 40.0, 4.0),
            (10.0, np.inf, 20.0),
            (-5.0, 0.25, 0.0, 3.0, 12.0, 1.0),
        ],
    )
    def test_vectorized_cutoff_matches_reference_exactly(
        self, args: tuple[float, ...]
    ) -> None:
        sc = CutoffScale(*args)
        xs = np.array(
            [-10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 55.0, np.nan],
            dtype=np.float64,
        )
        fwd = sc.forward(xs)
        ref_fwd = self._reference_forward(sc, xs)
        np.testing.assert_allclose(fwd, ref_fwd, rtol=1e-13, atol=1e-13, equal_nan=True)

        # 2D array, scalar, and empty array support
        xs_2d = xs[:10].reshape(2, 5)
        np.testing.assert_allclose(
            sc.forward(xs_2d),
            self._reference_forward(sc, xs_2d),
            rtol=1e-13,
            atol=1e-13,
        )
        assert math.isclose(
            sc.forward(25.0),
            float(self._reference_forward(sc, np.array([25.0]))[0]),
            rel_tol=1e-13,
        )
        assert sc.forward(np.array([], dtype=np.float64)).size == 0

        ys = np.array([-8.0, 0.0, 10.0, 12.5, 20.0, 35.0, np.nan], dtype=np.float64)
        inv = sc.inverse(ys)
        ref_inv = self._reference_inverse(sc, ys)
        np.testing.assert_allclose(inv, ref_inv, rtol=1e-13, atol=1e-13, equal_nan=True)

        # Finite-scale roundtrip
        if all(math.isfinite(s) and s > 0.0 for s in sc.scales):
            finite_xs = xs[:-1]
            np.testing.assert_allclose(
                sc.inverse(sc.forward(finite_xs)), finite_xs, rtol=1e-12, atol=1e-12
            )


class TestExtractGroupedHueAuditFix:
    def test_nan_entries_collapse_to_single_group(self) -> None:
        data = {
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "hue": [1.0, float("nan"), 2.0, float("nan"), 1.0, float("nan")],
        }
        groups = extract_grouped_hue(data=data, x="x", y="y", hue="hue")
        assert len(groups) == 3

        lvl0, g0 = groups[0]
        assert lvl0 == 1.0
        np.testing.assert_array_equal(g0["x"], [0.0, 4.0])
        np.testing.assert_array_equal(g0["y"], [10.0, 50.0])

        lvl1, g1 = groups[1]
        assert isinstance(lvl1, float) and math.isnan(lvl1)
        np.testing.assert_array_equal(g1["x"], [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(g1["y"], [20.0, 40.0, 60.0])

        lvl2, g2 = groups[2]
        assert lvl2 == 2.0
        np.testing.assert_array_equal(g2["x"], [2.0])
        np.testing.assert_array_equal(g2["y"], [30.0])

    def test_single_pass_handles_many_unique_groups_fast(self) -> None:
        n = 10_000
        x = np.arange(n, dtype=np.float64)
        y = x * 2.0
        hue = np.arange(n) % 2000
        groups = extract_grouped_hue(x=x, y=y, hue=hue)
        assert len(groups) == 2000
        assert groups[0][0] == 0
        assert len(groups[0][1]["x"]) == 5


class TestExternalOverlayAuditFixes:
    def test_inject_external_overlays_walks_nested_panels_insets_and_twins(
        self,
    ) -> None:
        spec = {
            "axes": [
                {
                    "id": 0,
                    "twin_x": {"id": 10},
                    "twin_y": {"id": 11},
                    "extra_twins": [{"id": 12}],
                    "panels": [{"side": "Right", "axes": {"id": 13}}],
                    "insets": [
                        {
                            "bounds_frac": [0.5, 0.5, 0.4, 0.4],
                            "axes": {
                                "id": 14,
                                "twin_x": {"id": 15},
                            },
                        }
                    ],
                }
            ]
        }
        rgba = np.full((4, 4, 4), 255, dtype=np.uint8)
        slots = {
            aid: ExternalSlotPayload(
                axes_id=aid,
                box_mode="outer" if aid % 2 == 0 else "plot",
                rgba=rgba,
                dpi=100.0,
                alpha=0.8,
            )
            for aid in (10, 11, 12, 13, 14, 15)
        }
        out = json.loads(inject_external_overlays_into_json(json.dumps(spec), slots))
        ax0 = out["axes"][0]
        assert "external_image" not in ax0
        for nested in (
            ax0["twin_x"],
            ax0["twin_y"],
            ax0["extra_twins"][0],
            ax0["panels"][0]["axes"],
            ax0["insets"][0]["axes"],
            ax0["insets"][0]["axes"]["twin_x"],
        ):
            assert "external_image" in nested
            assert nested["external_image"]["png_base64"]
            assert nested["external_image"]["alpha"] == pytest.approx(0.8)

    def test_matplotlib_context_and_embed_avoid_redundant_to_json(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pytest.importorskip("matplotlib")
        from matplotlib.figure import Figure as MplFigure

        fig, ax = mp.subplots(1, 1, dpi=120.0)
        calls = 0
        orig_to_json = fig.to_json

        def counted_to_json(*args: Any, **kwargs: Any) -> str:
            nonlocal calls
            calls += 1
            return orig_to_json(*args, **kwargs)

        monkeypatch.setattr(fig, "to_json", counted_to_json)

        # apply_theme=True, dpi=None -> 0 to_json() calls (uses _handle.spec_meta_json())
        with matplotlib_axes_context(ax, apply_theme=True, dpi=None) as mpl_ax:
            mpl_ax.plot([0, 1], [0, 1])
        assert calls == 0
        assert fig._external_slots[ax._id].dpi == pytest.approx(120.0)

        # apply_theme=False, dpi=None -> 0 to_json() calls (uses _handle.dpi())
        calls = 0
        with matplotlib_axes_context(ax, apply_theme=False, dpi=None) as mpl_ax:
            mpl_ax.plot([0, 1], [1, 0])
        assert calls == 0
        assert fig._external_slots[ax._id].dpi == pytest.approx(120.0)

        # embed_matplotlib with dpi=None -> 0 to_json() calls (uses _handle.dpi())
        calls = 0
        mpl_fig = MplFigure(figsize=(2, 2), dpi=100)
        mpl_fig.add_subplot(111).plot([0, 1], [0, 1])
        embed_matplotlib(ax, mpl_fig, dpi=None)
        assert calls == 0
        assert fig._external_slots[ax._id].dpi == pytest.approx(120.0)
