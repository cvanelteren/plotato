#!/usr/bin/env python3
"""Direct drop-in pytest harness running all 186 official UltraPlot visual tests against Plotato.

Usage:
    python3 benchmarks/run_ultraplot_186_harness.py
    python3 benchmarks/run_ultraplot_186_harness.py -k test_colorbar
"""

from __future__ import annotations

import collections
import io
import json
import os
import pathlib
import re
import sys
import time
import traceback
import types
from typing import Any

# Ensure clean deterministic rc without user ~/.ultraplotrc side effects
os.environ["PLOTATO_NO_RC"] = "1"

import numpy as np
from PIL import Image
import pytest

Image.MAX_IMAGE_PIXELS = None

import plotato as mp
import plotato.axes as _mp_axes
import plotato.colors as _mp_colors
import plotato.demos as _mp_demos
import plotato.figure as _mp_figure
import plotato.gridspec as _mp_gridspec
import plotato.scales as _mp_scales
import plotato.tickers as _mp_tickers

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
ULTRAPLOT_TESTS_DIR = pathlib.Path(
    os.environ.get(
        "ULTRAPLOT_TESTS_DIR",
        str(_REPO_ROOT.parent / "ultraplot" / "ultraplot" / "tests"),
    )
)
ULTRAPLOT_RESULTS_DIR = pathlib.Path(
    os.environ.get(
        "ULTRAPLOT_RESULTS_DIR",
        str(_REPO_ROOT.parent / "ultraplot" / "results"),
    )
)
OUT_DIR = pathlib.Path(__file__).resolve().parent / "ultraplot_186"
SEED = 51423

TEST_FILES = [
    "test_1dplots.py",
    "test_2dplots.py",
    "test_axes.py",
    "test_colorbar.py",
    "test_demos.py",
    "test_format.py",
    "test_geographic.py",
    "test_imshow.py",
    "test_inset.py",
    "test_integration.py",
    "test_legend.py",
    "test_plot.py",
    "test_projections.py",
    "test_statistical_plotting.py",
    "test_subplots.py",
    "test_tickers.py",
]


def _install_ultraplot_alias() -> None:
    """Register `plotato` as `ultraplot` in sys.modules for drop-in test execution."""
    sys.modules["ultraplot"] = mp
    sys.modules["ultraplot.axes"] = _mp_axes
    sys.modules["ultraplot.colors"] = _mp_colors
    sys.modules["ultraplot.demos"] = _mp_demos
    sys.modules["ultraplot.figure"] = _mp_figure
    sys.modules["ultraplot.gridspec"] = _mp_gridspec
    sys.modules["ultraplot.scales"] = _mp_scales
    sys.modules["ultraplot.tickers"] = _mp_tickers

    # Thin shim modules for internal test imports
    import matplotlib as _mpl
    import matplotlib.colors as _mcolors

    if not hasattr(_mp_colors, "mcolors"):
        _mp_colors.mcolors = _mcolors  # type: ignore[attr-defined]

    internals = types.ModuleType("ultraplot.internals")

    class _VersionStr(str):
        def __le__(self, other: object) -> bool:
            return tuple(int(p) for p in self.split(".")[:2]) <= tuple(
                int(p) for p in str(other).split(".")[:2]
            )

        def __lt__(self, other: object) -> bool:
            return tuple(int(p) for p in self.split(".")[:2]) < tuple(
                int(p) for p in str(other).split(".")[:2]
            )

        def __ge__(self, other: object) -> bool:
            return not (self < other)

        def __gt__(self, other: object) -> bool:
            return not (self <= other)

    internals._version_mpl = _VersionStr(_mpl.__version__)  # type: ignore[attr-defined]
    warnings_mod = types.ModuleType("ultraplot.internals.warnings")

    UltraPlotWarning = UserWarning

    warnings_mod.UltraPlotWarning = UltraPlotWarning  # type: ignore[attr-defined]
    guides_mod = types.ModuleType("ultraplot.internals.guides")
    internals.warnings = warnings_mod  # type: ignore[attr-defined]
    internals.UltraPlotWarning = UltraPlotWarning  # type: ignore[attr-defined]
    internals.guides = guides_mod  # type: ignore[attr-defined]
    mp.internals = internals  # type: ignore[attr-defined]
    sys.modules["ultraplot.internals"] = internals
    sys.modules["ultraplot.internals.warnings"] = warnings_mod
    sys.modules["ultraplot.internals.guides"] = guides_mod

    text_mod = types.ModuleType("ultraplot.text")
    text_mod.CurvedText = getattr(mp, "CurvedText", object)  # type: ignore[attr-defined]
    sys.modules["ultraplot.text"] = text_mod

    ticker_mod = types.ModuleType("ultraplot.ticker")
    for name in dir(_mp_tickers):
        setattr(ticker_mod, name, getattr(_mp_tickers, name))
    if not hasattr(ticker_mod, "AutoCFDatetimeLocator"):
        ticker_mod.AutoCFDatetimeLocator = _mp_tickers.AutoLocator  # type: ignore[attr-defined]
    sys.modules["ultraplot.ticker"] = ticker_mod


def _build_baseline_index() -> dict[str, pathlib.Path]:
    index: dict[str, pathlib.Path] = {}
    for p in sorted(ULTRAPLOT_RESULTS_DIR.rglob("baseline.png")):
        index[p.parent.name] = p
    return index


def _match_baseline(
    baseline_index: dict[str, pathlib.Path],
    module_stem: str,
    item_name: str,
) -> tuple[str, pathlib.Path | None]:
    # Normalize pytest node name the way pytest-mpl names results dirs
    candidates = [
        f"ultraplot.tests.{module_stem}.{item_name}",
        f"ultraplot.tests.{module_stem}.{item_name.replace('[', '-').replace(']', '')}",
        f"ultraplot.tests.{module_stem}.{item_name.replace('[', '_').replace(']', '')}",
    ]
    # Also handle hyphen-separated parametrized ids where `[a-b]` -> `-a-b`
    m = re.match(r"^([^\[]+)\[(.*)\]$", item_name)
    if m:
        base, param = m.group(1), m.group(2)
        for sep in ("-", "_"):
            candidates.append(f"ultraplot.tests.{module_stem}.{base}{sep}{param}")
            candidates.append(
                f"ultraplot.tests.{module_stem}.{base}{sep}{param.replace('/', '_')}"
            )
    for cand in candidates:
        if cand in baseline_index:
            return cand, baseline_index[cand]
    # Fallback prefix/fuzzy match on function name
    prefix = f"ultraplot.tests.{module_stem}.{item_name.split('[')[0]}"
    matches = [k for k in baseline_index if k == prefix or k.startswith(prefix + "-") or k.startswith(prefix + "_")]
    if len(matches) == 1:
        return matches[0], baseline_index[matches[0]]
    return candidates[0], None


def _compute_image_metrics(
    mp_png: bytes, baseline_path: pathlib.Path | None
) -> dict[str, Any]:
    mp_img = Image.open(io.BytesIO(mp_png)).convert("RGB")
    mw, mh = mp_img.size
    out: dict[str, Any] = {"mp_size": [mw, mh]}
    if baseline_path is None or not baseline_path.exists():
        return out
    up_img = Image.open(baseline_path).convert("RGB")
    uw, uh = up_img.size
    out["up_size"] = [uw, uh]
    out["aspect_ratio_err"] = round(abs((mw / max(1, mh)) - (uw / max(1, uh))), 4)

    # Compare at normalized 256x256 resolution
    sz = (256, 256)
    a = np.asarray(mp_img.resize(sz, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    b = np.asarray(up_img.resize(sz, Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    l1 = float(np.mean(np.abs(a - b)))
    # Global SSIM on luminance
    ag = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    bg = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    mu_a, mu_b = float(ag.mean()), float(bg.mean())
    var_a = float(((ag - mu_a) ** 2).mean())
    var_b = float(((bg - mu_b) ** 2).mean())
    cov_ab = float(((ag - mu_a) * (bg - mu_b)).mean())
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2)
    )
    out["l1_diff"] = round(l1, 4)
    out["ssim"] = round(float(ssim), 4)
    return out


class Plotato186Plugin:
    def __init__(self, baseline_index: dict[str, pathlib.Path], out_dir: pathlib.Path):
        self.baseline_index = baseline_index
        self.out_dir = out_dir
        self.records: list[dict[str, Any]] = []
        self.collected_items: list[pytest.Item] = []

    def pytest_configure(self, config: pytest.Config) -> None:
        config.addinivalue_line(
            "markers", "mpl_image_compare: UltraPlot visual baseline comparison test"
        )

    def pytest_collection_modifyitems(
        self, config: pytest.Config, items: list[pytest.Item]
    ) -> None:
        kept = []
        for item in items:
            if item.get_closest_marker("mpl_image_compare") is not None:
                kept.append(item)
        items[:] = kept
        self.collected_items = list(kept)

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtest_protocol(
        self, item: pytest.Item, nextitem: pytest.Item | None
    ) -> bool:
        mod_stem = pathlib.Path(str(item.fspath)).stem
        slug, base_path = _match_baseline(self.baseline_index, mod_stem, item.name)
        safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", slug)

        # Reset rc cleanly before each test
        mp.rc.reset()
        mp.rc["cycle"] = "default"

        # Prepare fixture args (e.g., rng, parametrized values)
        funcargs: dict[str, Any] = {}
        callspec = getattr(item, "callspec", None)
        if callspec is not None:
            funcargs.update(callspec.params)

        fn = item.obj
        import inspect

        sig = inspect.signature(fn)
        skip_reason: str | None = None
        for pname in sig.parameters:
            if pname in funcargs:
                continue
            if pname == "rng":
                funcargs["rng"] = np.random.default_rng(SEED)
            elif pname == "basemap_backend":
                skip_reason = "basemap optional backend excluded"
            elif pname == "monkeypatch":
                from _pytest.monkeypatch import MonkeyPatch

                funcargs["monkeypatch"] = MonkeyPatch()
            elif pname == "tmp_path":
                import tempfile

                funcargs["tmp_path"] = pathlib.Path(tempfile.mkdtemp(prefix="mp186_"))

        rec: dict[str, Any] = {
            "module": mod_stem,
            "item": item.name,
            "slug": slug,
            "baseline": str(base_path) if base_path else None,
        }

        if skip_reason is not None:
            rec["status"] = "SKIP"
            rec["error_type"] = "Skipped"
            rec["error"] = skip_reason
            self.records.append(rec)
            return True

        t0 = time.perf_counter()
        mp_obj = funcargs.get("monkeypatch")
        try:
            res = fn(**{k: v for k, v in funcargs.items() if k in sig.parameters})
            fig = res
            if hasattr(res, "figure") and not hasattr(res, "to_png"):
                fig = res.figure
            elif isinstance(res, (tuple, list)) and res and hasattr(res[0], "to_png"):
                fig = res[0]
            if fig is None or not hasattr(fig, "to_png"):
                raise TypeError(
                    f"Test returned {type(res).__name__} (expected Plotato Figure with to_png())"
                )
            png_bytes = fig.to_png()
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            out_png = self.out_dir / f"{safe_name}_mp.png"
            out_png.write_bytes(png_bytes)
            metrics = _compute_image_metrics(png_bytes, base_path)
            rec.update(
                {
                    "status": "OK",
                    "render_ms": round(elapsed_ms, 2),
                    "mp_png": str(out_png),
                    **metrics,
                }
            )
        except pytest.skip.Exception as exc:
            rec["status"] = "SKIP"
            rec["error_type"] = "Skipped"
            rec["error"] = str(exc)
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            tb_lines = traceback.format_exception(type(exc), exc, exc.__traceback__)
            rec.update(
                {
                    "status": "FAIL",
                    "render_ms": round(elapsed_ms, 2),
                    "error_type": type(exc).__name__,
                    "error": str(exc).splitlines()[0] if str(exc) else repr(exc),
                    "traceback_tail": "".join(tb_lines[-4:]),
                }
            )
        finally:
            if mp_obj is not None:
                mp_obj.undo()
            try:
                mp.close("all")
            except Exception:
                pass
            mp.rc.reset()

        self.records.append(rec)
        return True


def main(argv: list[str] | None = None) -> int:
    _install_ultraplot_alias()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    baseline_index = _build_baseline_index()

    plugin = Plotato186Plugin(baseline_index, OUT_DIR)
    test_paths = [str(ULTRAPLOT_TESTS_DIR / f) for f in TEST_FILES]
    extra_args = list(argv) if argv is not None else sys.argv[1:]
    pytest_args = ["--noconftest", "-q", "--tb=no", "-p", "no:mpl", *extra_args, *test_paths]
    pytest.main(pytest_args, plugins=[plugin])

    recs = plugin.records
    ok = [r for r in recs if r["status"] == "OK"]
    fail = [r for r in recs if r["status"] == "FAIL"]
    skip = [r for r in recs if r["status"] == "SKIP"]
    matched_baselines = sum(1 for r in recs if r.get("baseline") is not None)
    ok_with_baseline = sum(1 for r in ok if r.get("baseline") is not None)

    by_mod: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"ok": 0, "fail": 0, "skip": 0}
    )
    for r in recs:
        by_mod[r["module"]][r["status"].lower()] += 1

    err_counts = collections.Counter(
        f"{r['error_type']}: {r['error'][:100]}" for r in fail
    )

    summary = {
        "total_collected": len(recs),
        "total_official_baselines": len(baseline_index),
        "matched_baselines": matched_baselines,
        "ok": len(ok),
        "ok_with_baseline": ok_with_baseline,
        "fail": len(fail),
        "skip": len(skip),
        "mean_ssim_ok": round(
            float(np.mean([r["ssim"] for r in ok if "ssim" in r])), 4
        )
        if any("ssim" in r for r in ok)
        else None,
        "median_ms_ok": round(
            float(np.median([r["render_ms"] for r in ok])), 2
        )
        if ok
        else None,
        "by_module": dict(by_mod),
        "top_errors": err_counts.most_common(30),
        "records": recs,
    }
    report_path = OUT_DIR / "report.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n================ ULTRAPLOT 186-TEST DIRECT HARNESS ================")
    print(
        f"Collected: {len(recs)} (matched baselines: {matched_baselines}/{len(baseline_index)}) | "
        f"OK: {len(ok)} | FAIL: {len(fail)} | SKIP: {len(skip)}"
    )
    if summary["mean_ssim_ok"] is not None:
        print(
            f"OK Mean SSIM: {summary['mean_ssim_ok']:.4f} | Median Render: {summary['median_ms_ok']:.2f} ms"
        )
    print("\nBy Module:")
    for mod in sorted(by_mod):
        c = by_mod[mod]
        tot = c["ok"] + c["fail"] + c["skip"]
        print(f"  {mod:28s}: {c['ok']:2d}/{tot:2d} OK  (fail={c['fail']:2d}, skip={c['skip']:2d})")

    print("\nTop 25 Failure Signatures:")
    for sig_str, cnt in err_counts.most_common(25):
        print(f"  [{cnt:2d}x] {sig_str}")
    print(f"\nReport written to: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
