"""Tests for PEP 562 lazy importing and minimal startup footprint on `import plotato`."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_fresh_python(
    code: str, *, env: dict[str, str] | None = None, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
        env=run_env,
        cwd=str(cwd) if cwd is not None else None,
    )


def test_import_plotato_skips_heavy_and_optional_modules() -> None:
    """Fresh `import plotato` must not eagerly load optional third-party or heavy submodules."""
    forbidden = [
        "IPython",
        "matplotlib",
        "PIL",
        "numpy",
        "plotato.demos",
        "plotato.animation",
        "plotato.external",
        "plotato.extra_plots",
        "plotato.plot3d",
        "plotato.ternary",
        "plotato.viewer",
        "plotato.figure",
        "plotato.axes",
        "plotato.scales",
        "plotato.tickers",
        "plotato.legends",
        "plotato.magic",
        "plotato.rc",
        "plotato.deprecations",
        "plotato.rosti",
    ]
    code = (
        "import json, sys\n"
        "import plotato\n"
        f"forbidden = {forbidden!r}\n"
        "loaded = [m for m in forbidden if m in sys.modules]\n"
        "print(json.dumps({'loaded': loaded, 'version': plotato.__version__}))\n"
    )
    proc = _run_fresh_python(code, env={"PLOTATO_NO_RC": "1"})
    payload = json.loads(proc.stdout)
    assert payload["loaded"] == [], f"Unexpectedly eager modules: {payload['loaded']}"
    assert isinstance(payload["version"], str) and payload["version"]


def test_lazy_symbols_load_on_demand_and_cache() -> None:
    """Accessing lazy top-level symbols loads their defining submodule on demand and caches them."""
    cases = [
        ("rc", "plotato.rc"),
        ("warn_deprecated", "plotato.deprecations"),
        ("show_cmaps", "plotato.demos"),
        ("FuncAnimation", "plotato.animation"),
        ("from_matplotlib", "plotato.external"),
        ("bar3d", "plotato.plot3d"),
        ("barycentric_to_cartesian", "plotato.ternary"),
        ("Robinson", "plotato.figure"),
        ("LinearScale", "plotato.scales"),
        ("AutoLocator", "plotato.tickers"),
        ("LegendEntry", "plotato.legends"),
    ]
    code = (
        "import json, sys\n"
        "import plotato as plt\n"
        f"cases = {cases!r}\n"
        "results = []\n"
        "for sym, mod_name in cases:\n"
        "    cached_before = sym in plt.__dict__\n"
        "    obj1 = getattr(plt, sym)\n"
        "    cached_after = sym in plt.__dict__\n"
        "    obj2 = getattr(plt, sym)\n"
        "    results.append({\n"
        "        'sym': sym,\n"
        "        'cached_before': cached_before,\n"
        "        'cached_after': cached_after,\n"
        "        'same_obj': obj1 is obj2,\n"
        "        'mod_loaded': mod_name in sys.modules,\n"
        "    })\n"
        "print(json.dumps(results))\n"
    )
    proc = _run_fresh_python(code, env={"PLOTATO_NO_RC": "1"})
    for row in json.loads(proc.stdout):
        assert row["cached_before"] is False, f"{row['sym']} was already cached"
        assert row["cached_after"] is True, f"{row['sym']} was not cached after access"
        assert row["same_obj"] is True, f"{row['sym']} returned a different object"
        assert row["mod_loaded"] is True, f"{row['sym']} did not load its module"


def test_dir_all_and_from_imports_and_unknown_attr() -> None:
    """`dir(plotato)` exposes all `__all__` symbols and `from plotato import ...` works."""
    code = (
        "import json\n"
        "import plotato as plt\n"
        "d = set(dir(plt))\n"
        "missing_from_dir = [name for name in plt.__all__ if name not in d]\n"
        "from plotato import subplots, Colormap, show_cmaps, backends\n"
        "assert callable(subplots)\n"
        "assert callable(Colormap)\n"
        "assert callable(show_cmaps)\n"
        "assert hasattr(backends, 'list_backends')\n"
        "assert plt.SubplotGrid is plt.AxesGrid\n"
        "print(json.dumps({'missing': missing_from_dir, 'count': len(plt.__all__)}))\n"
    )
    proc = _run_fresh_python(code, env={"PLOTATO_NO_RC": "1"})
    payload = json.loads(proc.stdout)
    assert payload["missing"] == []
    assert payload["count"] > 150

    import plotato as plt

    with pytest.raises(AttributeError, match="no attribute"):
        _ = getattr(plt, "_definitely_not_a_plotato_symbol_xyz")


def test_shadowed_submodules_keep_callable_exports() -> None:
    """Importing `plotato.figure` or `plotato.units` must never shadow `plt.figure()` or `plt.units()`."""
    code = (
        "import plotato as plt\n"
        "from plotato.figure import _GEO_PROJECTION_ALIASES\n"
        "assert _GEO_PROJECTION_ALIASES\n"
        "assert callable(plt.figure)\n"
        "assert callable(plt.subplots)\n"
        "assert callable(plt.legend._resolve_country_geometry)\n"
        "_ = plt.arange(0, 2, 1)\n"
        "assert callable(plt.units)\n"
        "assert plt.units('1in', dest='pt') == 72.0\n"
    )
    _run_fresh_python(code, env={"PLOTATO_NO_RC": "1"})


def test_rc_backend_sync_and_ipython_auto_magic_on_import(tmp_path: Path) -> None:
    """`import plotato` still loads `plotatorc`, syncs `backend`, and hooks active IPython shells."""
    rc_file = tmp_path / "plotatorc"
    rc_file.write_text("backend: svg\nfont.size: 11.5\n", encoding="utf-8")

    code_rc = (
        "import json\n"
        "import plotato as plt\n"
        "print(json.dumps({\n"
        "    'rc_font': plt.rc['font.size'],\n"
        "    'rc_backend': plt.rc['backend'],\n"
        "    'fig_backend': plt.get_backend(),\n"
        "}))\n"
    )
    env = {"PLOTATORC": str(rc_file), "PLOTATO_NO_RC": "0"}
    proc_rc = _run_fresh_python(code_rc, env=env, cwd=tmp_path)
    data = json.loads(proc_rc.stdout)
    assert data["rc_font"] == 11.5
    assert data["rc_backend"] == "svg"
    assert data["fig_backend"] == "svg"

    code_ipy = (
        "import json, sys, types\n"
        "registered = {}\n"
        "class FakeShell:\n"
        "    def register_magic_function(self, fn, magic_kind='line', magic_name=''):\n"
        "        registered[f'{magic_kind}:{magic_name}'] = fn.__name__\n"
        "fake_ip = types.ModuleType('IPython')\n"
        "fake_ip.get_ipython = lambda: FakeShell()\n"
        "sys.modules['IPython'] = fake_ip\n"
        "import plotato\n"
        "print(json.dumps({\n"
        "    'registered': registered,\n"
        "    'figure_loaded': 'plotato.figure' in sys.modules,\n"
        "}))\n"
    )
    proc_ipy = _run_fresh_python(code_ipy, env={"PLOTATO_NO_RC": "1"})
    ipy_data = json.loads(proc_ipy.stdout)
    assert ipy_data["registered"] == {"line:plotato": "handle_plotato_magic"}
    assert ipy_data["figure_loaded"] is False
