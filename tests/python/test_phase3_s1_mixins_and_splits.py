"""Regression tests for mixin inheritance, function splits, and _plotato.pyi stub."""

from __future__ import annotations

import ast
import inspect
import pickle
import subprocess
import sys
from pathlib import Path

import plotato as plt
import pytest
from plotato import _axes_1d, _axes_format, _axes_helpers
from plotato._axes_1d import _Axes1DMixin
from plotato._axes_2d import _Axes2DMixin
from plotato._axes_bars import _AxesBarsMixin
from plotato._axes_format import _AxesFormatMixin
from plotato._axes_geo_bio import _AxesGeoBioMixin
from plotato._axes_guides import _AxesGuidesMixin
from plotato._axes_stats import _AxesStatsMixin
from plotato._figure_export import _FigureExportMixin
from plotato._figure_guides import _FigureGuidesMixin
from plotato._figure_interactive import _FigureInteractiveMixin
from plotato._layers3d import _AxesLayers3DMixin
from plotato.axes import Axes, Mappable
from plotato.extra_plots import ClassicSankeyDiagram, SankeyDiagram
from plotato.figure import AxesGrid, Figure, Proj


def test_axes_and_figure_use_normal_class_inheritance_mro() -> None:
    """Axes and Figure inherit directly from their mixins without re-binding."""
    expected_axes_mixins = (
        _Axes1DMixin,
        _AxesBarsMixin,
        _Axes2DMixin,
        _AxesLayers3DMixin,
        _AxesStatsMixin,
        _AxesGeoBioMixin,
        _AxesFormatMixin,
        _AxesGuidesMixin,
    )
    assert Axes.__mro__[0] is Axes
    assert Axes.__mro__[1] is _Axes1DMixin
    assert Axes.__mro__[-1] is object
    assert Axes.__bases__ == (
        _Axes1DMixin,
        _AxesBarsMixin,
        _Axes2DMixin,
        _AxesStatsMixin,
        _AxesGeoBioMixin,
        _AxesFormatMixin,
        _AxesGuidesMixin,
    )
    axes_positions = [Axes.__mro__.index(cls) for cls in expected_axes_mixins]
    assert axes_positions == sorted(axes_positions)
    for base in Axes.__mro__[1:-1]:
        assert base.__name__.startswith("_Axes"), f"Unexpected Axes MRO class: {base}"
        assert base.__module__.startswith("plotato.")

    expected_figure_mixins = (
        _FigureGuidesMixin,
        _FigureExportMixin,
        _FigureInteractiveMixin,
    )
    assert Figure.__mro__[0] is Figure
    assert Figure.__mro__[-1] is object
    figure_positions = [Figure.__mro__.index(cls) for cls in expected_figure_mixins]
    assert figure_positions == sorted(figure_positions)
    for base in Figure.__mro__[1:-1]:
        assert base.__name__.startswith("_Figure"), (
            f"Unexpected Figure MRO class: {base}"
        )
        assert base.__module__.startswith("plotato.")
    assert Axes.__module__ == "plotato.axes"
    assert Figure.__module__ == "plotato.figure"
    assert Mappable.__module__ == "plotato.axes"
    assert Proj.__module__ == "plotato.figure"
    assert AxesGrid.__module__ == "plotato.figure"
    assert SankeyDiagram.__module__ == "plotato.extra_plots"
    assert ClassicSankeyDiagram.__module__ == "plotato.extra_plots"


def test_rebind_helpers_removed_from_axes_helpers() -> None:
    """Fragile dynamic function re-binding helpers must not exist in _axes_helpers."""
    for removed in (
        "_rebind_code_qualname",
        "_rebind_function",
        "_rebind_descriptor",
        "_attach_mixin_members",
        "_rebind_module_objects",
    ):
        assert not hasattr(_axes_helpers, removed), (
            f"{removed} should be removed from plotato._axes_helpers"
        )


def test_axes_public_method_parity_and_signatures() -> None:
    """Every public Axes and Figure method resolves with a valid signature."""
    required_axes_methods = {
        "plot",
        "scatter",
        "bar",
        "barh",
        "fill_between",
        "imshow",
        "pcolormesh",
        "contour",
        "contourf",
        "hist",
        "boxplot",
        "violinplot",
        "format",
        "legend",
        "colorbar",
        "panel",
        "inset",
        "twinx",
        "twiny",
        "annotate",
        "text",
        "coastlines",
        "kaplan_meier",
        "plot_surface",
    }
    public_axes = {
        name for name, _ in inspect.getmembers(Axes) if not name.startswith("_")
    }
    missing = required_axes_methods - public_axes
    assert not missing, f"Missing expected public Axes attributes: {sorted(missing)}"

    for cls in (Axes, Figure):
        for name, member in inspect.getmembers(cls):
            if name.startswith("_"):
                continue
            if isinstance(member, property):
                assert member.fget is not None
                inspect.signature(member.fget)
            elif callable(member):
                inspect.signature(member)


def test_monkeypatching_mixin_module_affects_axes_methods(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixin methods keep their own globals so monkeypatching mixin modules works."""
    called: list[str] = []
    orig_parse = _axes_1d._parse_mpl_fmt

    def _spy_parse(fmt: str) -> tuple[str | None, str | None, str | None]:
        called.append(fmt)
        return orig_parse(fmt)

    monkeypatch.setattr(_axes_1d, "_parse_mpl_fmt", _spy_parse)

    fig, ax = plt.subplots()
    ax.plot([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], "ro--")
    assert called == ["ro--"]

    fmt_called: list[object] = []
    orig_coerce = _axes_format._coerce_single_color

    def _spy_coerce(val: object) -> object:
        fmt_called.append(val)
        return orig_coerce(val)

    monkeypatch.setattr(_axes_format, "_coerce_single_color", _spy_coerce)
    ax.format(facecolor="#f8f9fa")
    assert "#f8f9fa" in fmt_called


def test_public_reexported_classes_pickle_roundtrip() -> None:
    """Re-exported public helper classes round-trip cleanly through pickle."""
    p = Proj("robinson", lon_0=15.0)
    p2 = pickle.loads(pickle.dumps(p))
    assert type(p2) is Proj
    assert p2 == p

    m = Mappable("viridis", 0.0, 1.0, 0)
    m2 = pickle.loads(pickle.dumps(m))
    assert type(m2) is Mappable
    assert (m2.colormap, m2.vmin, m2.vmax, m2.axes_id) == ("viridis", 0.0, 1.0, 0)


def test_clean_import_in_fresh_subprocess() -> None:
    """Importing plotato.axes and plotato.figure works in a fresh interpreter."""
    code = (
        "import plotato as plt, plotato.axes as a, plotato._axes_helpers as h; "
        "assert not hasattr(h, '_rebind_function'); "
        "assert a.Axes.__mro__[1].__name__ == '_Axes1DMixin'; "
        "fig, ax = plt.subplots(); "
        "ax.plot([0, 1], [0, 1]); "
        "assert '<svg' in fig.to_svg()"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Subprocess failed:\n{proc.stderr}"


def test_format_plot_scatter_decomposition_preserves_behavior() -> None:
    """Decomposed format(), plot(), and scatter() preserve signatures and edge cases."""
    fmt_sig = inspect.signature(Axes.format)
    assert "extra_format_kwargs" in fmt_sig.parameters
    assert "title" in fmt_sig.parameters and "xlim" in fmt_sig.parameters

    fig, axs = plt.subplots(ncols=2)
    # plot() and scatter() rasterize=True share datashade kwarg validation
    with pytest.raises(
        TypeError, match=r"plot\(\.\.\., rasterize=True\) got unexpected"
    ):
        axs[0].plot([0.0, 1.0], [0.0, 1.0], rasterize=True, bogus_opt=1)
    with pytest.raises(
        TypeError, match=r"scatter\(\.\.\., rasterize=True\) got unexpected"
    ):
        axs[1].scatter([0.0, 1.0], [0.0, 1.0], rasterize=True, bogus_opt=1)

    m_line = axs[0].plot([0.0, 1.0, 2.0], [0.0, 2.0, 1.0], rasterize=True, nx=32, ny=32)
    m_pts = axs[1].scatter(
        [0.0, 1.0, 2.0],
        [1.0, 0.5, 2.0],
        c=[1.0, 2.0, 3.0],
        rasterize=True,
        nx=32,
        ny=32,
    )
    assert isinstance(m_line, Mappable)
    assert isinstance(m_pts, Mappable)

    with pytest.raises(TypeError, match="totally_unknown_fmt_key"):
        axs[0].format(title="Decomposed", xlim=(0.0, 2.0), totally_unknown_fmt_key=True)
    axs[0].format(title="Decomposed", xlim=(0.0, 2.0))
    assert axs[0].get_title() == "Decomposed"
    assert "<svg" in fig.to_svg()


def test_plotato_pyi_stub_syntax_and_symbol_parity() -> None:
    """_plotato.pyi is valid AST and covers every compiled _plotato symbol."""
    import plotato._plotato as ext

    pkg_dir = Path(plt.__file__).resolve().parent
    py_typed = pkg_dir / "py.typed"
    pyi_path = pkg_dir / "_plotato.pyi"
    assert py_typed.is_file(), "py.typed marker must remain present"
    assert pyi_path.is_file(), "_plotato.pyi type stub must exist"

    tree = ast.parse(pyi_path.read_text(encoding="utf-8"), filename=str(pyi_path))

    stub_funcs = {
        node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
    }
    stub_classes = {
        node.name: node for node in tree.body if isinstance(node, ast.ClassDef)
    }
    assert "FigureHandle" in stub_classes

    ext_funcs = {
        name
        for name in dir(ext)
        if not name.startswith("__") and not inspect.isclass(getattr(ext, name))
    }
    missing_funcs = ext_funcs - set(stub_funcs)
    extra_funcs = set(stub_funcs) - ext_funcs
    assert not missing_funcs, (
        f"Missing module functions in _plotato.pyi: {sorted(missing_funcs)}"
    )
    assert not extra_funcs, (
        f"Stale module functions in _plotato.pyi: {sorted(extra_funcs)}"
    )

    fh_cls_node = stub_classes["FigureHandle"]
    stub_fh_members = {
        node.name: node
        for node in fh_cls_node.body
        if isinstance(node, ast.FunctionDef)
    }
    ext_fh_members = {
        name for name in dir(ext.FigureHandle) if not name.startswith("__")
    }
    missing_fh = ext_fh_members - set(stub_fh_members)
    extra_fh = (set(stub_fh_members) - {"__init__"}) - ext_fh_members
    assert not missing_fh, (
        f"Missing FigureHandle members in _plotato.pyi: {sorted(missing_fh)}"
    )
    assert not extra_fh, (
        f"Stale FigureHandle members in _plotato.pyi: {sorted(extra_fh)}"
    )

    # Spot-check parameter parity on key methods and module functions
    assert any(a.arg == "axes_id" for a in stub_fh_members["add_line"].args.args)
    assert any(a.arg == "axes_id" for a in stub_fh_members["format_axes"].args.args)
    assert any(a.arg == "dpi" for a in stub_fh_members["to_png"].args.args)
    assert stub_funcs["version"].returns is not None
    assert ast.unparse(stub_funcs["version"].returns) == "str"
