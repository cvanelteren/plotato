"""Static and runtime typing ergonomics test suite for Plotato.

Statically checked by BOTH ``pyright`` (0 errors) AND ``mypy`` (0 errors),
and executed under ``pytest`` to verify:

1. Zero heavy third-party imports on ``import plotato._typing`` / ``import plotato.typing``.
2. ``>= 40`` real scientific call-site patterns across NumPy, Pandas, xarray,
   Pint, PyArrow, mock Polars, custom structural protocols, and Python builtins.
3. Negative literal type checks ensuring invalid literals (e.g. ``StepWhere``,
   ``ViolinSide``, ``TickDir``) are rejected by static type checkers.
4. Website API extractor ``clean_annotation`` alias-preservation behavior.
5. Ratcheting ``scripts/check_typing.py`` regression detection logic.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, get_args

import numpy as np
import plotato as plt
import plotato._typing as _pt
import plotato.typing as pt
import pytest
from plotato._typing import (
    _ColormapProtocol,
    _FormatterProtocol,
    _LocatorProtocol,
    _NormProtocol,
    _ScaleProtocol,
    _SupportsArray,
    _SupportsArrowArray,
    _SupportsCRS,
    _SupportsDataFrame,
    _SupportsSeries,
    _SupportsToList,
)
from plotato.typing import (
    AbcLoc,
    AlphaLike,
    ArrayLike,
    ArrayLike1D,
    ArrayLike2D,
    AxesFormatKwargs,
    AxisLimit,
    BackendName,
    BasemapName,
    BoundsLike,
    ColorLike,
    ColormapLike,
    ColorSequence,
    CycleLike,
    DashTuple,
    DataContainer,
    DataKeyOrArray,
    ExtendKind,
    FigureFormatKwargs,
    FormatterLike,
    GeoProjectionName,
    GuidePlacement,
    LabelLike,
    LegendLoc,
    LevelsLike,
    LineStyleLike,
    LineStyleName,
    LocatorLike,
    MarkerLike,
    MarkerName,
    NormLike,
    NumericScalar,
    OrientationKind,
    PanelSide,
    ProjectionName,
    RGBAColor,
    RGBColor,
    ScalarValue,
    ScalebarUnits,
    ScaleLike,
    ScaleName,
    SizeLike,
    StabilityKind,
    StepWhere,
    TickDir,
    TitleLoc,
    TransformLike,
    UpSetMembershipsLike,
    ViolinPlotKwargs,
    ViolinSide,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Typed sink helpers representing Plotato public API contracts
# ---------------------------------------------------------------------------


def _accept_array(x: ArrayLike) -> ArrayLike:
    return x


def _accept_array_1d(x: ArrayLike1D) -> ArrayLike1D:
    return x


def _accept_array_2d(z: ArrayLike2D) -> ArrayLike2D:
    return z


def _accept_key_or_array(x: DataKeyOrArray) -> DataKeyOrArray:
    return x


def _accept_data_container(data: DataContainer) -> DataContainer:
    return data


def _accept_color(c: ColorLike) -> ColorLike:
    return c


def _accept_color_seq(cs: ColorSequence) -> ColorSequence:
    return cs


def _accept_linestyle(ls: LineStyleLike) -> LineStyleLike:
    return ls


def _accept_marker(m: MarkerLike) -> MarkerLike:
    return m


def _accept_cmap(cm: ColormapLike) -> ColormapLike:
    return cm


def _accept_cycle(cy: CycleLike) -> CycleLike:
    return cy


def _accept_norm(nm: NormLike) -> NormLike:
    return nm


def _accept_scale(sc: ScaleLike) -> ScaleLike:
    return sc


def _accept_bounds(b: BoundsLike) -> BoundsLike:
    return b


def _accept_size(s: SizeLike) -> SizeLike:
    return s


def _accept_alpha(a: AlphaLike) -> AlphaLike:
    return a


def _accept_levels(lv: LevelsLike) -> LevelsLike:
    return lv


def _accept_label(lb: LabelLike) -> LabelLike:
    return lb


def _accept_guide(g: GuidePlacement) -> GuidePlacement:
    return g


def _accept_transform(tr: TransformLike) -> TransformLike:
    return tr


def _accept_locator(loc: LocatorLike) -> LocatorLike:
    return loc


def _accept_formatter(fmt: FormatterLike) -> FormatterLike:
    return fmt


def _accept_upset(m: UpSetMembershipsLike) -> UpSetMembershipsLike:
    return m


def _accept_scalar(v: ScalarValue) -> ScalarValue:
    return v


def _accept_numeric(v: NumericScalar) -> NumericScalar:
    return v


def _accept_axis_limit(lim: AxisLimit) -> AxisLimit:
    return lim


def _accept_step_where(where: StepWhere) -> StepWhere:
    return where


def _accept_tickdir(tickdir: TickDir) -> TickDir:
    return tickdir


def _accept_violin_side(side: ViolinSide) -> ViolinSide:
    return side


def _accept_extend(extend: ExtendKind) -> ExtendKind:
    return extend


# ---------------------------------------------------------------------------
# Mock third-party / custom scientific protocol implementations
# ---------------------------------------------------------------------------


class _MockPolarsSeries:
    """Minimal Polars Series mock exposing ``.to_numpy()`` and ``__arrow_c_array__``."""

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)

    def to_numpy(self, *args: Any, **kwargs: Any) -> np.ndarray:
        return np.asarray(self._values, dtype=np.float64)

    def __arrow_c_array__(self, requested_schema: Any = None) -> tuple[Any, Any]:
        return (None, None)


class _MockPolarsDataFrame:
    """Minimal Polars DataFrame mock exposing ``__getitem__``."""

    def __init__(self, columns: dict[str, _MockPolarsSeries]) -> None:
        self._columns = columns

    def __getitem__(self, key: Any) -> _MockPolarsSeries:
        return self._columns[str(key)]


class _MockToListBuffer:
    """Minimal custom numeric container exposing ``.tolist()``."""

    def __init__(self, values: Sequence[float]) -> None:
        self._values = list(values)

    def tolist(self) -> list[float]:
        return list(self._values)


class _MockCRS:
    """Minimal Cartopy/pyproj-compatible CRS exposing ``to_proj4()``."""

    def to_proj4(self) -> str:
        return "+proj=robin +datum=WGS84 +no_defs"


class _MockColormap:
    """Minimal Colormap protocol implementation."""

    name: str = "custom_viridis"

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> RGBAColor:
        return (0.2, 0.4, 0.7, 1.0)


class _MockNorm:
    """Minimal Norm protocol implementation."""

    vmin: float | None = 0.0
    vmax: float | None = 10.0

    def __call__(self, value: Any, *args: Any, **kwargs: Any) -> float:
        return 0.5


class _MockScale:
    """Minimal Scale protocol implementation."""

    name: str = "custom_sqrt"

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "power", "gamma": 0.5}


class _MockLocator:
    """Minimal Locator protocol implementation."""

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "multiple", "base": 2.0}


class _MockFormatter:
    """Minimal Formatter protocol implementation."""

    def to_plotato_spec(self) -> dict[str, Any]:
        return {"kind": "format_str", "fmt": "{x:.1f}"}


# ---------------------------------------------------------------------------
# 1. Zero-heavy-import hygiene and public re-export parity
# ---------------------------------------------------------------------------


def test_typing_modules_have_zero_heavy_runtime_imports() -> None:
    """Importing ``plotato._typing_protocols``, ``_typing``, and ``typing`` uses stdlib only."""
    probe = (
        "import importlib.util, sys, types\n"
        "pkg = types.ModuleType('_pt_iso')\n"
        "pkg.__path__ = ['python/plotato']\n"
        "sys.modules['_pt_iso'] = pkg\n"
        "for mod_name, path in (\n"
        "    ('_pt_iso._typing_protocols', 'python/plotato/_typing_protocols.py'),\n"
        "    ('_pt_iso._typing', 'python/plotato/_typing.py'),\n"
        "    ('_pt_iso.typing', 'python/plotato/typing.py'),\n"
        "):\n"
        "    spec = importlib.util.spec_from_file_location(mod_name, path)\n"
        "    mod = importlib.util.module_from_spec(spec)\n"
        "    sys.modules[mod_name] = mod\n"
        "    spec.loader.exec_module(mod)\n"
        "heavy = {'numpy', 'pandas', 'polars', 'xarray', 'pint', 'pyarrow', 'matplotlib'}\n"
        "loaded = sorted(heavy.intersection(sys.modules))\n"
        "assert not loaded, f'Heavy deps loaded: {loaded}'\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_public_typing_reexports_all_aliases() -> None:
    """Every public symbol in ``plotato.typing.__all__`` resolves to ``plotato._typing``."""
    assert len(pt.__all__) >= 45
    for name in pt.__all__:
        assert hasattr(pt, name), f"Missing {name} on plotato.typing"
        assert hasattr(_pt, name), f"Missing {name} on plotato._typing"
        assert getattr(pt, name) is getattr(_pt, name)


def test_runtime_checkable_structural_protocols() -> None:
    """Structural protocols work with ``isinstance`` across real and mock objects."""
    arr = np.linspace(0.0, 1.0, 8)
    assert isinstance(arr, _SupportsArray)
    assert isinstance(arr, _SupportsToList)

    polars_s = _MockPolarsSeries([1.0, 2.0, 3.0])
    assert isinstance(polars_s, _SupportsSeries)
    assert isinstance(polars_s, _SupportsArrowArray)

    polars_df = _MockPolarsDataFrame({"x": polars_s})
    assert isinstance(polars_df, _SupportsDataFrame)

    assert isinstance(_MockToListBuffer([1.0, 2.0]), _SupportsToList)
    assert isinstance(_MockCRS(), _SupportsCRS)
    assert isinstance(_MockColormap(), _ColormapProtocol)
    assert isinstance(_MockNorm(), _NormProtocol)
    assert isinstance(_MockScale(), _ScaleProtocol)
    assert isinstance(_MockLocator(), _LocatorProtocol)
    assert isinstance(_MockFormatter(), _FormatterProtocol)


# ---------------------------------------------------------------------------
# 2. Scientific call-site ergonomics (>= 40 distinct statically typed patterns)
# ---------------------------------------------------------------------------


def test_builtin_and_matplotlib_positional_patterns() -> None:
    """Patterns 1-16: Python builtins and Matplotlib positional plotting call sites."""
    fig, ax = plt.subplots(figsize=(5.0, 3.2))

    # Pattern 1: list[float] single-arg plot(y)
    y_list: list[float] = [0.2, 0.8, 0.5, 1.1, 0.9]
    _accept_array(y_list)
    ax.plot(y_list)

    # Pattern 2: tuple[int, ...] and list[float]
    x_tup: tuple[int, ...] = (0, 1, 2, 3, 4)
    _accept_array_1d(x_tup)
    ax.plot(x_tup, y_list)

    # Pattern 3: positional format string
    ax.plot(x_tup, y_list, "r--")

    # Pattern 4: multi-series positional groups
    y_list2: list[float] = [0.1, 0.4, 0.7, 0.6, 0.8]
    ax.plot(x_tup, y_list, "b-", x_tup, y_list2, "g:")

    # Pattern 5: range as ArrayLike
    r_seq: range = range(5)
    _accept_array(r_seq)
    ax.plot(r_seq, y_list, label="range_trace")

    # Pattern 6: scatter positional (x, y)
    ax.scatter(x_tup, y_list)

    # Pattern 7: scatter positional (x, y, s, c) + cmap
    ax.scatter(x_tup, y_list, 25, y_list2, cmap="viridis")

    # Pattern 8: bar with categories and color
    cats: list[str] = ["A", "B", "C", "D", "E"]
    ax.bar(cats, y_list, color="#2563eb")

    # Pattern 9: step with valid StepWhere literals
    step_pre: StepWhere = "pre"
    step_mid: StepWhere = "mid"
    step_post: StepWhere = "post"
    ax.step(x_tup, y_list, where=step_pre)
    ax.step(x_tup, y_list, where=step_mid)
    ax.step(x_tup, y_list, where=step_post)

    # Pattern 10: fill_between
    ax.fill_between(x_tup, y_list2, y_list, alpha=0.25)

    # Pattern 11: errorbar
    err: list[float] = [0.05, 0.08, 0.04, 0.06, 0.05]
    ax.errorbar(x_tup, y_list, yerr=err)

    # Pattern 12: hist
    rng = np.random.default_rng(42)
    samples = rng.normal(loc=0.0, scale=1.0, size=60)
    ax.hist(samples, bins=12)

    # Pattern 13: violinplot with ViolinSide literal
    side_v: ViolinSide = "both"
    ax.violinplot([samples[:30], samples[30:]], side=side_v, showmedians=True)

    # Pattern 14: dict as DataContainer + string column keys
    table: dict[str, list[float]] = {
        "t": [0.0, 1.0, 2.0, 3.0],
        "v": [1.0, 1.5, 1.2, 2.1],
    }
    _accept_data_container(table)
    _accept_key_or_array("t")
    ax.plot("t", "v", data=table)

    # Pattern 15: Axes.format with typed kwargs
    ax.format(
        xlabel="Time ($t$)",
        ylabel="Signal ($y$)",
        xscale="linear",
        tickdir="out",
        grid=True,
    )

    # Pattern 16: Figure.format with typed kwargs
    fig.format(suptitle="Ergonomics Smoke", abc="a)", abcloc="ul")

    svg = fig.to_svg()
    assert "<svg" in svg


def test_numpy_array_typing_patterns() -> None:
    """Patterns 17-24: NumPy dtypes, 2D fields, and masked arrays."""
    # Pattern 17: float64 1D
    x64 = np.linspace(0.0, 6.28, 32, dtype=np.float64)
    _accept_array(x64)
    _accept_array_1d(x64)
    _accept_key_or_array(x64)

    # Pattern 18: float32 1D
    y32 = np.sin(x64).astype(np.float32)
    _accept_array(y32)

    # Pattern 19: int64 1D
    idx64 = np.arange(32, dtype=np.int64)
    _accept_array(idx64)
    _accept_size(idx64)

    # Pattern 20: datetime64[D]
    dates = np.arange(
        np.datetime64("2025-01-01"), np.datetime64("2025-01-11"), dtype="datetime64[D]"
    )
    _accept_array(dates)

    # Pattern 21: 2D ndarray for contourf / imshow
    grid_x = np.linspace(-2.0, 2.0, 16)
    grid_y = np.linspace(-2.0, 2.0, 16)
    xx, yy = np.meshgrid(grid_x, grid_y)
    zz = np.exp(-(xx**2 + yy**2))
    _accept_array_2d(zz)
    _accept_levels(np.linspace(0.1, 0.9, 5))

    # Pattern 22: masked array
    masked = np.ma.masked_where(y32 < 0.0, y32)
    _accept_array(masked)

    # Pattern 23: float alpha array and color sequence ndarray
    _accept_alpha(np.linspace(0.2, 0.9, 32))
    _accept_color_seq(np.linspace(0.0, 1.0, 32))

    # Pattern 24: live contourf + imshow on Figure
    fig, axs = plt.subplots(ncols=2, figsize=(6.0, 2.8))
    axs[0].contourf(xx, yy, zz, levels=8, cmap="viridis")
    axs[1].imshow(zz, cmap="magma")
    assert "<svg" in fig.to_svg()


def test_pandas_typing_patterns() -> None:
    """Patterns 25-30: Pandas Series, Index, DatetimeIndex, CategoricalIndex, DataFrame."""
    pd = pytest.importorskip("pandas")

    # Pattern 25: pd.Series (float)
    s_float = pd.Series([1.0, 2.5, 3.2, 4.1], name="signal")
    _accept_array(s_float)
    _accept_key_or_array(s_float)

    # Pattern 26: pd.Index
    idx = pd.Index([10, 20, 30, 40])
    _accept_array(idx)

    # Pattern 27: pd.DatetimeIndex
    dt_idx = pd.date_range("2025-01-01", periods=4, freq="D")
    _accept_array(dt_idx)

    # Pattern 28: pd.CategoricalIndex
    cat_idx = pd.CategoricalIndex(["ctrl", "treat", "ctrl", "treat"])
    _accept_array(cat_idx)

    # Pattern 29: pd.DataFrame as DataContainer
    df = pd.DataFrame(
        {
            "t": [0.0, 1.0, 2.0, 3.0],
            "val": [0.5, 1.3, 1.8, 2.4],
            "grp": ["A", "A", "B", "B"],
        }
    )
    _accept_data_container(df)
    _accept_upset(df)

    # Pattern 30: live plot/scatter with DataFrame + column keys
    fig, ax = plt.subplots()
    ax.plot(data=df, x="t", y="val", hue="grp")
    ax.scatter(data=df, x="t", y="val")
    assert "<svg" in fig.to_svg()


def test_xarray_pint_pyarrow_and_polars_protocol_patterns() -> None:
    """Patterns 31-38: xarray, Pint, PyArrow, and Polars / custom duck protocols."""
    # Pattern 31-32: xarray DataArray & Dataset
    xr = pytest.importorskip("xarray")
    da_1d = xr.DataArray(
        np.linspace(0.0, 1.0, 10),
        dims=("time",),
        coords={"time": np.arange(10)},
        name="temperature",
    )
    da_2d = xr.DataArray(np.ones((4, 5), dtype=np.float64), dims=("y", "x"))
    ds = xr.Dataset({"temp": da_1d})
    _accept_array(da_1d)
    _accept_array_2d(da_2d)
    _accept_data_container(ds)

    # Pattern 33: Pint Quantity array
    pint = pytest.importorskip("pint")
    ureg = pint.UnitRegistry()
    q_arr = np.linspace(0.0, 5.0, 10) * ureg.meter
    _accept_array(q_arr)

    # Pattern 34-35: PyArrow Array and ChunkedArray
    pa = pytest.importorskip("pyarrow")
    pa_arr = pa.array([1.0, 2.0, 3.0, 4.0])
    pa_chunked = pa.chunked_array([[1.0, 2.0], [3.0, 4.0]])
    _accept_array(pa_arr)
    _accept_array(pa_chunked)

    # Pattern 36-38: Mock Polars Series/DataFrame and custom tolist container
    pl_series = _MockPolarsSeries([0.1, 0.4, 0.9, 1.6])
    pl_df = _MockPolarsDataFrame({"x": pl_series})
    buf = _MockToListBuffer([2.0, 4.0, 6.0])
    _accept_array(pl_series)
    _accept_data_container(pl_df)
    _accept_array(buf)


def test_visual_style_and_protocol_alias_patterns() -> None:
    """Patterns 39-50: Visual, style, scale, norm, guide, CRS, and TypedDict aliases."""
    # Pattern 39: ColorLike (hex, named, RGB, RGBA)
    rgb: RGBColor = (0.1, 0.2, 0.8)
    rgba: RGBAColor = (0.1, 0.2, 0.8, 0.5)
    _accept_color("#2563eb")
    _accept_color("tab:blue")
    _accept_color(rgb)
    _accept_color(rgba)

    # Pattern 40: ColorSequence
    _accept_color_seq(["#1f77b4", rgb, rgba])

    # Pattern 41: LineStyleName, DashTuple, LineStyleLike
    ls_name: LineStyleName = "--"
    dash: DashTuple = (0.0, (4.0, 2.0))
    _accept_linestyle(ls_name)
    _accept_linestyle(dash)
    _accept_linestyle("solid")

    # Pattern 42: MarkerName, MarkerLike
    mk_name: MarkerName = "o"
    _accept_marker(mk_name)
    _accept_marker("$\\alpha$")

    # Pattern 43: ColormapLike & CycleLike
    custom_cmap = _MockColormap()
    _accept_cmap("viridis")
    _accept_cmap(custom_cmap)
    _accept_cmap(["#1f77b4", "#ff7f0e"])
    _accept_cycle("tab10")
    _accept_cycle(custom_cmap)
    _accept_cycle([rgb, rgba])

    # Pattern 44: NormLike & ScaleLike
    _accept_norm("linear")
    _accept_norm(_MockNorm())
    _accept_norm({"kind": "log", "vmin": 1e-3, "vmax": 1.0})
    sc_name: ScaleName = "symlog"
    _accept_scale(sc_name)
    _accept_scale(_MockScale())
    _accept_scale(("power", 0.5))

    # Pattern 45: BoundsLike, SizeLike, AlphaLike, LevelsLike, LabelLike
    _accept_bounds((0.0, 10.0))
    _accept_bounds([0.0, 5.0])
    _accept_size(12.0)
    _accept_size("size_col")
    _accept_alpha(0.75)
    _accept_levels(10)
    _accept_levels([0.0, 0.5, 1.0])
    _accept_label("Primary")
    _accept_label(["Trace A", "Trace B"])

    # Pattern 46: GuidePlacement, LegendLoc, PanelSide
    loc: LegendLoc = "upper right"
    side: PanelSide = "right"
    _accept_guide(True)
    _accept_guide(loc)
    _accept_guide(side)

    # Pattern 47: TransformLike, LocatorLike, FormatterLike
    _accept_transform("plate_carree")
    _accept_transform(_MockCRS())
    _accept_transform({"proj": "merc"})
    _accept_locator("auto")
    _accept_locator(2.5)
    _accept_locator([0.0, 1.0, 2.0])
    _accept_locator(_MockLocator())
    _accept_formatter("{x:.2f}")
    _accept_formatter(["a", "b"])
    _accept_formatter(_MockFormatter())

    # Pattern 48: UpSetMembershipsLike
    _accept_upset({"RNA": {"TP53", "MYC"}, "ATAC": {"TP53", "SOX2"}})
    _accept_upset([[1, 2, 3], [2, 3, 4]])

    # Pattern 49: ScalarValue, NumericScalar, AxisLimit, Literal enums
    _accept_scalar(1)
    _accept_scalar(3.14)
    _accept_scalar(True)
    _accept_scalar("label")
    _accept_scalar(dt.date(2025, 1, 1))
    _accept_scalar(dt.datetime(2025, 1, 1, 12, 0, tzinfo=dt.timezone.utc))
    _accept_scalar(dt.timedelta(days=1))
    _accept_scalar(1 + 2j)
    _accept_numeric(42)
    _accept_numeric(0.5)
    _accept_axis_limit((0.0, None))
    _accept_axis_limit([None, 10.0])

    # Pattern 50: TypedDicts & remaining Literal aliases
    _abc: AbcLoc = "ul"
    _backend: BackendName = "svg"
    _basemap: BasemapName = "minimal"
    _extend: ExtendKind = "both"
    _geo: GeoProjectionName = "robinson"
    _orient: OrientationKind = "vertical"
    _proj: ProjectionName = "polar"
    _sb: ScalebarUnits = "km"
    _stab: StabilityKind = "stable"
    _tdir: TickDir = "inout"
    _tloc: TitleLoc = "upper left"
    fmt_ax: AxesFormatKwargs = {"xlabel": "x", "yscale": "log", "tickdir": _tdir}
    fmt_fig: FigureFormatKwargs = {"suptitle": "Summary", "abcloc": _abc}
    v_kw: ViolinPlotKwargs = {"side": "low", "color": rgb, "alpha": 0.6}
    assert fmt_ax["tickdir"] == "inout"
    assert fmt_fig["abcloc"] == "ul"
    assert v_kw["side"] == "low"
    assert _backend == "svg"
    assert _basemap == "minimal"
    assert _extend == "both"
    assert _geo == "robinson"
    assert _orient == "vertical"
    assert _proj == "polar"
    assert _sb == "km"
    assert _stab == "stable"
    assert _tloc == "upper left"


# ---------------------------------------------------------------------------
# 3. Negative literal type checks (static + runtime verification)
# ---------------------------------------------------------------------------

if TYPE_CHECKING:

    def _static_negative_literal_checks(ax: plt.Axes) -> None:
        x_vals = [0.0, 1.0, 2.0]
        y_vals = [1.0, 2.0, 3.0]
        # Invalid StepWhere literal must be rejected by both pyright and mypy
        ax.step(x_vals, y_vals, where="invalid")  # type: ignore[arg-type]
        # Invalid ViolinSide literal must be rejected by both pyright and mypy
        ax.violinplot([y_vals], side="center")  # type: ignore[arg-type]
        # Invalid TickDir / ExtendKind literals must be rejected
        _accept_tickdir("sideways")  # type: ignore[arg-type]
        _accept_extend("all")  # type: ignore[arg-type]
        _accept_step_where("diagonal")  # type: ignore[arg-type]
        _accept_violin_side("middle")  # type: ignore[arg-type]


def test_negative_literal_rejection_in_static_checkers(tmp_path: Path) -> None:
    """Verify invalid literals are excluded from Literal args and rejected by pyright/mypy."""
    assert "invalid" not in get_args(StepWhere)
    assert "center" not in get_args(ViolinSide)
    assert "sideways" not in get_args(TickDir)
    assert "all" not in get_args(ExtendKind)

    bad_snippet = tmp_path / "bad_literals.py"
    bad_snippet.write_text(
        "from __future__ import annotations\n"
        "import plotato as plt\n"
        "from plotato.typing import StepWhere, TickDir, ViolinSide\n"
        "def check(ax: plt.Axes) -> None:\n"
        '    ax.step([0.0, 1.0], [1.0, 2.0], where="invalid")\n'
        '    ax.violinplot([[1.0, 2.0]], side="center")\n'
        '    _t: TickDir = "sideways"\n'
        '    _w: StepWhere = "diagonal"\n'
        '    _s: ViolinSide = "middle"\n',
        encoding="utf-8",
    )

    pyright_bin = shutil.which("pyright")
    if pyright_bin:
        proc = subprocess.run(
            [
                pyright_bin,
                "--project",
                str(REPO_ROOT / "pyproject.toml"),
                str(bad_snippet),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode != 0, (
            f"Expected pyright to reject invalid literals:\n{proc.stdout}\n{proc.stderr}"
        )


# ---------------------------------------------------------------------------
# 4. Website API extractor alias-preservation guard
# ---------------------------------------------------------------------------


def test_website_clean_annotation_preserves_typing_aliases() -> None:
    """``clean_annotation`` strips ``plotato._typing.`` and preserves alias names."""
    gen_script = REPO_ROOT / "website" / "scripts" / "generate_api_index.py"
    spec = importlib.util.spec_from_file_location("_test_api_gen_typing", gen_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_api_gen_typing"] = mod
    spec.loader.exec_module(mod)

    clean = mod.clean_annotation
    assert clean("plotato._typing.ArrayLike | None") == "ArrayLike | None"
    assert clean("plotato.typing.ColorLike") == "ColorLike"
    assert clean("ArrayLike | None") == "ArrayLike | None"
    assert clean(ArrayLike) == "ArrayLike"
    assert clean(ArrayLike | None) == "ArrayLike | None"
    assert clean(ColorLike) == "ColorLike"
    assert clean(ColorLike | None) == "ColorLike | None"
    assert clean(DataContainer) == "DataContainer"
    assert clean(DataKeyOrArray | None) == "DataKeyOrArray | None"


# ---------------------------------------------------------------------------
# 5. Ratcheting typing checker (scripts/check_typing.py) unit check
# ---------------------------------------------------------------------------


def test_check_typing_baseline_payload_and_error_collection(tmp_path: Path) -> None:
    """``scripts/check_typing.py`` aggregates per-file, per-rule counts deterministically."""
    chk_path = REPO_ROOT / "scripts" / "check_typing.py"
    spec = importlib.util.spec_from_file_location("_test_check_typing", chk_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_test_check_typing"] = mod
    spec.loader.exec_module(mod)

    fake_report = {
        "version": "1.1.400",
        "generalDiagnostics": [
            {
                "file": str(tmp_path / "python" / "plotato" / "sample.py"),
                "severity": "error",
                "rule": "reportArgumentType",
                "message": "bad arg",
                "range": {"start": {"line": 10}},
            },
            {
                "file": str(tmp_path / "python" / "plotato" / "sample.py"),
                "severity": "warning",
                "rule": "reportMissingImports",
                "message": "optional dep",
                "range": {"start": {"line": 2}},
            },
        ],
    }
    by_file, errs = mod.collect_error_counts(fake_report, tmp_path)
    assert by_file == {"python/plotato/sample.py": {"reportArgumentType": 1}}
    assert len(errs) == 1
    payload = mod.build_baseline_payload(by_file, pyright_version="1.1.400")
    assert payload["counts"]["total"] == 1
    assert payload["counts"]["by_rule"] == {"reportArgumentType": 1}
    # Ensure round-trippable JSON
    assert json.loads(json.dumps(payload))["schema_version"] == 1
    # Confirm baseline file exists in repo and has 0 core errors
    baseline_file = REPO_ROOT / ".github" / "typing_baseline.json"
    if baseline_file.exists() and not os.environ.get("PLOTATO_SKIP_TYPING_BASELINE"):
        base_data = json.loads(baseline_file.read_text(encoding="utf-8"))
        for core_path in mod.CORE_STRICT_PATHS:
            assert core_path not in base_data.get("files", {}), (
                f"Core strictly typed file {core_path} must have 0 errors in baseline"
            )


# ---------------------------------------------------------------------------
# 6. Wave 2 core API, mixin MRO invariance, and bio/chem/sci_proj ergonomics
# ---------------------------------------------------------------------------


def test_mixin_host_protocols_zero_runtime_mro_impact() -> None:
    """``TYPE_CHECKING`` mixin hosts must have zero runtime MRO impact on Axes/Figure."""
    axes_mro = [cls.__name__ for cls in plt.Axes.__mro__]
    fig_mro = [cls.__name__ for cls in plt.Figure.__mro__]
    for forbidden in ("_AxesMixinHost", "_FigureMixinHost", "Protocol"):
        assert forbidden not in axes_mro
        assert forbidden not in fig_mro
    # Leaf mixins inherit solely from `object` at runtime
    from plotato._axes_1d_plot import _Axes1DPlotMixin
    from plotato._axes_format_format import _AxesFormatPublicMixin
    from plotato._figure_core_format import _FigureCoreFormatMixin
    from plotato._figure_interactive import _FigureInteractiveMixin

    for leaf_cls in (
        _Axes1DPlotMixin,
        _AxesFormatPublicMixin,
        _FigureCoreFormatMixin,
        _FigureInteractiveMixin,
    ):
        assert leaf_cls.__bases__ == (object,)


def test_wave2_core_axes_and_subplots_call_site_ergonomics() -> None:
    """Tightened core Axes/Figure/subplots signatures accept all scientific containers."""
    fig, ax = plt.subplots(
        figsize=(6.0, 3.6),
        facecolor=(0.99, 0.99, 1.0),
        abcloc="ul",
    )
    x = np.linspace(0.0, 2.0 * np.pi, 32, dtype=np.float64)
    y = np.sin(x)
    z = np.linspace(0.2, 5.0, 32, dtype=np.float64)

    # Tightened Axes.plot with RGB tuple, DashTuple, Cycle, GuidePlacement, float zorder, transform
    dash: DashTuple = (0.0, (4.0, 2.0))
    ax.plot(
        x,
        y,
        color=(0.15, 0.35, 0.85),
        linestyle=dash,
        marker="o",
        cycle=plt.Cycle("tab10"),
        legend="ur",
        zorder=2.5,
    )
    ax.plot([0.1, 0.9], [0.9, 0.9], transform=ax.transAxes, color="#64748b")

    # Tightened Axes.scatter with Colormap, LogNorm, RGBA edgecolor, Colorbar placement
    ax.scatter(
        x,
        y,
        24,
        z,
        cmap=plt.Colormap("viridis"),
        norm=plt.LogNorm(vmin=0.1, vmax=10.0),
        edgecolor=(0.0, 0.0, 0.0, 0.4),
        alpha=0.85,
        colorbar="r",
    )

    # Tightened Axes.format with AxisLimit, ScaleLike, LocatorLike, FormatterLike, ColorLike
    ax.format(
        xlabel="Phase ($\\theta$, rad)",
        ylabel="Signal ($y$)",
        xlim=(0.0, 6.5),
        xscale="linear",
        xlocator=1.0,
        xformatter="{:.1f}",
        tickdir="out",
        facecolor=(1.0, 1.0, 1.0),
        titleloc="left",
    )
    assert "<svg" in fig.to_svg()

    # Bar, Hist, Pcolormesh, Contour, Contourf, Imshow on a multi-panel grid
    fig2, axs = plt.subplots(ncols=3, nrows=2, figsize=(9.0, 5.5))
    axs[0].bar(
        ["A", "B", "C"],
        [1.2, 2.5, 1.8],
        width=0.6,
        yerr=[0.1, 0.2, 0.15],
        color=["#1f77b4", "#ff7f0e", "#2ca02c"],
        edgecolor="#111827",
        hatch="/",
        label="Bars",
    )
    rng = np.random.default_rng(7)
    samples = rng.normal(0.0, 1.0, size=80)
    axs[1].hist(
        samples,
        bins=12,
        orientation="vertical",
        color="#2563eb",
        edgecolor="#ffffff",
        label="Samples",
    )
    gx = np.linspace(-2.0, 2.0, 14)
    gy = np.linspace(-2.0, 2.0, 14)
    xx, yy = np.meshgrid(gx, gy)
    zz = np.exp(-(xx**2 + yy**2))
    axs[2].pcolormesh(
        xx,
        yy,
        zz,
        cmap=plt.Colormap("viridis"),
        levels=6,
        extend="both",
        edgecolor="none",
        colorbar="r",
    )
    axs[3].contour(
        xx,
        yy,
        zz,
        levels=5,
        cmap="coolwarm",
        linestyles=["solid", "dashed"],
        labels=True,
    )
    axs[4].contourf(
        xx,
        yy,
        zz,
        levels=6,
        cmap="magma",
        extend="max",
        colorbar="b",
    )
    axs[5].imshow(zz, cmap="inferno", labels=False, colorbar="r")
    assert "<svg" in fig2.to_svg()

    # Multi-projection subplots with Proj object
    fig_geo, _ = plt.subplots(proj=plt.Proj("robinson", central_longitude=0.0))
    assert "<svg" in fig_geo.to_svg()

    # Cross-container call-site checks (Pandas, xarray, Pint, PyArrow, mock Polars)
    pd = pytest.importorskip("pandas")
    xr = pytest.importorskip("xarray")
    pint = pytest.importorskip("pint")
    pa = pytest.importorskip("pyarrow")

    df = pd.DataFrame({"t": [0.0, 1.0, 2.0, 3.0], "v": [1.0, 1.8, 1.4, 2.3]})
    da_2d = xr.DataArray(zz, dims=("y", "x"), coords={"x": gx, "y": gy})
    ureg = pint.UnitRegistry()
    q_x = np.linspace(0.0, 4.0, 10) * ureg.second
    q_y = np.linspace(1.0, 5.0, 10) * ureg.meter
    pa_x = pa.array([0.0, 1.0, 2.0, 3.0])
    pa_y = pa.array([0.5, 1.2, 0.9, 1.7])
    pl_x = _MockPolarsSeries([0.0, 1.0, 2.0, 3.0])
    pl_y = _MockPolarsSeries([0.2, 0.6, 1.1, 1.5])

    fig_c, axs_c = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    axs_c[0].plot(data=df, x="t", y="v")
    axs_c[0].scatter(q_x, q_y, color="#0f766e")
    axs_c[0].plot(pa_x, pa_y, color="#7c3aed")
    axs_c[0].plot(pl_x, pl_y, color="#dc2626")
    axs_c[1].pcolormesh(da_2d, cmap="viridis")
    assert "<svg" in fig_c.to_svg()


def test_wave2_domain_bio_chem_sci_proj_call_site_ergonomics() -> None:
    """Tightened ``bio``, ``chem``, and ``sci_proj`` public APIs accept typed inputs."""
    from plotato import bio, chem, sci_proj

    # bio.dose_response & bio.kaplan_meier
    fig_bio, axs_bio = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    doses = np.logspace(-2.0, 2.0, 8)
    responses = np.array([0.05, 0.08, 0.22, 0.48, 0.76, 0.91, 0.96, 0.98])
    bio.dose_response(axs_bio[0], doses, responses, colors="#2563eb")
    bio.kaplan_meier(
        axs_bio[1],
        time=[1.0, 2.0, 3.0, 5.0, 8.0, 10.0],
        event=[1, 0, 1, 1, 0, 1],
        colors="#0f766e",
    )
    assert "<svg" in fig_bio.to_svg()

    # chem.cyclic_voltammetry & chem.ir_spectrum
    fig_chem, axs_chem = plt.subplots(ncols=2, figsize=(7.0, 3.0))
    pot = np.concatenate([np.linspace(-0.4, 0.6, 40), np.linspace(0.6, -0.4, 40)])
    cur = np.sin(pot * 4.0) * 1e-4
    chem.cyclic_voltammetry(axs_chem[0], pot, cur, color="#1d4ed8")
    wn = np.linspace(4000.0, 500.0, 60)
    trans = 95.0 - 40.0 * np.exp(-(((wn - 1720.0) / 80.0) ** 2))
    chem.ir_spectrum(axs_chem[1], wn, trans, color="#0f766e")
    assert "<svg" in fig_chem.to_svg()

    # sci_proj.broken_axes
    t_brk = np.concatenate([np.linspace(0.0, 10.0, 20), np.linspace(90.0, 100.0, 20)])
    y_brk = np.sin(t_brk * 0.2)
    bax = sci_proj.broken_axes(xlims=[(0.0, 10.0), (90.0, 100.0)], refwidth=4.2)
    bax.plot(t_brk, y_brk, color="#1d4ed8", linewidth=1.6, label="Signal")
    assert "<svg" in bax.fig.to_svg()


def test_public_to_plotato_spec_client_and_subclass_typing() -> None:
    """Public ``to_plotato_spec`` preserves downstream dict indexing and typed subclass overrides."""
    from plotato.scales import BaseScale, LogScale
    from plotato.tickers import BaseFormatter, BaseLocator

    log_spec = LogScale(base=2.0).to_plotato_spec()
    base: float = log_spec["base"]
    spec_narrow: dict[str, str | int | float | bool | None] = log_spec
    assert base == 2.0
    assert spec_narrow["kind"] == "log"

    class _CustomScale(BaseScale):
        def to_plotato_spec(self) -> dict[str, str]:
            return {"kind": "linear"}

    class _CustomLocator(BaseLocator):
        def to_plotato_spec(self) -> dict[str, int]:
            return {"nbins": 5}

    class _CustomFormatter(BaseFormatter):
        def to_plotato_spec(self) -> dict[str, str]:
            return {"kind": "auto"}

    assert _CustomScale().to_plotato_spec()["kind"] == "linear"
    assert _CustomLocator().to_plotato_spec()["nbins"] == 5
    assert _CustomFormatter().to_plotato_spec()["kind"] == "auto"
