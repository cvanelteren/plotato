"""Unit tests for the API reference extraction pipeline and ratcheting docstring CI gate."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
GEN_SCRIPT = REPO_ROOT / "website" / "scripts" / "generate_api_index.py"
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_docstrings.py"


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def api_gen() -> Any:
    return _load_module("_test_generate_api_index", GEN_SCRIPT)


@pytest.fixture(scope="module")
def doc_gate() -> Any:
    return _load_module("_test_check_docstrings", CHECK_SCRIPT)


# ---------------------------------------------------------------------------
# 1. Python docstring section parsing (NumPy, Google, Sphinx, multi-param)
# ---------------------------------------------------------------------------


def test_parse_numpy_full_sections_and_multi_param(api_gen: Any) -> None:
    doc = """
    Create a synchronized UpSet set-intersection diagram.

    Aligns intersection bars, membership dots, and set totals.

    Parameters
    ----------
    memberships : dict, DataFrame, ndarray, or sequence
        Set-membership data in any of 7 supported formats.
    x, y : array-like of float
        Shared coordinate arrays for the overlay points.
    sort_by : {'cardinality', 'degree'}, default 'cardinality'
        Column ordering criterion.

    Returns
    -------
    UpSetResult
        Container holding figure and child axes handles.

    Yields
    ------
    tuple
        Optional streaming pair in generator mode.

    Raises
    ------
    ValueError
        If more than 64 sets are provided.

    Attributes
    ----------
    bars_ax : Axes
        Top bar chart axes.

    Notes
    -----
    Uses exact bitmask intersection counting in O(N) time.

    See Also
    --------
    ax.venn : Two- and three-set Euler diagram.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> sets = {"RNA": {"TP53", "MYC"}, "ATAC": {"TP53", "SOX2"}}
    >>> res = plt.upset(sets, sort_by="cardinality")
    >>> res.fig.save("upset.svg")
    """
    rich = api_gen.parse_doc_rich(doc)

    assert rich["summary"] == "Create a synchronized UpSet set-intersection diagram."
    assert "Aligns intersection bars" in rich["full_desc"]
    assert "memberships" in rich["param_docs"]
    assert "7 supported formats" in rich["param_docs"]["memberships"]
    assert rich["param_types"]["memberships"] == "dict, DataFrame, ndarray, or sequence"

    # Multi-parameter line `x, y : array-like of float` splits into BOTH x and y
    assert rich["param_docs"]["x"] == rich["param_docs"]["y"]
    assert "Shared coordinate arrays" in rich["param_docs"]["x"]
    assert rich["param_types"]["x"] == "array-like of float"
    assert rich["param_types"]["y"] == "array-like of float"

    assert "UpSetResult" in rich["returns"]
    assert "streaming pair" in rich["yields"]
    assert "O(N) time" in rich["notes"]
    assert len(rich["raises"]) == 1
    assert rich["raises"][0]["type"] == "ValueError"
    assert len(rich["attributes"]) == 1
    assert rich["attributes"][0]["name"] == "bars_ax"
    assert len(rich["see_also"]) == 1
    assert rich["see_also"][0]["name"] == "ax.venn"
    assert "import plotato as plt" in rich["example"]
    assert ">>>" not in rich["example"]
    assert api_gen.is_self_contained_python_example(rich["example"])


def test_parse_google_and_sphinx_docstrings(api_gen: Any) -> None:
    google_doc = """
    Compute normalized spectral intensity.

    Args:
        ppm (ndarray of float): Chemical shift axis in parts per million.
        scale (float): Baseline normalization factor.

    Returns:
        ndarray of normalized intensities.

    Raises:
        ValueError: When `ppm` is empty.
    """
    rich_g = api_gen.parse_doc_rich(google_doc)
    assert "Chemical shift axis" in rich_g["param_docs"]["ppm"]
    assert rich_g["param_types"]["ppm"] == "ndarray of float"
    assert "Baseline normalization" in rich_g["param_docs"]["scale"]
    assert "normalized intensities" in rich_g["returns"]
    assert rich_g["raises"][0]["type"] == "ValueError"

    sphinx_doc = """
    Transform coordinates into display space.

    :param array-like coords: Input 2D coordinate points.
    :param float scale: Scale factor applied to coordinates.
    :returns: Transformed array.
    :rtype: ndarray
    :raises TypeError: If coords is not numeric.
    """
    rich_s = api_gen.parse_doc_rich(sphinx_doc)
    assert ":param" not in rich_s["full_desc"]
    assert "Input 2D coordinate points" in rich_s["param_docs"]["coords"]
    assert rich_s["param_types"]["coords"] == "array-like"
    assert "ndarray" in rich_s["returns"]
    assert rich_s["raises"][0]["type"] == "TypeError"


def test_any_annotation_replaced_by_documented_type(api_gen: Any) -> None:
    def sample_fn(memberships: Any, threshold: float = 0.05) -> Any:
        """Demo function with rich documented type for Any parameter.

        Parameters
        ----------
        memberships : dict, DataFrame, ndarray, or sequence
            Set membership matrix or dictionary of set elements.
        threshold : float, default 0.05
            Significance cutoff.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> data = {"A": {1, 2, 3}, "B": {2, 3, 4}}
        >>> fig, ax = plt.subplots()
        >>> fig.save("demo.svg")
        """
        return memberships, threshold

    entry = api_gen.build_entry(
        slug="plt-sample_fn",
        symbol="plt.sample_fn",
        name="sample_fn",
        lang="python",
        section="Python top-level",
        group="Top-level plotting",
        kind="function",
        obj=sample_fn,
    )
    by_name = {p["name"]: p for p in entry["params"]}
    assert by_name["memberships"]["type"] == "dict, DataFrame, ndarray, or sequence"
    assert by_name["threshold"]["type"] == "float"
    assert 'fig.save("demo.svg")' in entry["example"]
    assert entry["_source_has_example"] is True


# ---------------------------------------------------------------------------
# 2. AST delegation recovery on Axes wrappers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method_name", "min_params", "expected_kwarg"),
    [
        ("manhattan", 20, "genome_wide_p"),
        ("miami", 25, "chroms_bottom"),
        ("oncoprint", 12, "sort_genes_by_freq"),
        ("dotplot", 18, "genes"),
        ("dose_response", 25, "show_ic50"),
        ("nmr_spectrum", 18, "peaks"),
        ("cyclic_voltammetry", 18, "convention"),
        ("stereonet", 10, "grid_spacing_deg"),
        ("skewt", 15, "skew_deg"),
        ("circos", 12, "ribbons"),
        ("choropleth", 12, "missing_kw"),
    ],
)
def test_axes_wrapper_delegation_recovers_domain_params(
    api_gen: Any,
    method_name: str,
    min_params: int,
    expected_kwarg: str,
) -> None:
    member = getattr(api_gen.Axes, method_name)
    resolved = api_gen.resolve_delegated(method_name, member)
    assert resolved is not member

    entry = api_gen.build_entry(
        slug=api_gen.make_slug("ax", method_name),
        symbol=f"ax.{method_name}",
        name=method_name,
        lang="python",
        section="Python Axes",
        group=api_gen.classify_axes_method(method_name),
        kind="method",
        obj=member,
        drop_first=True,
    )
    pnames = [p["name"] for p in entry["params"]]
    assert len(pnames) >= min_params, f"ax.{method_name} only had {len(pnames)} params"
    assert expected_kwarg in pnames, (
        f"{expected_kwarg} missing from ax.{method_name}: {pnames}"
    )


def test_preserve_curated_fields_respects_fresh_docs_and_examples(api_gen: Any) -> None:
    fresh_example = (
        "import numpy as np\n"
        "import plotato as plt\n"
        "x = np.linspace(0, 6.28, 100)\n"
        "fig, ax = plt.subplots()\n"
        "ax.plot(x, np.sin(x))\n"
    )
    entries = [
        {
            "slug": "plt-fresh",
            "symbol": "plt.fresh",
            "lang": "python",
            "desc": "Concise updated summary.",
            "full_desc": "Concise updated summary.",
            "returns": "Figure",
            "params": [{"name": "x", "type": "ndarray", "default": "", "desc": ""}],
            "example": fresh_example,
            "_source_has_example": True,
            "_source_has_full_desc": True,
            "_source_has_returns": True,
        },
        {
            "slug": "plt-stub",
            "symbol": "plt.stub",
            "lang": "python",
            "desc": "Stub summary.",
            "full_desc": "Stub summary.",
            "returns": "",
            "params": [],
            "example": "import plotato as plt\n\nresult = plt.stub(x)",
            "_source_has_example": False,
            "_source_has_full_desc": True,
            "_source_has_returns": False,
        },
    ]
    existing = {
        "plt-fresh": {
            "slug": "plt-fresh",
            "desc": "Old longer stale description that should NOT overwrite concise rewrite.",
            "full_desc": "Old longer stale description that should NOT overwrite concise rewrite.",
            "returns": "Old stale verbose returns string that is longer than Figure.",
            "params": [
                {
                    "name": "x",
                    "type": "",
                    "default": "",
                    "desc": "Passed directly to the underlying Plotato builder.",
                }
            ],
            "example": "import plotato as plt\n\nresult = plt.fresh(x)",
        },
        "plt-stub": {
            "slug": "plt-stub",
            "example": fresh_example,
            "returns": "Preserved return doc",
        },
    }

    api_gen.preserve_curated_fields(entries, existing)

    # Fresh docstring example and concise descriptions must NOT be overwritten
    assert entries[0]["example"] == fresh_example
    assert entries[0]["full_desc"] == "Concise updated summary."
    assert entries[0]["returns"] == "Figure"
    assert entries[0]["params"][0]["desc"] == ""
    assert "_source_has_example" not in entries[0]

    # Genuinely hand-curated richer example IS preserved when fresh entry is a stub
    assert entries[1]["example"] == fresh_example
    assert entries[1]["returns"] == "Preserved return doc"


# ---------------------------------------------------------------------------
# 3. Multi-language extractors (Rust, Julia, C99, R) & Python classes
# ---------------------------------------------------------------------------


def test_multilang_and_r_extraction(api_gen: Any) -> None:
    rust_entries = api_gen.extract_rust_api()
    assert any(e["kind"] in ("struct", "enum") for e in rust_entries)
    assert sum(1 for e in rust_entries if e["params"]) >= 250
    quiver_cfg = next(
        e for e in rust_entries if e["slug"] == "rust-struct-quiverconfig"
    )
    assert any(a["name"] == "head_length" for a in quiver_cfg.get("attributes", []))

    julia_entries = api_gen.extract_julia_api()
    assert len(julia_entries) >= 150
    xlim_jl = next(e for e in julia_entries if e["slug"] == "julia-xlim_bang")
    assert "Dates.Date" in xlim_jl["full_desc"]
    assert len(xlim_jl["params"]) >= 3

    c_entries = api_gen.extract_c_abi()
    assert len(c_entries) >= 140
    fig_new = next(e for e in c_entries if e["slug"] == "c-plotato_figure_new")
    assert "\n" in fig_new["full_desc"]
    assert [p["name"] for p in fig_new["params"]] == [
        "nrows",
        "ncols",
        "width_in",
        "height_in",
        "dpi",
    ]

    r_entries = api_gen.extract_r_api()
    assert len(r_entries) >= 150
    volcano_r = next(e for e in r_entries if e["slug"] == "r-plt_volcano")
    assert volcano_r["lang"] == "r"
    assert any(p["name"] == "log2fc" and p["desc"] for p in volcano_r["params"])
    assert volcano_r["example"]
    assert volcano_r["returns"]


def test_python_classes_indexed_without_memory_addresses(api_gen: Any) -> None:
    py = api_gen.extract_python_api()
    cls_entries = py["classes"]
    assert len(cls_entries) >= 150
    indexed_groups = {e["group"] for e in cls_entries}
    for expected_cls in (
        "FacetGrid",
        "AxesGrid",
        "Grammar",
        "PlotatoWidget",
        "StreamPlot",
        "Animation",
        "FuncAnimation",
        "Colormap",
        "ComposeGroup",
        "LightSource",
        "GridSpec",
        "CFMetadata",
    ):
        assert expected_cls in indexed_groups

    # Ensure deterministic defaults (no `0x7f...` memory addresses)
    for entry in cls_entries:
        assert "0x" not in entry["full_signature"]


# ---------------------------------------------------------------------------
# 4. Ratcheting CI docstring gate (scripts/check_docstrings.py)
# ---------------------------------------------------------------------------


def test_check_docstrings_passes_on_repo_baseline(doc_gate: Any) -> None:
    rc = doc_gate.main([])
    assert rc == 0


def test_check_docstrings_blocks_regressions_and_accepts_fixes(
    doc_gate: Any, tmp_path: Path
) -> None:
    # Build a tiny synthetic repo mirroring Python, Rust, Julia, and R layouts
    py_dir = tmp_path / "python" / "plotato" / "bio"
    py_dir.mkdir(parents=True)
    py_file = py_dir / "demo.py"
    py_file.write_text(
        '''
from typing import Any

def good_plot(values: list[float], label: str = "signal") -> dict[str, Any]:
    """Render a synthetic bioscience trace.

    Parameters
    ----------
    values : list of float
        Normalized fluorescence values sampled across assay wells.
    label : str, default "signal"
        Legend label for the trace.

    Returns
    -------
    dict
        Summary metrics dictionary.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> rng = np.random.default_rng(7)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(np.arange(20), rng.normal(size=20))
    >>> fig.save("good.svg")
    """
    return {"label": label, "n": len(values)}

def missing_doc(x: float) -> float:
    return x

def bad_any_and_toy(data: Any) -> int:
    """Short stub with thin Any param and toy example.

    Parameters
    ----------
    data : Any
        Too short.

    Examples
    --------
    >>> import plotato as plt
    >>> fig, ax = plt.subplots()
    >>> ax.plot([0, 1, 2], [1, 2, 3])
    >>> fig.save("toy.svg")
    """
    return 1
'''.lstrip(),
        encoding="utf-8",
    )

    rs_dir = tmp_path / "crates" / "plotato" / "src"
    rs_dir.mkdir(parents=True)
    (rs_dir / "lib.rs").write_text(
        "pub fn undoc_rs() {}\n/// Documented.\npub fn doc_rs() {}\n",
        encoding="utf-8",
    )

    jl_dir = tmp_path / "julia" / "src"
    jl_dir.mkdir(parents=True)
    (jl_dir / "Plotato.jl").write_text(
        'module Plotato\nexport doc_jl, undoc_jl\n\n"""Doc."""\nfunction doc_jl(x)\n  x\nend\n\nfunction undoc_jl(x)\n  x\nend\nend\n',
        encoding="utf-8",
    )

    r_dir = tmp_path / "r"
    (r_dir / "R").mkdir(parents=True)
    (r_dir / "man").mkdir(parents=True)
    (r_dir / "NAMESPACE").write_text("export(plt_demo)\n", encoding="utf-8")
    (r_dir / "R" / "demo.R").write_text(
        "plt_demo <- function(fig, x) fig\n", encoding="utf-8"
    )
    (r_dir / "man" / "plt_demo.Rd").write_text(
        "\\name{plt_demo}\n\\alias{plt_demo}\n\\arguments{\\item{fig}{Fig.}}\n\\examples{\\dontrun{plt_demo(f, c(1, 2, 3, 4))}}\n",
        encoding="utf-8",
    )

    violations = doc_gate.collect_all_violations(tmp_path)
    assert (
        "python/plotato/bio/demo.py::missing_doc" in violations["py.missing_docstring"]
    )
    assert (
        "python/plotato/bio/demo.py::good_plot"
        not in violations["py.missing_docstring"]
    )
    assert (
        "python/plotato/bio/demo.py::good_plot" not in violations["py.stub_docstring"]
    )
    assert not any(
        v.startswith("python/plotato/bio/demo.py::good_plot")
        for v in violations["py.example_quality"]
    )
    assert (
        "python/plotato/bio/demo.py::bad_any_and_toy::data"
        in violations["py.any_param_unexplained"]
    )
    assert (
        "python/plotato/bio/demo.py::bad_any_and_toy::toy_or_stub"
        in violations["py.example_quality"]
    )
    assert (
        "python/plotato/bio/demo.py::bad_any_and_toy"
        in violations["py.missing_returns"]
    )
    assert "crates/plotato/src/lib.rs::fn:undoc_rs" in violations["rust.missing_doc"]
    assert "julia/src::undoc_jl" in violations["julia.missing_doc"]
    assert "r/man::plt_demo::x" in violations["r.missing_arg"]
    assert "r/man/plt_demo.Rd" in violations["r.thin_example"]

    # Ratchet behavior: write baseline, verify 0 regressions, then introduce a new regression
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(doc_gate.build_baseline_payload(violations), indent=2),
        encoding="utf-8",
    )
    orig_root = doc_gate.REPO_ROOT
    try:
        doc_gate.REPO_ROOT = tmp_path
        assert doc_gate.main(["--baseline", str(baseline_path)]) == 0

        # Add a newly undocumented function -> MUST FAIL
        py_file.write_text(
            py_file.read_text(encoding="utf-8")
            + "\ndef new_undoc(y: int) -> int:\n    return y\n",
            encoding="utf-8",
        )
        assert doc_gate.main(["--baseline", str(baseline_path)]) == 1
    finally:
        doc_gate.REPO_ROOT = orig_root
