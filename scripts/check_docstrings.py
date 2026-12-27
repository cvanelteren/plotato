#!/usr/bin/env python3
"""Fast ratcheting CI docstring & documentation quality gate for Plotato.

Pure-Python AST/regex gate (< 2s) covering:
- Python public API docstrings (`python/plotato/**/*.py`)
- Rust rustdoc & PyO3 `#[pyfunction]` docs (`crates/plotato`, `crates/plotato-core/src/spec`, `crates/plotato-py`)
- Julia exported symbol docstrings (`julia/src/**/*.jl`)
- R `.Rd` coverage, argument parity & example quality (`r/NAMESPACE`, `r/R/*.R`, `r/man/*.Rd`)
- Website API reference index (`website/src/data/api_reference.json`)

Existing debt is tracked in `.github/docstring_baseline.json`. Any NEW or
REGRESSED undocumented symbol, missing parameter doc, unexplained `Any`
parameter, toy example, or unresolved delegation fails CI immediately.
As PRs clear documentation debt, run `--update-baseline` to ratchet the
baseline downward toward zero.
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import os
import re
import sys
import tempfile
import textwrap
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = REPO_ROOT / ".github" / "docstring_baseline.json"
API_JSON_PATH = REPO_ROOT / "website" / "src" / "data" / "api_reference.json"

_PYTHON_BUILTINS = frozenset(dir(builtins))

# Plotting / domain modules where public functions require expressive, self-contained examples
_EXAMPLE_REQUIRED_PREFIXES = (
    "python/plotato/bio/",
    "python/plotato/chem/",
    "python/plotato/sci_proj/",
)
_EXAMPLE_REQUIRED_MODULE_STEMS = (
    "extra_plots",
    "plot_types",
    "plot3d",
    "grammar_plus",
    "facet",
    "xarray_cf",
    "compose",
    "streaming",
    "widget",
)
_EXAMPLE_REQUIRED_FILES = {
    f"python/plotato/{stem}.py" for stem in _EXAMPLE_REQUIRED_MODULE_STEMS
}
_EXAMPLE_REQUIRED_SUBDIRS = tuple(
    f"python/plotato/{stem}/" for stem in _EXAMPLE_REQUIRED_MODULE_STEMS
)
_EXAMPLE_REQUIRED_BASENAME_PREFIXES = (
    "_axes_",
    "_extra_",
    *(f"_{stem}_" for stem in _EXAMPLE_REQUIRED_MODULE_STEMS),
)
_PUBLIC_PRIVATE_MODULE_PREFIXES = (
    "_axes_",
    "_figure_",
    "_extra_",
    "_grammar",
    *(f"_{stem}_" for stem in _EXAMPLE_REQUIRED_MODULE_STEMS),
)

# Private mixin classes whose public methods are exposed on public classes
_PUBLIC_MIXIN_PREFIXES = (
    "_Axes",
    "_Figure",
    "_BaseAnimation",
    "_PlotatoWidgetMixin",
)

# Banned toy data literals in examples
_BANNED_PY_TOY_RE = re.compile(
    r"\[\s*0\s*,\s*1\s*,\s*2\s*\]"
    r"|\[\s*1\s*,\s*2\s*,\s*3\s*\]"
    r"|\[\s*0\.4\s*,\s*1\.2\s*,\s*0\.9\s*\]"
)
_BANNED_R_TOY_RE = re.compile(
    r"c\(\s*1\s*,\s*2\s*,\s*3\s*,\s*4\s*\)"
    r'|c\(\s*"G1"\s*,\s*"G2"\s*,\s*"G3"\s*,\s*"G4"\s*\)'
    r"|\b1:5\b"
)
_STUB_EXAMPLE_MARKERS = (
    "result = plt.",
    "/* Call plotato_",
    "/* ... */",
    "(ax, ...)",
)

_NUMPY_SECTIONS: dict[str, str] = {
    "parameters": "parameters",
    "other parameters": "parameters",
    "keyword arguments": "parameters",
    "args": "parameters",
    "arguments": "parameters",
    "returns": "returns",
    "yields": "yields",
    "raises": "raises",
    "notes": "notes",
    "example": "examples",
    "examples": "examples",
    "see also": "see_also",
    "attributes": "attributes",
}
_GOOGLE_SECTION_RE = re.compile(
    r"^(Args|Arguments|Parameters|Other Parameters|Keyword Args|Keyword Arguments|"
    r"Returns|Yields|Raises|Notes|Example|Examples|See Also|Attributes)\s*:\s*$"
)
_NUMPY_PARAM_HEADER_RE = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*:\s*(.*)$"
)
_NUMPY_UNTYPED_PARAM_RE = re.compile(r"^(\*{0,2}[A-Za-z_]\w*)\s*$")
_GOOGLE_PARAM_RE = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)"
    r"(?:\s*\(([^)]+)\))?\s*:\s*(.*)$"
)
_SPHINX_PARAM_RE = re.compile(
    r"^:param\s+(?:([^:]+?)\s+)?(\*{0,2}[A-Za-z_]\w*)\s*:\s*(.*)$"
)
_SPHINX_RETURNS_RE = re.compile(r"^:returns?\s*:\s*(.*)$")


def _parse_py_doc(doc: str) -> dict[str, Any]:
    """Lightweight parser for NumPy, Google, and Sphinx Python docstrings."""
    lines = textwrap.dedent(doc).splitlines()
    sections: dict[str, list[tuple[bool, list[str]]]] = {}
    desc_lines: list[str] = []
    cur_sec = "desc"
    cur_google = False
    cur_buf: list[str] = []

    def _commit() -> None:
        nonlocal cur_buf
        if cur_sec == "desc":
            desc_lines.extend(cur_buf)
        else:
            sections.setdefault(cur_sec, []).append((cur_google, list(cur_buf)))
        cur_buf = []

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()
        if (
            s
            and not raw[0].isspace()
            and s.lower() in _NUMPY_SECTIONS
            and i + 1 < n
            and len(lines[i + 1].strip()) >= 3
            and set(lines[i + 1].strip()) <= {"-", "=", "~"}
        ):
            _commit()
            cur_sec = _NUMPY_SECTIONS[s.lower()]
            cur_google = False
            i += 2
            continue
        m_g = _GOOGLE_SECTION_RE.match(raw) if raw and not raw[0].isspace() else None
        if m_g:
            sec_key = _NUMPY_SECTIONS.get(m_g.group(1).lower())
            if sec_key:
                _commit()
                cur_sec = sec_key
                cur_google = True
                i += 1
                continue
        cur_buf.append(raw)
        i += 1
    _commit()

    param_docs: dict[str, str] = {}
    has_returns = "returns" in sections or "yields" in sections
    has_params_section = "parameters" in sections
    has_see_delegation = ":see:" in doc

    # Parse Sphinx directives in desc_lines
    sphinx_param: str | None = None
    for raw in desc_lines:
        s = raw.strip()
        m_sp = _SPHINX_PARAM_RE.match(s)
        if m_sp:
            pname = m_sp.group(2).lstrip("*")
            param_docs[pname] = m_sp.group(3).strip()
            has_params_section = True
            sphinx_param = pname
            continue
        if _SPHINX_RETURNS_RE.match(s):
            has_returns = True
            sphinx_param = None
            continue
        if sphinx_param and raw and raw[0].isspace() and s:
            param_docs[sphinx_param] = (param_docs[sphinx_param] + " " + s).strip()
        else:
            sphinx_param = None

    for is_google, buf in sections.get("parameters", []):
        dedented = textwrap.dedent("\n".join(buf)).splitlines()
        cur_names: list[str] = []
        cur_text: list[str] = []

        if is_google:
            for raw in dedented:
                if raw and not raw[0].isspace():
                    m = _GOOGLE_PARAM_RE.match(raw.strip())
                    if m:
                        if cur_names:
                            joined = " ".join(
                                x.strip() for x in cur_text if x.strip()
                            ).strip()
                            for nm in cur_names:
                                param_docs[nm] = joined
                            cur_names = []
                            cur_text = []
                        cur_names = [
                            x.strip().lstrip("*")
                            for x in m.group(1).split(",")
                            if x.strip()
                        ]
                        if m.group(3).strip():
                            cur_text.append(m.group(3).strip())
                        continue
                if cur_names:
                    cur_text.append(raw)
        else:
            for idx, raw in enumerate(dedented):
                if raw and not raw[0].isspace():
                    s = raw.strip()
                    m_t = _NUMPY_PARAM_HEADER_RE.match(s)
                    if m_t:
                        if cur_names:
                            joined = " ".join(
                                x.strip() for x in cur_text if x.strip()
                            ).strip()
                            for nm in cur_names:
                                param_docs[nm] = joined
                            cur_names = []
                            cur_text = []
                        cur_names = [
                            x.strip().lstrip("*")
                            for x in m_t.group(1).split(",")
                            if x.strip()
                        ]
                        continue
                    m_u = _NUMPY_UNTYPED_PARAM_RE.match(s)
                    if m_u:
                        nxt_ind = False
                        for nxt in dedented[idx + 1 :]:
                            if nxt.strip():
                                nxt_ind = nxt[0].isspace()
                                break
                        if nxt_ind:
                            if cur_names:
                                joined = " ".join(
                                    x.strip() for x in cur_text if x.strip()
                                ).strip()
                                for nm in cur_names:
                                    param_docs[nm] = joined
                                cur_names = []
                                cur_text = []
                            cur_names = [m_u.group(1).lstrip("*")]
                            continue
                if cur_names:
                    cur_text.append(raw)
        if cur_names:
            joined = " ".join(x.strip() for x in cur_text if x.strip()).strip()
            for nm in cur_names:
                param_docs[nm] = joined

    # Extract example code
    ex_code = ""
    for _, buf in sections.get("examples", []):
        joined = textwrap.dedent("\n".join(buf)).strip()
        if not joined:
            continue
        m_fence = re.search(
            r"```(?:python|py)?\s*\n([\s\S]*?)```", joined, flags=re.IGNORECASE
        )
        if m_fence:
            ex_code = textwrap.dedent(m_fence.group(1)).strip()
            break
        if any(ln.lstrip().startswith(">>>") for ln in buf):
            code_lines: list[str] = []
            in_blk = False
            for raw in buf:
                st = raw.lstrip()
                if st.startswith(">>>"):
                    in_blk = True
                    code_lines.append(st[4:] if st.startswith(">>> ") else st[3:])
                elif st.startswith("...") and in_blk:
                    code_lines.append(st[4:] if st.startswith("... ") else st[3:])
                elif not st and in_blk:
                    code_lines.append("")
                else:
                    in_blk = False
            ex_code = "\n".join(code_lines).strip()
            break
        ex_code = joined
        break

    return {
        "has_params_section": has_params_section,
        "has_returns": has_returns,
        "has_see_delegation": has_see_delegation,
        "param_docs": param_docs,
        "example": ex_code,
    }


def _unbound_names(code: str) -> set[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"<syntax-error>"}

    defined: set[str] = set(_PYTHON_BUILTINS)
    loaded: set[str] = set()

    def _collect(tgt: ast.AST) -> None:
        if isinstance(tgt, ast.Name):
            defined.add(tgt.id)
        elif isinstance(tgt, (ast.Tuple, ast.List)):
            for e in tgt.elts:
                _collect(e)
        elif isinstance(tgt, ast.Starred):
            _collect(tgt.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                defined.add((a.asname or a.name).split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    defined.add(a.asname or a.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _collect(t)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            _collect(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect(item.optional_vars)
        elif isinstance(node, ast.comprehension):
            _collect(node.target)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                defined.add(arg.arg)
        elif (
            isinstance(node, ast.ClassDef)
            or isinstance(node, ast.ExceptHandler)
            and node.name
        ):
            defined.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _collect(node.target)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)

    return loaded - defined


def _is_overload(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "overload":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "overload":
            return True
    return False


def _is_property_setter(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr in ("setter", "deleter"):
            return True
    return False


def _is_property(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "property":
            return True
    return False


def _annotation_is_any(ann: ast.AST | None) -> bool:
    if ann is None:
        return False
    if isinstance(ann, ast.Name) and ann.id == "Any":
        return True
    if isinstance(ann, ast.Attribute) and ann.attr == "Any":
        return True
    return isinstance(ann, ast.Constant) and ann.value == "Any"


def _annotation_is_none(ann: ast.AST | None) -> bool:
    if ann is None:
        return True
    if isinstance(ann, ast.Constant) and ann.value in (None, "None"):
        return True
    return isinstance(ann, ast.Name) and ann.id == "None"


def _requires_example(rel_path: str, sym_name: str, is_prop: bool) -> bool:
    if is_prop:
        return False
    short = sym_name.rsplit(".", 1)[-1]
    if short.startswith(("get_", "set_", "is_", "has_", "_")):
        return False
    if any(rel_path.startswith(p) for p in _EXAMPLE_REQUIRED_PREFIXES):
        return True
    if rel_path in _EXAMPLE_REQUIRED_FILES:
        return True
    if any(rel_path.startswith(p) for p in _EXAMPLE_REQUIRED_SUBDIRS):
        return True
    base = Path(rel_path).name
    return any(base.startswith(p) for p in _EXAMPLE_REQUIRED_BASENAME_PREFIXES)


def _check_python_example(code: str) -> str | None:
    """Return a short reason string if an example fails expressive quality rules, else None."""
    if not code or not code.strip():
        return "missing_example"
    exec_lines = [
        ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(exec_lines) < 4:
        return "too_short"
    if "import plotato" not in code and "from plotato" not in code:
        return "missing_import"
    if _BANNED_PY_TOY_RE.search(code) or any(m in code for m in _STUB_EXAMPLE_MARKERS):
        return "toy_or_stub"
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "syntax_error"
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            return "ellipsis_placeholder"
    if _unbound_names(code):
        return "undefined_vars"
    return None


def _is_public_python_module(rel_path: str) -> bool:
    p = Path(rel_path)
    if p.name in ("__init__.py", "_common.py") or p.suffix != ".py":
        return False
    # Include public modules and known mixin/split submodules backing public APIs
    if not p.name.startswith("_"):
        return True
    if p.name.startswith(_PUBLIC_PRIVATE_MODULE_PREFIXES):
        return True
    # Split private submodules inside domain subpackages (bio/, chem/, sci_proj/)
    # inherit full docstring and example coverage (excluding _common.py above).
    return any(rel_path.startswith(pref) for pref in _EXAMPLE_REQUIRED_PREFIXES)


def check_python_docstrings(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, set[str]]:
    """Audit all public Python symbols under ``python/plotato/`` via AST."""
    violations: dict[str, set[str]] = {
        "py.missing_docstring": set(),
        "py.stub_docstring": set(),
        "py.undocumented_param": set(),
        "py.any_param_unexplained": set(),
        "py.missing_returns": set(),
        "py.example_quality": set(),
    }

    py_root = repo_root / "python" / "plotato"
    if not py_root.exists():
        return violations

    for path in sorted(py_root.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        if filter_paths is not None and rel not in filter_paths:
            continue
        if not _is_public_python_module(rel):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError:
            continue

        def _audit_callable(
            node: ast.FunctionDef | ast.AsyncFunctionDef,
            qualname: str,
            is_method: bool,
            rel_file: str = rel,
        ) -> None:
            if _is_overload(node) or _is_property_setter(node):
                return
            is_prop = _is_property(node)
            key = f"{rel_file}::{qualname}"
            doc = ast.get_docstring(node)
            if not doc or not doc.strip():
                violations["py.missing_docstring"].add(key)
                return

            parsed = _parse_py_doc(doc)
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if is_method and all_args and all_args[0].arg in ("self", "cls"):
                all_args = all_args[1:]
            non_trivial = [a for a in all_args if not a.arg.startswith("_")]
            has_var = node.args.vararg is not None or node.args.kwarg is not None

            if (non_trivial or has_var) and not is_prop:
                if (
                    not parsed["has_params_section"]
                    and not parsed["has_see_delegation"]
                ):
                    violations["py.stub_docstring"].add(key)
                else:
                    for arg in non_trivial:
                        if arg.arg not in parsed["param_docs"]:
                            violations["py.undocumented_param"].add(f"{key}::{arg.arg}")
                        elif _annotation_is_any(arg.annotation):
                            desc = parsed["param_docs"].get(arg.arg, "")
                            if len(desc.strip()) < 40:
                                violations["py.any_param_unexplained"].add(
                                    f"{key}::{arg.arg}"
                                )

            if (
                not is_prop
                and not _annotation_is_none(node.returns)
                and not parsed["has_returns"]
                and not parsed["has_see_delegation"]
            ):
                violations["py.missing_returns"].add(key)

            if _requires_example(rel_file, qualname, is_prop):
                reason = _check_python_example(parsed["example"])
                if reason is not None:
                    violations["py.example_quality"].add(f"{key}::{reason}")

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                _audit_callable(node, node.name, is_method=False)
            elif isinstance(node, ast.ClassDef):
                is_public_cls = not node.name.startswith("_")
                is_public_mixin = node.name.startswith(_PUBLIC_MIXIN_PREFIXES)
                if not (is_public_cls or is_public_mixin):
                    continue
                if is_public_cls:
                    cdoc = ast.get_docstring(node)
                    if not cdoc or not cdoc.strip():
                        violations["py.missing_docstring"].add(f"{rel}::{node.name}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("_"):
                            continue
                        _audit_callable(
                            item, f"{node.name}.{item.name}", is_method=True
                        )

    return violations


def _has_preceding_rust_doc(lines: list[str], idx: int) -> bool:
    k = idx - 1
    while k >= 0:
        s = lines[k].strip()
        if s.startswith("///"):
            return True
        if s.startswith("#["):
            k -= 1
            continue
        return False
    return False


def check_rust_docstrings(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, set[str]]:
    """Audit Rust `///` docs in `crates/plotato`, `crates/plotato-core/src/spec`, and `crates/plotato-py`."""
    violations: dict[str, set[str]] = {
        "rust.missing_doc": set(),
        "rust.missing_field_doc": set(),
        "rust.pyo3_missing_doc": set(),
    }

    target_dirs = [
        repo_root / "crates" / "plotato" / "src",
        repo_root / "crates" / "plotato-core" / "src" / "spec",
    ]
    for root in target_dirs:
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.rs")):
            rel = path.relative_to(repo_root).as_posix()
            if filter_paths is not None and rel not in filter_paths:
                continue
            src = path.read_text(encoding="utf-8")
            if "#[cfg(test)]" in src:
                src = src.split("#[cfg(test)]", 1)[0]
            lines = src.splitlines()
            current_struct = ""
            struct_depth = 0
            in_struct = False
            for i, ln in enumerate(lines):
                if in_struct:
                    if struct_depth == 1:
                        m_fld = re.match(r"^\s*pub\s+([A-Za-z_]\w*)\s*:", ln)
                        if m_fld and not _has_preceding_rust_doc(lines, i):
                            violations["rust.missing_field_doc"].add(
                                f"{rel}::{current_struct}.{m_fld.group(1)}"
                            )
                    struct_depth += ln.count("{") - ln.count("}")
                    if struct_depth <= 0:
                        in_struct = False
                        current_struct = ""
                    continue

                m_item = re.match(r"^\s*pub\s+(fn|struct|enum)\s+([A-Za-z_]\w*)\b", ln)
                if m_item:
                    kind, name = m_item.group(1), m_item.group(2)
                    if not _has_preceding_rust_doc(lines, i):
                        violations["rust.missing_doc"].add(f"{rel}::{kind}:{name}")
                    if kind == "struct" and "{" in ln:
                        in_struct = True
                        current_struct = name
                        struct_depth = ln.count("{") - ln.count("}")
                        if struct_depth <= 0:
                            in_struct = False
                            current_struct = ""

    pyo3_root = repo_root / "crates" / "plotato-py" / "src"
    if pyo3_root.exists():
        for path in sorted(pyo3_root.rglob("*.rs")):
            rel = path.relative_to(repo_root).as_posix()
            if filter_paths is not None and rel not in filter_paths:
                continue
            src = path.read_text(encoding="utf-8")
            if "#[cfg(test)]" in src:
                src = src.split("#[cfg(test)]", 1)[0]
            lines = src.splitlines()
            for i, ln in enumerate(lines):
                if re.match(r"^\s*#\[pyfunction(?:\([^)]*\))?\]", ln):
                    # Find associated fn name within next 8 lines
                    fn_name = ""
                    for j in range(i + 1, min(i + 8, len(lines))):
                        m_fn = re.search(r"\bfn\s+([A-Za-z_]\w*)\b", lines[j])
                        if m_fn:
                            fn_name = m_fn.group(1)
                            # Check docs above #[pyfunction] OR between #[pyfunction] and fn
                            has_doc = _has_preceding_rust_doc(
                                lines, i
                            ) or _has_preceding_rust_doc(lines, j)
                            if not has_doc:
                                violations["rust.pyo3_missing_doc"].add(
                                    f"{rel}::{fn_name}"
                                )
                            break

    return violations


def check_julia_docstrings(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, set[str]]:
    """Audit Julia exported symbols for presence of `\"\"\"...\"\"\"` docstrings."""
    violations: dict[str, set[str]] = {"julia.missing_doc": set()}
    entry = repo_root / "julia" / "src" / "Plotato.jl"
    if not entry.exists():
        return violations
    if filter_paths is not None and not any(
        p.startswith("julia/src/") for p in filter_paths
    ):
        return violations

    # Concatenate Plotato.jl and included files (same logic as scripts/julia_source.py)
    base_dir = entry.parent
    raw_main = entry.read_text(encoding="utf-8")
    parts = [raw_main]
    for m_inc in re.finditer(r'include\(\s*"([^"]+)"\s*\)', raw_main):
        inc_path = base_dir / m_inc.group(1)
        if inc_path.exists():
            parts.append(inc_path.read_text(encoding="utf-8"))
    src = "\n".join(parts)

    m_exp = re.search(r"export\s+([\s\S]*?)\n\n", raw_main)
    if not m_exp:
        return violations
    exported = [
        tok.strip()
        for tok in m_exp.group(1).replace("\n", ",").split(",")
        if tok.strip()
    ]

    for sym in exported:
        esc = re.escape(sym)
        m_def = (
            re.search(rf"(?:^|\n)function\s+{esc}\s*\(", src)
            or re.search(rf"(?:^|\n){esc}\s*\([^)\n]*\)\s*(?:::\s*[^\s=]+)?\s*=", src)
            or re.search(
                rf"(?:^|\n)(?:mutable\s+)?(?:struct|abstract\s+type)\s+{esc}\b", src
            )
        )
        if not m_def:
            violations["julia.missing_doc"].add(f"julia/src::{sym}")
            continue
        start = m_def.start() + (1 if src[m_def.start()] == "\n" else 0)
        prefix = src[:start].rstrip()
        if not prefix.endswith('"""'):
            violations["julia.missing_doc"].add(f"julia/src::{sym}")

    return violations


def _extract_balanced(src: str, open_idx: int) -> tuple[str, int]:
    depth = 1
    i = open_idx + 1
    n = len(src)
    while i < n and depth > 0:
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i + 1
        i += 1
    return src[open_idx + 1 :], n


def _rd_macros(src: str, name: str) -> list[str]:
    out: list[str] = []
    pat = re.compile(rf"\\{re.escape(name)}\s*\{{")
    pos = 0
    while True:
        m = pat.search(src, pos)
        if not m:
            break
        body, end = _extract_balanced(src, m.end() - 1)
        out.append(body)
        pos = end
    return out


def check_r_docstrings(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, set[str]]:
    """Audit R NAMESPACE exports against `r/R/*.R` formals and `r/man/*.Rd` docs/examples."""
    violations: dict[str, set[str]] = {
        "r.missing_rd": set(),
        "r.missing_arg": set(),
        "r.thin_example": set(),
    }
    ns_path = repo_root / "r" / "NAMESPACE"
    if not ns_path.exists():
        return violations
    if filter_paths is not None and not any(p.startswith("r/") for p in filter_paths):
        return violations

    exported = sorted(
        set(
            re.findall(
                r"export\(\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*\)",
                ns_path.read_text(encoding="utf-8"),
            )
        )
    )

    # Parse .Rd aliases, argument names, and examples
    alias_to_args: dict[str, set[str]] = {}
    rd_dir = repo_root / "r" / "man"
    if rd_dir.exists():
        for rd_path in sorted(rd_dir.glob("*.Rd")):
            rel_rd = rd_path.relative_to(repo_root).as_posix()
            src = rd_path.read_text(encoding="utf-8")
            aliases = [a.strip() for a in _rd_macros(src, "alias") if a.strip()]
            arg_names: set[str] = set()
            for blk in _rd_macros(src, "arguments"):
                pos = 0
                item_pat = re.compile(r"\\item\s*\{")
                while True:
                    m = item_pat.search(blk, pos)
                    if not m:
                        break
                    raw_names, after = _extract_balanced(blk, m.end() - 1)
                    for nm in raw_names.split(","):
                        if nm.strip():
                            arg_names.add(nm.strip())
                    pos = after
            for a in aliases:
                alias_to_args[a] = arg_names

            examples = _rd_macros(src, "examples")
            ex_text = examples[0] if examples else ""
            # Unwrap \dontrun{...}
            m_dr = re.search(r"\\dontrun\s*\{", ex_text)
            if m_dr:
                ex_text, _ = _extract_balanced(ex_text, m_dr.end() - 1)
            ex_lines = [
                ln.strip()
                for ln in ex_text.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if len(ex_lines) < 5 or _BANNED_R_TOY_RE.search(ex_text):
                violations["r.thin_example"].add(rel_rd)

    # Parse formals from r/R/*.R
    fn_formals: dict[str, list[str]] = {}
    r_dir = repo_root / "r" / "R"
    if r_dir.exists():
        fn_re = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*<-\s*function\s*\(")
        for r_path in sorted(r_dir.glob("*.R")):
            lines = r_path.read_text(encoding="utf-8").splitlines()
            i = 0
            while i < len(lines):
                m = fn_re.match(lines[i])
                if not m:
                    i += 1
                    continue
                fn_name = m.group(1)
                start_col = m.end() - 1
                depth = 0
                in_str: str | None = None
                escaped = False
                chars: list[str] = []
                j = i
                done = False
                while j < len(lines) and not done:
                    seg = lines[j][start_col:] if j == i else lines[j]
                    for ch in seg:
                        if in_str is not None:
                            chars.append(ch)
                            if escaped:
                                escaped = False
                            elif ch == "\\":
                                escaped = True
                            elif ch == in_str:
                                in_str = None
                            continue
                        if ch in ('"', "'"):
                            in_str = ch
                            chars.append(ch)
                            continue
                        if ch == "(":
                            depth += 1
                            if depth == 1:
                                continue
                        elif ch == ")":
                            depth -= 1
                            if depth == 0:
                                done = True
                                break
                        if depth >= 1:
                            chars.append(ch)
                    if not done:
                        chars.append(" ")
                        j += 1
                raw_args = "".join(chars).strip()
                # Split top-level commas
                names: list[str] = []
                cur: list[str] = []
                dp = 0
                for ch in raw_args:
                    if ch in "([{":
                        dp += 1
                    elif ch in ")]}":
                        dp = max(0, dp - 1)
                    if ch == "," and dp == 0:
                        tok = "".join(cur).split("=", 1)[0].strip()
                        if tok:
                            names.append(tok)
                        cur = []
                    else:
                        cur.append(ch)
                tail = "".join(cur).split("=", 1)[0].strip()
                if tail:
                    names.append(tail)
                fn_formals[fn_name] = names
                i = max(i + 1, j + 1)

    for fn in exported:
        if fn not in alias_to_args:
            violations["r.missing_rd"].add(f"r/NAMESPACE::{fn}")
            continue
        documented = alias_to_args[fn]
        for formal in fn_formals.get(fn, []):
            if formal == "...":
                continue
            if formal not in documented:
                violations["r.missing_arg"].add(f"r/man::{fn}::{formal}")

    return violations


def check_api_reference_json(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, set[str]]:
    """Audit `website/src/data/api_reference.json` for empty params, stub examples, unresolved delegations."""
    violations: dict[str, set[str]] = {
        "api.empty_param_desc": set(),
        "api.autogen_stub_example": set(),
        "api.unresolved_delegation": set(),
    }
    api_path = repo_root / "website" / "src" / "data" / "api_reference.json"
    if not api_path.exists():
        return violations
    if (
        filter_paths is not None
        and "website/src/data/api_reference.json" not in filter_paths
    ):
        return violations

    data = json.loads(api_path.read_text(encoding="utf-8"))
    py = data.get("python", {})
    groups = [
        py.get("axes", []),
        py.get("figure", []),
        py.get("top_level", []),
        py.get("classes", []),
        data.get("projections", []),
        data.get("rust", []),
        data.get("julia", []),
        data.get("r", []),
        data.get("c_abi", []),
    ]

    top_param_counts: dict[str, int] = {}
    for entry in py.get("top_level", []):
        name = entry.get("name", "")
        n_explicit = sum(
            1
            for p in entry.get("params", [])
            if not str(p.get("name", "")).startswith("*")
        )
        if name:
            top_param_counts[name] = max(top_param_counts.get(name, 0), n_explicit)

    for grp in groups:
        for entry in grp:
            slug = entry.get("slug", "")
            for p in entry.get("params", []):
                if not str(p.get("desc", "")).strip():
                    violations["api.empty_param_desc"].add(
                        f"{slug}::{p.get('name', '')}"
                    )
            ex = str(entry.get("example", ""))
            if any(tok in ex for tok in _STUB_EXAMPLE_MARKERS):
                violations["api.autogen_stub_example"].add(slug)

    # Check unresolved Axes.* delegations (where top-level helper exposes far more explicit params)
    for entry in py.get("axes", []):
        slug = entry.get("slug", "")
        name = entry.get("name", "")
        params = entry.get("params", [])
        has_kw = any(str(p.get("name", "")).startswith("**") for p in params)
        n_explicit = sum(
            1 for p in params if not str(p.get("name", "")).startswith("*")
        )
        top_n = top_param_counts.get(name, 0)
        if has_kw and n_explicit <= 6 and top_n > n_explicit + 3:
            violations["api.unresolved_delegation"].add(slug)

    return violations


def collect_all_violations(
    repo_root: Path, filter_paths: set[str] | None = None
) -> dict[str, list[str]]:
    """Run all checks and return sorted violation lists keyed by category."""
    merged: dict[str, set[str]] = {}
    for chunk in (
        check_python_docstrings(repo_root, filter_paths=filter_paths),
        check_rust_docstrings(repo_root, filter_paths=filter_paths),
        check_julia_docstrings(repo_root, filter_paths=filter_paths),
        check_r_docstrings(repo_root, filter_paths=filter_paths),
        check_api_reference_json(repo_root, filter_paths=filter_paths),
    ):
        for cat, items in chunk.items():
            merged.setdefault(cat, set()).update(items)
    return {cat: sorted(items) for cat, items in sorted(merged.items())}


def build_baseline_payload(violations: dict[str, list[str]]) -> dict[str, Any]:
    counts = {cat: len(items) for cat, items in sorted(violations.items())}
    counts["total"] = sum(counts.values())
    return {
        "schema_version": 1,
        "counts": counts,
        "violations": violations,
    }


def _matches_example_filter(rel_path: str, qualname: str, filt: str) -> bool:
    """Match an `--example-filter` prefix against path, relative module, or symbol."""
    norm_filt = filt.strip()
    if not norm_filt:
        return True
    key = f"{rel_path}::{qualname}"
    short_rel = rel_path.removeprefix("python/plotato/")
    dotted = short_rel.removesuffix(".py").replace("/", ".")
    candidates = (
        rel_path,
        short_rel,
        dotted,
        Path(rel_path).name,
        Path(rel_path).stem,
        qualname,
        key,
    )
    return any(c.startswith(norm_filt) for c in candidates)


def collect_python_examples(
    repo_root: Path,
    filter_paths: set[str] | None = None,
    example_filter: str | None = None,
) -> list[tuple[str, str]]:
    """Collect executable docstring examples from public Python symbols."""
    examples: list[tuple[str, str]] = []
    py_root = repo_root / "python" / "plotato"
    if not py_root.exists():
        return examples

    for path in sorted(py_root.rglob("*.py")):
        rel = path.relative_to(repo_root).as_posix()
        if filter_paths is not None and rel not in filter_paths:
            continue
        if not _is_public_python_module(rel):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError:
            continue

        def _maybe_collect(
            node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
            qualname: str,
            rel_file: str = rel,
        ) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                _is_overload(node) or _is_property_setter(node)
            ):
                return
            if example_filter and not _matches_example_filter(
                rel_file, qualname, example_filter
            ):
                return
            doc = ast.get_docstring(node)
            if not doc:
                return
            parsed = _parse_py_doc(doc)
            code = parsed["example"].strip()
            if code:
                examples.append((f"{rel_file}::{qualname}", code))

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if node.name.startswith("_"):
                    continue
                _maybe_collect(node, node.name)
            elif isinstance(node, ast.ClassDef):
                is_public_cls = not node.name.startswith("_")
                is_public_mixin = node.name.startswith(_PUBLIC_MIXIN_PREFIXES)
                if not (is_public_cls or is_public_mixin):
                    continue
                if is_public_cls:
                    _maybe_collect(node, node.name)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if item.name.startswith("_"):
                            continue
                        _maybe_collect(item, f"{node.name}.{item.name}")

    return examples


def _is_optional_dependency_error(exc: BaseException) -> bool:
    """Return True ONLY when `exc` indicates a missing optional third-party package.

    Errors originating from `plotato` itself (including `ImportError` on
    `plotato` or `plotato.*`) always return False so Plotato bugs are never
    silently skipped.
    """
    if not isinstance(exc, ImportError):
        return False
    mod_name = getattr(exc, "name", None) or ""
    if mod_name == "plotato" or mod_name.startswith("plotato."):
        return False
    msg = str(exc)
    return not ("from 'plotato" in msg or "No module named 'plotato" in msg)


def _select_example_sample(
    examples: list[tuple[str, str]], sample: int | None
) -> list[tuple[str, str]]:
    if sample is None or sample <= 0 or sample >= len(examples):
        return list(examples)
    total = len(examples)
    return [examples[int(i * total / sample)] for i in range(sample)]


def run_python_examples(
    examples: list[tuple[str, str]],
    *,
    sample: int | None = None,
) -> dict[str, Any]:
    """Execute collected Python docstring examples in isolated headless temp dirs."""
    selected = _select_example_sample(examples, sample)
    t0 = time.monotonic()

    prev_no_rc = os.environ.get("PLOTATO_NO_RC")
    prev_backend = os.environ.get("PLOTATO_BACKEND")
    os.environ["PLOTATO_NO_RC"] = "1"
    os.environ["PLOTATO_BACKEND"] = "cpu"

    orig_cwd = os.getcwd()
    patched_attrs: list[tuple[Any, str, Any]] = []
    passed = 0
    skipped: list[dict[str, str]] = []
    failures: list[dict[str, str]] = []

    try:
        try:
            import plotato as _plt

            if hasattr(_plt, "Figure") and hasattr(_plt.Figure, "show"):
                patched_attrs.append((_plt.Figure, "show", _plt.Figure.show))
                _plt.Figure.show = lambda self, *a, **kw: None  # type: ignore[method-assign]
            if hasattr(_plt, "show"):
                patched_attrs.append((_plt, "show", _plt.show))
                _plt.show = lambda *a, **kw: None  # type: ignore[assignment]
        except ImportError:
            # Let individual examples surface any Plotato import error directly.
            patched_attrs = []

        for key, code in selected:
            with tempfile.TemporaryDirectory(prefix="plotato_doctest_") as tmpdir:
                os.chdir(tmpdir)
                try:
                    ns: dict[str, Any] = {"__name__": "__main__"}
                    exec(compile(code, key, "exec"), ns, ns)  # noqa: S102
                    passed += 1
                except Exception as exc:  # noqa: BLE001
                    if _is_optional_dependency_error(exc):
                        skipped.append(
                            {
                                "key": key,
                                "reason": f"{type(exc).__name__}: {exc}",
                            }
                        )
                    else:
                        failures.append(
                            {
                                "key": key,
                                "error": f"{type(exc).__name__}: {exc}",
                            }
                        )
                finally:
                    os.chdir(orig_cwd)
    finally:
        os.chdir(orig_cwd)
        for obj, attr, orig_val in reversed(patched_attrs):
            setattr(obj, attr, orig_val)
        if prev_no_rc is None:
            os.environ.pop("PLOTATO_NO_RC", None)
        else:
            os.environ["PLOTATO_NO_RC"] = prev_no_rc
        if prev_backend is None:
            os.environ.pop("PLOTATO_BACKEND", None)
        else:
            os.environ["PLOTATO_BACKEND"] = prev_backend

    return {
        "total_discovered": len(examples),
        "selected": len(selected),
        "passed": passed,
        "skipped": len(skipped),
        "failed": len(failures),
        "skipped_items": skipped,
        "failures": failures,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Ratcheting CI docstring & documentation quality gate for Plotato."
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Path to docstring baseline JSON (default: .github/docstring_baseline.json).",
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Write current violations to the baseline JSON file.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Fail on any violation regardless of baseline.",
    )
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help="Optional repo-relative file paths to restrict checks to.",
    )
    parser.add_argument(
        "--run-examples",
        action="store_true",
        help="Execute extracted Python docstring examples in isolated headless temp dirs.",
    )
    parser.add_argument(
        "--run-examples-sample",
        type=int,
        default=None,
        metavar="N",
        help="Deterministically execute an evenly-spaced sample of N docstring examples (implies --run-examples).",
    )
    parser.add_argument(
        "--example-filter",
        type=str,
        default=None,
        metavar="PREFIX",
        help="Restrict --run-examples to modules or symbols matching PREFIX.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print summary counts as JSON.",
    )
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    filter_paths = set(args.paths) if args.paths else None
    current = collect_all_violations(REPO_ROOT, filter_paths=filter_paths)
    elapsed = time.monotonic() - t0

    if args.update_baseline:
        payload = build_baseline_payload(current)
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"Updated {args.baseline.relative_to(REPO_ROOT) if args.baseline.is_relative_to(REPO_ROOT) else args.baseline} "
            f"with {payload['counts']['total']} baseline items in {elapsed:.2f}s."
        )
        return 0

    baseline_map: dict[str, set[str]] = {}
    if not args.strict:
        if not args.baseline.exists():
            print(
                f"ERROR: Baseline file {args.baseline} does not exist. "
                "Run `python scripts/check_docstrings.py --update-baseline` first.",
                file=sys.stderr,
            )
            return 1
        raw_base = json.loads(args.baseline.read_text(encoding="utf-8"))
        for cat, items in raw_base.get("violations", {}).items():
            baseline_map[cat] = set(items)

    new_violations: dict[str, list[str]] = {}
    resolved_count = 0
    for cat, items in current.items():
        base_set = baseline_map.get(cat, set())
        cur_set = set(items)
        added = sorted(cur_set - base_set)
        if added:
            new_violations[cat] = added
        if filter_paths is None:
            resolved_count += len(base_set - cur_set)

    total_current = sum(len(v) for v in current.values())
    total_new = sum(len(v) for v in new_violations.values())

    run_ex_report: dict[str, Any] | None = None
    should_run_examples = args.run_examples or args.run_examples_sample is not None
    if should_run_examples:
        discovered = collect_python_examples(
            REPO_ROOT,
            filter_paths=filter_paths,
            example_filter=args.example_filter,
        )
        run_ex_report = run_python_examples(
            discovered,
            sample=args.run_examples_sample,
        )

    ex_failed = run_ex_report["failed"] if run_ex_report is not None else 0

    if args.emit_json:
        out_payload: dict[str, Any] = {
            "elapsed_s": round(elapsed, 3),
            "total_current": total_current,
            "total_new": total_new,
            "resolved": resolved_count,
            "counts": {k: len(v) for k, v in current.items()},
            "new_violations": new_violations,
        }
        if run_ex_report is not None:
            out_payload["examples"] = run_ex_report
        print(json.dumps(out_payload, indent=2))
        return 1 if (total_new > 0 or ex_failed > 0) else 0

    exit_code = 0
    if total_new > 0:
        exit_code = 1
        print(
            f"Docstring gate FAILED ({total_new} new/regressed violation(s) in {elapsed:.2f}s):",
            file=sys.stderr,
        )
        for cat, items in sorted(new_violations.items()):
            print(f"  [{cat}] ({len(items)}):", file=sys.stderr)
            for item in items[:25]:
                print(f"    - {item}", file=sys.stderr)
            if len(items) > 25:
                print(f"    ... and {len(items) - 25} more", file=sys.stderr)
        print(
            "\nFix the documentation issues above (or if intentionally migrating legacy debt, "
            "review before running `python scripts/check_docstrings.py --update-baseline`).",
            file=sys.stderr,
        )
    else:
        msg = (
            f"Docstring gate PASSED in {elapsed:.2f}s "
            f"(0 regressions; {total_current} tracked baseline items)."
        )
        if resolved_count > 0:
            msg += (
                f" {resolved_count} baseline item(s) cleared -- run "
                "`python scripts/check_docstrings.py --update-baseline` to ratchet the baseline down."
            )
        print(msg)

    if run_ex_report is not None:
        if ex_failed > 0:
            exit_code = 1
            print(
                f"Docstring examples FAILED ({ex_failed}/{run_ex_report['selected']} failed, "
                f"{run_ex_report['passed']} passed, {run_ex_report['skipped']} skipped "
                f"in {run_ex_report['elapsed_s']:.2f}s):",
                file=sys.stderr,
            )
            for fail in run_ex_report["failures"][:25]:
                print(f"  - {fail['key']}: {fail['error']}", file=sys.stderr)
        else:
            print(
                f"Docstring examples PASSED in {run_ex_report['elapsed_s']:.2f}s: "
                f"{run_ex_report['passed']}/{run_ex_report['selected']} passed "
                f"({run_ex_report['skipped']} skipped, 0 failed; "
                f"{run_ex_report['total_discovered']} discovered)."
            )

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
