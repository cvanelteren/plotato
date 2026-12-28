#!/usr/bin/env python3
"""Generate or verify ``python/plotato/_plotato.pyi`` for the PyO3 native extension.

Combines live PyO3 ``__text_signature__`` introspection from ``plotato._plotato``
with read-only Rust parameter and return type extraction from ``crates/plotato-py/src``
so every native function, ``FigureHandle`` method, static constructor, and property
is accurately typed for static type checkers (mypy, pyright) and IDE autocomplete.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "python"
PYO3_SRC = REPO_ROOT / "crates" / "plotato-py" / "src"
OUT_PYI = PY_ROOT / "plotato" / "_plotato.pyi"

_ARRAY_EXTRACTORS = (
    "extract_1d_f64",
    "extract_1d_or_2d_flat_f64",
    "extract_2d_f64",
    "extract_bool_1d",
    "extract_grouped_1d",
    "extract_grouped_2d",
    "extract_mesh_indices",
    "extract_mesh_vertices",
    "extract_points_2d",
    "opt_1d_f64",
    "opt_1d_f64_or",
)
_SCALAR_OR_ARRAY_EXTRACTORS = ("extract_scalar_or_1d_f64",)

_ARRAY_EXTRACT_RE = re.compile(
    r"\b(?:"
    + "|".join(_ARRAY_EXTRACTORS)
    + r")\s*\(\s*(?:&\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
_SCALAR_OR_ARRAY_EXTRACT_RE = re.compile(
    r"\b(?:"
    + "|".join(_SCALAR_OR_ARRAY_EXTRACTORS)
    + r")\s*\(\s*(?:&\s*)?([a-zA-Z_][a-zA-Z0-9_]*)\b"
)
_OPT_ARRAY_MAP_RE = re.compile(
    r"\b([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:\.\s*as_ref\(\)\s*)?"
    r"(?:\.\s*filter\([^)]*\)\s*)?\.\s*map\s*\(\s*(?:[a-zA-Z0-9_:]+::)?"
    r"(?:" + "|".join(_ARRAY_EXTRACTORS) + r")\s*\)"
)
_DELEGATE_CALL_RE = re.compile(
    r"(?:self\.(sci_[a-zA-Z0-9_]+)|figure::(py_[a-zA-Z0-9_]+))\s*\("
)


def _split_top_level(
    text: str, sep: str = ",", *, rust_mode: bool = False
) -> list[str]:
    """Split ``text`` by ``sep`` ignoring nested brackets, parentheses, and strings.

    When ``rust_mode=True``, Rust lifetimes (``'_``, ``'py``, ``'a``, ``'static``)
    are NOT treated as single-quoted string delimiters.
    """
    parts: list[str] = []
    depth = 0
    in_str: str | None = None
    escaped = False
    start = 0
    n = len(text)
    for idx, ch in enumerate(text):
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch == '"':
            in_str = ch
        elif ch == "'":
            if not rust_mode:
                in_str = ch
            else:
                # Only treat Rust char literals ('x' or '\n', '\'') as quoted;
                # skip lifetimes such as '_, 'a, 'py, 'static.
                is_char_lit = (idx + 2 < n and text[idx + 2] == "'") or (
                    idx + 1 < n and text[idx + 1] == "\\"
                )
                if is_char_lit:
                    in_str = ch
        elif ch in "(<[":
            depth += 1
        elif ch in ")>]":
            depth = max(0, depth - 1)
        elif ch == sep and depth == 0:
            part = text[start:idx].strip()
            if part:
                parts.append(part)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _rust_type_to_py(rust_ty: str, *, is_return: bool = False) -> str:
    """Translate a PyO3 Rust type string into a concise Python typing annotation."""
    t = " ".join(rust_ty.strip().split())
    if not t:
        return "None" if is_return else "Any"
    if t == "()":
        return "None"

    # Unwrap PyResult<T>
    if t.startswith("PyResult<") and t.endswith(">"):
        inner = t[len("PyResult<") : -1].strip()
        return _rust_type_to_py(inner, is_return=is_return)

    # Unwrap Option<T>
    if t.startswith("Option<") and t.endswith(">"):
        inner = t[len("Option<") : -1].strip()
        inner_py = _rust_type_to_py(inner, is_return=is_return)
        if inner_py == "Any":
            return "Any"
        if inner_py.endswith(" | None"):
            return inner_py
        return f"{inner_py} | None"

    # Unwrap Vec<u8> -> bytes
    if t in ("Vec<u8>", "&[u8]"):
        return "bytes"

    # Unwrap Vec<T>
    if t.startswith("Vec<") and t.endswith(">"):
        inner = t[len("Vec<") : -1].strip()
        inner_py = _rust_type_to_py(inner, is_return=is_return)
        return f"list[{inner_py}]" if is_return else f"Sequence[{inner_py}]"

    # HashMap<K, V> / BTreeMap<K, V>
    for map_prefix in (
        "HashMap<",
        "BTreeMap<",
        "std::collections::HashMap<",
        "std::collections::BTreeMap<",
    ):
        if t.startswith(map_prefix) and t.endswith(">"):
            inner = t[len(map_prefix) : -1].strip()
            kv = _split_top_level(inner, rust_mode=True)
            if len(kv) == 2:
                k_py = _rust_type_to_py(kv[0], is_return=is_return)
                v_py = _rust_type_to_py(kv[1], is_return=is_return)
                return f"dict[{k_py}, {v_py}]"
            return "dict[str, Any]"

    # Tuple types: (A, B, ...)
    if t.startswith("(") and t.endswith(")"):
        elems = _split_top_level(t[1:-1], rust_mode=True)
        if elems:
            mapped = [_rust_type_to_py(e, is_return=is_return) for e in elems]
            return f"tuple[{', '.join(mapped)}]"

    # Strip leading & / &mut / lifetime
    t_clean = re.sub(r"^&\s*(?:'[a-zA-Z_]+\s+)?(?:mut\s+)?", "", t).strip()
    if t_clean in ("str", "String", "&str"):
        return "str"
    if t_clean in (
        "usize",
        "isize",
        "u8",
        "u16",
        "u32",
        "u64",
        "u128",
        "i8",
        "i16",
        "i32",
        "i64",
        "i128",
    ):
        return "int"
    if t_clean in ("f32", "f64"):
        return "float"
    if t_clean == "bool":
        return "bool"
    if t_clean in ("Self", "FigureHandle"):
        return "FigureHandle"
    if "PyBytes" in t_clean:
        return "bytes"
    if "PyDict" in t_clean:
        return "dict[str, Any]"
    if "PyList" in t_clean:
        return "list[Any]"
    if "PySequence" in t_clean:
        return "Sequence[Any]"
    if "PyArray" in t_clean or "PyReadonlyArray" in t_clean:
        return "Any" if is_return else "ArrayLike"
    if "PyAny" in t_clean or "PyObject" in t_clean:
        return "Any"
    return "Any"


def _extract_brace_body(src: str, open_brace: int) -> str:
    """Return the balanced ``{ ... }`` block starting at ``open_brace``."""
    depth = 0
    in_str: str | None = None
    escaped = False
    n = len(src)
    for i in range(open_brace, n):
        ch = src[i]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch == '"':
            in_str = ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_brace : i + 1]
    return src[open_brace:]


def _infer_pyany_param_kinds(body: str) -> dict[str, str]:
    """Infer ``ArrayLike`` / ``float | ArrayLike`` for ``PyAny`` params extracted in ``body``."""
    inferred: dict[str, str] = {}
    for m in _ARRAY_EXTRACT_RE.finditer(body):
        inferred[m.group(1)] = "ArrayLike"
    for m in _OPT_ARRAY_MAP_RE.finditer(body):
        inferred[m.group(1)] = "ArrayLike"
    for m in _SCALAR_OR_ARRAY_EXTRACT_RE.finditer(body):
        inferred[m.group(1)] = "float | ArrayLike"
    return inferred


def _is_optional_rust_type(rust_ty: str) -> bool:
    t = " ".join(rust_ty.strip().split())
    return t.startswith("Option<") and t.endswith(">")


def _is_pyany_rust_type(rust_ty: str) -> bool:
    t = " ".join(rust_ty.strip().split())
    if t.startswith("Option<") and t.endswith(">"):
        t = t[len("Option<") : -1].strip()
    return "PyAny" in t or "PyObject" in t


_FN_DECL_RE = re.compile(
    r"(?:pub(?:\([^)]*\))?\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:<[^>]*>)?\s*\(",
    re.MULTILINE,
)


def _extract_rust_fn_types() -> tuple[
    dict[str, tuple[dict[str, str], str]],
    dict[str, tuple[dict[str, str], str]],
]:
    """Parse Rust parameter & return types from ``crates/plotato-py/src`` (read-only).

    Returns ``(module_fn_types, figure_handle_method_types)`` where each entry maps
    Python symbol name -> ``({param_name: py_type}, return_py_type)``.
    """
    mod_types: dict[str, tuple[dict[str, str], str]] = {}
    fh_types: dict[str, tuple[dict[str, str], str]] = {}
    # First pass: collect body-level array-extraction inference for helper functions
    # (e.g. `sci_bindings/*.rs::sci_*` and `figure/helpers.rs::py_*`) so 1-hop
    # PyO3 wrapper methods inherit accurate `ArrayLike` annotations automatically.
    helper_inferred: dict[str, dict[str, str]] = {}

    all_rs_files = [
        p
        for p in sorted(PYO3_SRC.rglob("*.rs"))
        if "tests" not in p.parts and p.stem != "tests"
    ]

    for rs_path in all_rs_files:
        src = rs_path.read_text(encoding="utf-8")
        for m in _FN_DECL_RE.finditer(src):
            fn_name = m.group(1)
            if not fn_name.startswith(("sci_", "py_")):
                continue
            open_idx = m.end() - 1
            depth = 0
            close_idx = -1
            for i in range(open_idx, len(src)):
                ch = src[i]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        close_idx = i
                        break
            if close_idx < 0:
                continue
            brace_idx = src.find("{", close_idx + 1)
            if brace_idx < 0:
                continue
            body = _extract_brace_body(src, brace_idx)
            inferred = _infer_pyany_param_kinds(body)
            if inferred:
                helper_inferred[fn_name] = inferred

    def _scan_file(path: Path, target: dict[str, tuple[dict[str, str], str]]) -> None:
        src = path.read_text(encoding="utf-8")
        # Track #[pyo3(name = "...")] overrides right above a fn declaration.
        for m in _FN_DECL_RE.finditer(src):
            fn_name = m.group(1)
            # Check preceding attribute window (up to 600 chars before fn)
            pre = src[max(0, m.start() - 600) : m.start()]
            # Only inspect attributes immediately preceding this fn declaration.
            py_name = fn_name
            last_sep = max(pre.rfind("}"), pre.rfind(";"))
            attr_block = pre[last_sep + 1 :] if last_sep >= 0 else pre
            name_m = re.search(r'name\s*=\s*"([^"]+)"', attr_block)
            if name_m:
                py_name = name_m.group(1)
            if "#[new]" in attr_block:
                py_name = "__init__"

            # Extract balanced parameter list starting at m.end() - 1
            open_idx = m.end() - 1
            depth = 0
            close_idx = -1
            for i in range(open_idx, len(src)):
                ch = src[i]
                if ch == "(":
                    depth += 1
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        close_idx = i
                        break
            if close_idx < 0:
                continue
            params_raw = src[open_idx + 1 : close_idx]

            # Extract return type between ')' and '{'
            brace_idx = src.find("{", close_idx + 1)
            if brace_idx < 0:
                continue
            ret_chunk = src[close_idx + 1 : brace_idx].strip()
            ret_rust = ""
            if ret_chunk.startswith("->"):
                ret_rust = ret_chunk[2:].strip()
                # Drop trailing `where ...` clause if present
                where_idx = ret_rust.find(" where ")
                if where_idx >= 0:
                    ret_rust = ret_rust[:where_idx].strip()

            body = _extract_brace_body(src, brace_idx)
            inferred_kinds = _infer_pyany_param_kinds(body)
            # Follow 1-hop delegation to `self.sci_*` / `figure::py_*` helpers
            for dm in _DELEGATE_CALL_RE.finditer(body):
                callee = dm.group(1) or dm.group(2)
                if callee and callee in helper_inferred:
                    for k, v in helper_inferred[callee].items():
                        inferred_kinds.setdefault(k, v)

            param_map: dict[str, str] = {}
            for p_raw in _split_top_level(params_raw, rust_mode=True):
                p_clean = p_raw.strip()
                if not p_clean or p_clean in ("self", "&self", "&mut self"):
                    continue
                if ":" not in p_clean:
                    continue
                # Strip leading attributes like #[pyo3(...)] or mut
                p_clean = re.sub(r"#\[[^\]]*\]\s*", "", p_clean).strip()
                pname, pty = p_clean.split(":", 1)
                pname = re.sub(r"^mut\s+", "", pname.strip()).strip()
                pty_s = pty.strip()
                if "Python<" in pty_s:
                    continue
                py_ann = _rust_type_to_py(pty_s, is_return=False)
                if py_ann == "Any" and _is_pyany_rust_type(pty_s):
                    inferred = inferred_kinds.get(pname)
                    if inferred is not None:
                        py_ann = (
                            f"{inferred} | None"
                            if _is_optional_rust_type(pty_s)
                            else inferred
                        )
                param_map[pname] = py_ann

            ret_py = (
                "None"
                if py_name == "__init__"
                else _rust_type_to_py(ret_rust, is_return=True)
            )
            # Prefer explicit pyfunctions / pymethods over internal helpers
            if py_name not in target or (
                any(
                    tag in attr_block
                    for tag in (
                        "#[pyfunction]",
                        "#[pyo3(",
                        "#[staticmethod]",
                        "#[new]",
                        "#[getter]",
                    )
                )
            ):
                target[py_name] = (param_map, ret_py)

    for rs_path in all_rs_files:
        rel_parts = rs_path.relative_to(PYO3_SRC).parts
        if rel_parts[0] == "figure":
            if len(rel_parts) >= 2 and rel_parts[1] in ("helpers.rs", "helpers"):
                continue
            _scan_file(rs_path, fh_types)
        else:
            _scan_file(rs_path, mod_types)
    return mod_types, fh_types


def _format_default(val: str) -> str:
    """Normalize a PyO3 ``__text_signature__`` default token to valid stub syntax."""
    v = val.strip()
    if v in ("None", "True", "False", "..."):
        return v
    # Check if valid Python literal (int, float, str, tuple, list)
    try:
        ast.parse(v, mode="eval")
        return v
    except SyntaxError:
        return "..."


def _render_signature(
    name: str,
    text_sig: str,
    param_types: dict[str, str],
    ret_type: str,
    *,
    is_method: bool,
    is_static: bool,
    indent: str = "",
) -> list[str]:
    """Render a function or method stub declaration from ``__text_signature__``."""
    sig_inner = text_sig.strip()
    if sig_inner.startswith("(") and sig_inner.endswith(")"):
        sig_inner = sig_inner[1:-1]
    raw_params = _split_top_level(sig_inner, rust_mode=False)

    rendered_params: list[str] = []
    if is_method and not is_static:
        rendered_params.append("self")

    for tok in raw_params:
        t = tok.strip()
        if not t or t in ("$self", "$cls", "$module", "$type"):
            continue
        if t in ("/", "*"):
            rendered_params.append(t)
            continue
        # Split default value on top-level '='
        eq_idx = -1
        depth = 0
        in_str: str | None = None
        for idx, ch in enumerate(t):
            if in_str is not None:
                if ch == in_str:
                    in_str = None
                continue
            if ch in ('"', "'"):
                in_str = ch
            elif ch in "([":
                depth += 1
            elif ch in ")]":
                depth = max(0, depth - 1)
            elif ch == "=" and depth == 0:
                eq_idx = idx
                break
        if eq_idx >= 0:
            pname = t[:eq_idx].strip()
            default_s = _format_default(t[eq_idx + 1 :])
        else:
            pname = t
            default_s = None

        star_prefix = ""
        clean_name = pname
        if clean_name.startswith("**"):
            star_prefix = "**"
            clean_name = clean_name[2:]
        elif clean_name.startswith("*"):
            star_prefix = "*"
            clean_name = clean_name[1:]

        ann = param_types.get(clean_name, "Any")
        if default_s == "None" and ann != "Any" and not ann.endswith(" | None"):
            ann = f"{ann} | None"

        if default_s is not None:
            rendered_params.append(f"{star_prefix}{clean_name}: {ann} = {default_s}")
        else:
            rendered_params.append(f"{star_prefix}{clean_name}: {ann}")

    lines: list[str] = []
    if is_static:
        lines.append(f"{indent}@staticmethod")
    joined = ", ".join(rendered_params)
    one_line = f"{indent}def {name}({joined}) -> {ret_type}: ..."
    if len(one_line) <= 88:
        lines.append(one_line)
    else:
        lines.append(f"{indent}def {name}(")
        for p in rendered_params:
            lines.append(f"{indent}    {p},")
        lines.append(f"{indent}) -> {ret_type}: ...")
    return lines


def generate_stub_source() -> str:
    """Generate the complete ``python/plotato/_plotato.pyi`` source text."""
    if str(PY_ROOT) not in sys.path:
        sys.path.insert(0, str(PY_ROOT))
    import plotato._plotato as ext

    mod_types, fh_types = _extract_rust_fn_types()

    out: list[str] = [
        '"""Type stubs for the compiled PyO3 ``plotato._plotato`` extension module.',
        "",
        "Auto-generated by ``scripts/generate_pyi_stub.py`` from the extension",
        "signatures and ``crates/plotato-py`` Rust type definitions.",
        '"""',
        "",
        "from collections.abc import Sequence",
        "from typing import Any",
        "",
        "from ._typing import ArrayLike",
        "",
        "class FigureHandle:",
    ]

    # __init__
    fh_cls = ext.FigureHandle
    init_sig = getattr(fh_cls, "__text_signature__", None)
    if isinstance(init_sig, str):
        p_types, _ = fh_types.get("__init__", ({}, "None"))
        out.extend(
            _render_signature(
                "__init__",
                init_sig,
                p_types,
                "None",
                is_method=True,
                is_static=False,
                indent="    ",
            )
        )

    # Properties first, then staticmethods, then instance methods (all sorted)
    props: list[str] = []
    statics: list[tuple[str, str]] = []
    methods: list[tuple[str, str]] = []

    for name in sorted(dir(fh_cls)):
        if name.startswith("__"):
            continue
        raw = fh_cls.__dict__.get(name)
        if type(raw).__name__ == "getset_descriptor":
            props.append(name)
            continue
        ts = getattr(getattr(fh_cls, name), "__text_signature__", None)
        if not isinstance(ts, str):
            ts = "(*args, **kwargs)"
        if ts.startswith("($self"):
            methods.append((name, ts))
        else:
            statics.append((name, ts))

    for pname in props:
        _, ret_t = fh_types.get(pname, ({}, "Any"))
        out.append("    @property")
        out.append(f"    def {pname}(self) -> {ret_t}: ...")

    for mname, ts in statics:
        p_types, ret_t = fh_types.get(mname, ({}, "Any"))
        out.extend(
            _render_signature(
                mname,
                ts,
                p_types,
                ret_t,
                is_method=True,
                is_static=True,
                indent="    ",
            )
        )

    for mname, ts in methods:
        p_types, ret_t = fh_types.get(mname, ({}, "Any"))
        out.extend(
            _render_signature(
                mname,
                ts,
                p_types,
                ret_t,
                is_method=True,
                is_static=False,
                indent="    ",
            )
        )

    out.append("")

    # Module-level functions
    for fname in sorted(dir(ext)):
        if fname.startswith("__"):
            continue
        obj = getattr(ext, fname)
        if inspect.isclass(obj):
            continue
        ts = getattr(obj, "__text_signature__", None)
        if not isinstance(ts, str):
            ts = "(*args, **kwargs)"
        p_types, ret_t = mod_types.get(fname, ({}, "Any"))
        out.extend(
            _render_signature(
                fname,
                ts,
                p_types,
                ret_t,
                is_method=False,
                is_static=False,
                indent="",
            )
        )

    return "\n".join(out) + "\n"


def _maybe_ruff_format(src: str) -> str:
    """Format generated stub text via ``ruff format`` when available."""
    ruff_bin = shutil.which("ruff")
    if not ruff_bin:
        return src
    proc = subprocess.run(
        [ruff_bin, "format", "--stdin-filename", str(OUT_PYI), "-"],
        input=src,
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.stdout if proc.returncode == 0 else src


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate or verify python/plotato/_plotato.pyi"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify python/plotato/_plotato.pyi is up to date without writing.",
    )
    args = parser.parse_args()

    src = _maybe_ruff_format(generate_stub_source())
    # Validate syntax via ast.parse
    ast.parse(src, filename=str(OUT_PYI))

    if args.check:
        if not OUT_PYI.exists():
            print(f"MISSING: {OUT_PYI}", file=sys.stderr)
            return 1
        existing = OUT_PYI.read_text(encoding="utf-8")
        if existing != src:
            print(
                f"DRIFT: {OUT_PYI} differs from generated stub. "
                "Run: python scripts/generate_pyi_stub.py",
                file=sys.stderr,
            )
            return 1
        print(f"OK: {OUT_PYI} matches compiled _plotato extension.")
        return 0

    OUT_PYI.write_text(src, encoding="utf-8")
    print(f"Wrote {OUT_PYI} ({len(src.splitlines())} lines).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
