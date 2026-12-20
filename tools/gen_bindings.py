#!/usr/bin/env python3
"""Cross-language API adapter generator for Plotato.

Reads `schema/api_ops.json` (single source of truth) and emits synchronized
adapter definitions for:
  - Python: python/plotato/_generated_ops.py
  - Julia:  julia/src/generated_ops.jl
  - C99:    include/plotato_ops.h
  - Rust:   crates/plotato/src/generated_ops.rs

Usage:
  python3 tools/gen_bindings.py           # regenerate all language adapters
  python3 tools/gen_bindings.py --check   # verify files are up-to-date (for CI)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = REPO_ROOT / "schema" / "api_ops.json"

BANNER_HASH = "# AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.\n"
BANNER_SLASH = "// AUTO-GENERATED from schema/api_ops.json by tools/gen_bindings.py — DO NOT EDIT.\n"

PY_TYPES = {
    "f64_slice": "Sequence[float]",
    "f64": "float",
    "usize": "int",
    "str": "str",
    "opt_str": "str | None",
    "opt_f64": "float | None",
}

RS_TYPES = {
    "f64_slice": "&[f64]",
    "f64": "f64",
    "usize": "usize",
    "str": "&str",
    "opt_str": "Option<&str>",
    "opt_f64": "Option<f64>",
}

JL_TYPES = {
    "f64_slice": "AbstractVector{<:Real}",
    "f64": "Real",
    "usize": "Integer",
    "str": "AbstractString",
    "opt_str": "Union{AbstractString, Nothing}",
    "opt_f64": "Union{Real, Nothing}",
}


def py_default(val: Any) -> str:
    if val is None:
        return "None"
    return repr(val)


def jl_default(val: Any) -> str:
    if val is None:
        return "nothing"
    if isinstance(val, str):
        return json.dumps(val)
    return str(val)


def gen_python(schema: dict[str, Any]) -> str:
    lines = [
        BANNER_HASH,
        '"""Generated typed Python adapter signatures derived from schema/api_ops.json."""\n',
        "from __future__ import annotations\n",
        "from collections.abc import Sequence",
        "from typing import Any\n",
        "OP_SCHEMA_VERSION: str = " + repr(schema["version"]),
        "GENERATED_OPS: tuple[str, ...] = (",
    ]
    for op in schema["ops"]:
        lines.append(f"    {op['name']!r},")
    lines.append(")\n")

    for op in schema["ops"]:
        req: list[str] = []
        opt: list[str] = []
        for p in op["params"]:
            ty = PY_TYPES[p["type"]]
            if "default" in p:
                opt.append(f"{p['name']}: {ty} = {py_default(p['default'])}")
            else:
                req.append(f"{p['name']}: {ty}")
        sig_parts = ["ax: Any", *req]
        if opt:
            sig_parts.extend(["*", *opt])
        sig = ", ".join(sig_parts)
        lines.append(f"def {op['name']}({sig}) -> Any:")
        lines.append(f'    """{op["doc"]}"""')
        kw_pass = ", ".join(f"{p['name']}={p['name']}" for p in op["params"] if "default" in p)
        pos_pass = ", ".join(p["name"] for p in op["params"] if "default" not in p)
        call_args = ", ".join(x for x in (pos_pass, kw_pass) if x)
        lines.append(f"    return getattr(ax, {op['name']!r})({call_args})\n")

    return "\n".join(lines) + "\n"


def gen_julia(schema: dict[str, Any]) -> str:
    lines = [
        BANNER_HASH,
        "const GENERATED_OP_SCHEMA_VERSION = " + json.dumps(schema["version"]),
        "const GENERATED_OPS = (" + ", ".join(f":{op['name']}" for op in schema["ops"]) + ")\n",
    ]
    for op in schema["ops"]:
        pos = []
        kw = []
        for p in op["params"]:
            jty = JL_TYPES[p["type"]]
            if "default" in p:
                kw.append(f"{p['name']}::{jty}={jl_default(p['default'])}")
            else:
                pos.append(f"{p['name']}::{jty}")
        args = ", ".join(["ax", *pos])
        if kw:
            args += "; " + ", ".join(kw)
        lines.append(f'"""{op["doc"]}"""')
        lines.append(f"function _generated_{op['name']}({args})")
        lines.append(f"    return (op={json.dumps(op['name'])}, ax=ax)")
        lines.append("end\n")
    return "\n".join(lines) + "\n"


def gen_c_header(schema: dict[str, Any]) -> str:
    lines = [
        BANNER_SLASH,
        "#ifndef PLOTATO_OPS_H",
        "#define PLOTATO_OPS_H\n",
        "#include <stddef.h>",
        "#include <stdint.h>",
        '#include "plotato.h"\n',
        "#ifdef __cplusplus",
        'extern "C" {',
        "#endif\n",
    ]
    for op in schema["ops"]:
        lines.append(f"/** {op['doc']} */")
        c_params = ["PlotatoFigure *fig", "uint32_t axes_idx"]
        for p in op["params"]:
            t = p["type"]
            n = p["name"]
            if t == "f64_slice":
                c_params.extend([f"const double *{n}", f"size_t {n}_len"])
            elif t == "usize":
                c_params.append(f"size_t {n}")
            elif t in ("str", "opt_str"):
                c_params.append(f"const char *{n}")
            elif t in ("f64", "opt_f64"):
                c_params.append(f"double {n}")
        lines.append(f"int32_t {op['c_name']}(")
        lines.append("    " + ",\n    ".join(c_params))
        lines.append(");\n")

    lines.extend(["#ifdef __cplusplus", "}", "#endif\n", "#endif /* PLOTATO_OPS_H */\n"])
    return "\n".join(lines)


def gen_rust(schema: dict[str, Any]) -> str:
    lines = [
        BANNER_SLASH,
        "//! Metadata describing cross-language Plotato API operations from `schema/api_ops.json`.\n",
        "#[derive(Debug, Clone, Copy, PartialEq, Eq)]",
        "pub struct GeneratedOpMeta {",
        "    pub name: &'static str,",
        "    pub julia_name: &'static str,",
        "    pub c_symbol: &'static str,",
        "    pub doc: &'static str,",
        "}\n",
        f'pub const GENERATED_OP_SCHEMA_VERSION: &str = "{schema["version"]}";\n',
        "pub const GENERATED_OPS: &[GeneratedOpMeta] = &[",
    ]
    for op in schema["ops"]:
        lines.append("    GeneratedOpMeta {")
        lines.append(f'        name: "{op["name"]}",')
        lines.append(f'        julia_name: "{op["julia_name"]}",')
        lines.append(f'        c_symbol: "{op["c_name"]}",')
        lines.append(f'        doc: "{op["doc"]}",')
        lines.append("    },")
    lines.append("];\n")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate cross-language Plotato API adapters.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any generated file is out of date.")
    args = parser.parse_args()

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    targets = {
        REPO_ROOT / "python" / "plotato" / "_generated_ops.py": gen_python(schema),
        REPO_ROOT / "julia" / "src" / "generated_ops.jl": gen_julia(schema),
        REPO_ROOT / "include" / "plotato_ops.h": gen_c_header(schema),
        REPO_ROOT / "crates" / "plotato" / "src" / "generated_ops.rs": gen_rust(schema),
    }

    stale: list[Path] = []
    for path, content in targets.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if args.check:
            if current != content:
                stale.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {path.relative_to(REPO_ROOT)} ({len(content):,} bytes)")

    if args.check:
        if stale:
            print("Stale generated adapter files (run `python3 tools/gen_bindings.py`):", file=sys.stderr)
            for p in stale:
                print(f"  - {p.relative_to(REPO_ROOT)}", file=sys.stderr)
            return 1
        print("All 4 cross-language generated adapters are up to date.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
