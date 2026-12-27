#!/usr/bin/env python3
"""Introspect Plotato's real public API across Python, Rust, Julia, and C ABI.

Resolves delegated plotting helpers (extra_plots, plot_types, plot3d), extracts
real parameters, types, defaults, return annotations, curated parameter docs,
runnable examples, and live Plotato SVG previews.

Writes website/src/data/api_reference.json for /api and /api/[slug].
"""

from __future__ import annotations

import argparse
import dataclasses  # noqa: F401
import inspect
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from _api_index.builder import (  # noqa: F401, TC004
        check_api_docs,
        extract_projections,
        generate_payload,
        load_existing_entries,
        preserve_curated_fields,
        sanitize_entries_rst,
    )
    from _api_index.config import (  # noqa: F401, TC004
        COMMON_PARAM_DOCS,
        EXPLORER_ASTRO,
        ICON_MAP,
        INDEXED_CLASSES,
        OUT_JSON,
        REPO_ROOT,
        SCI_SUBMODULES,
        Axes,
        Figure,
        bio,
        chem,
        extra_plots,
        plot3d,
        plot_types,
        plt,
        sci_proj,
    )
    from _api_index.curated import (  # noqa: F401
        CURATED_EXAMPLES,
    )
    from _api_index.extractors import (  # noqa: F401
        RST_DOUBLE_BACKTICK_RE,
        SPHINX_ROLE_RE,
        build_entry,
        classify_axes_method,
        classify_python_top,
        clean_annotation,
        clean_default,
        clean_rst_inline,
        clean_summary,
        default_example,
        extract_c_abi,
        extract_julia_api,
        extract_params,
        extract_python_api,
        extract_r_api,
        extract_rust_api,
        format_sig,
        is_autogen_stub_example,
        is_self_contained_python_example,
        make_slug,
        parse_doc_rich,
        parse_doc_sections,
        resolve_delegated,
    )


def _load_api_index() -> dict[str, Any]:
    """Load this checkout's private ``_api_index`` package under an isolated name.

    The package is imported from ``Path(__file__).parent / "_api_index"`` under a
    name derived from ``__name__`` and the resolved package directory, so two
    checkouts loaded into one interpreter never share ``REPO_ROOT``/``OUT_JSON``,
    and neither ``sys.path`` nor a global ``sys.modules["_api_index"]`` is touched.
    """
    import hashlib
    import importlib
    import importlib.util

    pkg_dir = Path(__file__).resolve().parent / "_api_index"
    digest = hashlib.sha256(str(pkg_dir).encode("utf-8")).hexdigest()[:16]
    owner = re.sub(r"\W", "_", __name__)
    pkg_name = f"_api_index_{owner}_{digest}"
    if pkg_name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            pkg_name,
            pkg_dir / "__init__.py",
            submodule_search_locations=[str(pkg_dir)],
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot load API index package from {pkg_dir}")
        pkg = importlib.util.module_from_spec(spec)
        sys.modules[pkg_name] = pkg
        try:
            spec.loader.exec_module(pkg)
        except BaseException:
            sys.modules.pop(pkg_name, None)
            raise
    return {
        sub: importlib.import_module(f"{pkg_name}.{sub}")
        for sub in (
            "config",
            "curated",
            "c_examples",
            "parsers",
            "extractors",
            "builder",
        )
    }


def _rebind_here(fn: Any) -> Any:
    """Copy ``fn`` with ``__globals__`` set to this module's namespace.

    Re-exported helpers then resolve globals such as ``OUT_JSON``, ``REPO_ROOT``,
    or ``extract_rust_api`` through ``generate_api_index`` itself, exactly as in the
    pre-split single-file script, so reassigning them on an imported module works.
    """
    import types

    rebound = types.FunctionType(
        fn.__code__, globals(), fn.__name__, fn.__defaults__, fn.__closure__
    )
    rebound.__kwdefaults__ = fn.__kwdefaults__
    rebound.__annotations__ = dict(fn.__annotations__)
    rebound.__doc__ = fn.__doc__
    rebound.__dict__.update(fn.__dict__)
    rebound.__module__ = __name__
    rebound.__qualname__ = fn.__qualname__
    return rebound


# Re-export every helper so existing `from generate_api_index import ...` callers keep working.
_EXPORTS: dict[str, tuple[str, ...]] = {
    "builder": (
        "check_api_docs",
        "extract_projections",
        "generate_payload",
        "load_existing_entries",
        "preserve_curated_fields",
        "sanitize_entries_rst",
    ),
    "config": (
        "COMMON_PARAM_DOCS",
        "EXPLORER_ASTRO",
        "ICON_MAP",
        "INDEXED_CLASSES",
        "OUT_JSON",
        "REPO_ROOT",
        "SCI_SUBMODULES",
        "Axes",
        "Figure",
        "bio",
        "chem",
        "extra_plots",
        "plot3d",
        "plot_types",
        "plt",
        "sci_proj",
    ),
    "curated": ("CURATED_EXAMPLES",),
    "c_examples": ("build_c_abi_example",),
    "parsers": (
        "clean_doc_param_type",
        "clean_rst_inline",
        "clean_summary",
        "find_delegation_target",
        "is_autogen_stub_example",
        "is_self_contained_python_example",
        "parse_c_doc",
        "parse_c_params",
        "parse_doc_rich",
        "parse_julia_doc",
        "parse_julia_params",
        "parse_r_source_file",
        "parse_rd_file",
        "parse_rust_doc",
        "parse_rust_fn_signature",
    ),
    "extractors": (
        "RST_DOUBLE_BACKTICK_RE",
        "SPHINX_ROLE_RE",
        "_R_FILE_GROUPS",
        "_collect_rust_doc_lines",
        "_extract_class_members",
        "_find_julia_def",
        "_parse_rust_type_fields",
        "_select_param_type",
        "build_entry",
        "classify_axes_method",
        "classify_python_top",
        "clean_annotation",
        "clean_default",
        "clean_rst_inline",
        "clean_summary",
        "default_example",
        "extract_c_abi",
        "extract_julia_api",
        "extract_params",
        "extract_python_api",
        "extract_r_api",
        "extract_rust_api",
        "format_sig",
        "is_autogen_stub_example",
        "is_self_contained_python_example",
        "make_slug",
        "parse_doc_rich",
        "parse_doc_sections",
        "resolve_delegated",
    ),
}
_MODULES = _load_api_index()
for _sub, _names in _EXPORTS.items():
    for _name in _names:
        _obj = getattr(_MODULES[_sub], _name)
        if (
            _sub not in ("parsers", "c_examples")
            and inspect.isfunction(_obj)
            and _obj.__module__ == _MODULES[_sub].__name__
        ):
            _obj = _rebind_here(_obj)
        globals()[_name] = _obj
del _EXPORTS, _MODULES, _sub, _names, _name, _obj
del _load_api_index, _rebind_here, TYPE_CHECKING

# Module-level annotations of the re-exported tables, identical to the pre-split script.
__annotations__ = {
    "SCI_SUBMODULES": "tuple[tuple[str, Any, str], ...]",
    "ICON_MAP": "dict[str, str]",
    "COMMON_PARAM_DOCS": "dict[str, str]",
    "CURATED_EXAMPLES": "dict[str, dict[str, Any]]",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or verify Plotato API reference JSON."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify api_reference.json covers all public Python APIs, matches explorer slugs, and has no drift.",
    )
    args = parser.parse_args()
    if args.check:
        raise SystemExit(check_api_docs())

    existing = load_existing_entries(OUT_JSON)
    payload = generate_payload(existing)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Generated rich API reference:", payload["counts"])
    cq = next(e for e in payload["python"]["axes"] if e["name"] == "curved_quiver")
    print(
        f"Sample ax.curved_quiver -> slug={cq['slug']}, params={len(cq['params'])}, icon={cq['icon']}"
    )


if __name__ == "__main__":
    main()
