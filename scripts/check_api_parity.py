#!/usr/bin/env python3
"""Verify 4-language API parity across Rust, Python, C99 FFI, and Julia.

Ensures every scientific plotting entry point in `crates/plotato/src/sci.rs`
has matching bindings in Python (`plotato`), C99 FFI (`crates/plotato-ffi/src/lib.rs`),
and Julia (`julia/src/Plotato.jl`), outside a small explicit allowlist of
genuinely language-specific helpers.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Rust facade methods in `crates/plotato/src/sci.rs` mapped to their expected
# (python_symbol, c_ffi_fn, julia_fn) equivalents.
# If a new `pub fn` is added to `crates/plotato/src/sci.rs`, it MUST be mapped
# here (or added to `RUST_ONLY_EXEMPT` with a clear reason) so CI enforces
# 4-language parity automatically.
SCI_PARITY_MAP: dict[str, tuple[str, str, str]] = {
    "builtin_geo_projections": (
        "available_geo_projections",
        "plotato_set_axes_geo",
        "geo_projection_names",
    ),
    "broken_x": ("broken_axes", "plotato_configure_broken_axes", "broken_axes!"),
    "broken_y": ("broken_axes", "plotato_configure_broken_axes", "broken_axes!"),
    "broken_x_row": ("broken_axes", "plotato_configure_broken_axes", "broken_axes!"),
    "broken_y_col": ("broken_axes", "plotato_configure_broken_axes", "broken_axes!"),
    "geo_named": ("Proj", "plotato_set_axes_geo", "geo!"),
    "geo_raster": ("geo_raster", "plotato_add_geo_raster", "geo_raster!"),
    "datashade": ("datashade", "plotato_add_datashade_points", "datashade!"),
    "datashade_lines": ("datashade", "plotato_add_datashade_lines", "datashade_lines!"),
    "datashade_categorical": (
        "datashade",
        "plotato_add_datashade_categorical",
        "datashade_categorical!",
    ),
    "logicle_x": ("LogicleScale", "plotato_format_axes", "xscale!"),
    "logicle_y": ("LogicleScale", "plotato_format_axes", "yscale!"),
    "logicle_x_with": ("LogicleScale", "plotato_format_axes", "xscale!"),
    "logicle_y_with": ("LogicleScale", "plotato_format_axes", "yscale!"),
    "stereonet_grid": ("stereonet", "plotato_add_stereonet_grid", "stereonet_grid!"),
    "stereonet_planes": (
        "stereonet",
        "plotato_add_stereonet_planes",
        "stereonet_planes!",
    ),
    "stereonet_poles": ("stereonet", "plotato_add_stereonet_poles", "stereonet_poles!"),
    "stereonet_plane_poles": (
        "stereonet",
        "plotato_add_stereonet_poles",
        "stereonet_poles!",
    ),
    "stereonet_small_circle": (
        "stereonet",
        "plotato_add_stereonet_small_circle",
        "stereonet_small_circle!",
    ),
    "ipf_triangle": ("ipf_triangle", "plotato_add_ipf_triangle", "ipf_triangle!"),
    "smith_grid": ("smith", "plotato_add_smith_grid", "smith_grid!"),
    "smith_impedance": ("smith", "plotato_add_smith_impedance", "smith_impedance!"),
    "skewt_grid": ("skewt", "plotato_add_skewt_grid", "skewt_grid!"),
    "skewt_sounding": ("skewt", "plotato_add_skewt_sounding", "skewt_sounding!"),
    "poincare_grid": ("poincare", "plotato_add_poincare_grid", "poincare_grid!"),
    "poincare_geodesics": (
        "poincare",
        "plotato_add_poincare_geodesics",
        "poincare_geodesics!",
    ),
    "poincare_nodes": ("poincare", "plotato_add_poincare_nodes", "poincare_nodes!"),
    "quaternary_frame": (
        "quaternary",
        "plotato_add_quaternary_frame",
        "quaternary_frame!",
    ),
    "quaternary_scatter": (
        "quaternary",
        "plotato_add_quaternary_scatter",
        "quaternary_scatter!",
    ),
    "quaternary_line": (
        "quaternary",
        "plotato_add_quaternary_line",
        "quaternary_line!",
    ),
    "energy_diagram": (
        "energy_diagram",
        "plotato_add_energy_diagram",
        "energy_diagram!",
    ),
    "nmr_spectrum": ("nmr_spectrum", "plotato_add_nmr_spectrum", "nmr_spectrum!"),
    "ir_spectrum": ("ir_spectrum", "plotato_add_ir_spectrum", "ir_spectrum!"),
    "ms_mirror": ("ms_mirror", "plotato_add_ms_mirror", "ms_mirror!"),
    "cyclic_voltammetry": (
        "cyclic_voltammetry",
        "plotato_add_cyclic_voltammetry",
        "cyclic_voltammetry!",
    ),
    "nyquist": ("nyquist", "plotato_add_nyquist", "nyquist!"),
    "bode_magnitude": ("bode", "plotato_add_bode_magnitude", "bode_magnitude!"),
    "bode_phase": ("bode", "plotato_add_bode_phase", "bode_phase!"),
    "arrhenius": ("arrhenius", "plotato_add_arrhenius", "arrhenius!"),
    "tie_line": ("tie_line", "plotato_add_tie_line", "tie_line!"),
    "ternary_tie_line": ("tie_line", "plotato_add_tie_line", "tie_line!"),
    "molecule2d": ("molecule2d", "plotato_add_molecule2d_preset", "molecule2d!"),
    "stat_brackets": ("stat_annotate", "plotato_add_stat_bracket", "stat_bracket!"),
    "dendrogram": ("dendrogram", "plotato_add_dendrogram", "dendrogram!"),
    "kaplan_meier": ("kaplan_meier", "plotato_add_kaplan_meier", "kaplan_meier!"),
    "risk_table": ("kaplan_meier", "plotato_add_risk_table", "risk_table!"),
    "dose_response": ("dose_response", "plotato_add_dose_response", "dose_response!"),
    "manhattan": ("manhattan", "plotato_add_manhattan", "manhattan!"),
    "miami": ("miami", "plotato_add_miami", "miami!"),
    "scrna_dotplot": ("dotplot", "plotato_add_scrna_dotplot", "scrna_dotplot!"),
    "upset_bars": ("upset", "plotato_add_upset_bars", "upset_bars!"),
    "upset_matrix": ("upset", "plotato_add_upset_matrix", "upset_matrix!"),
    "upset_set_sizes": ("upset", "plotato_add_upset_set_sizes", "upset_set_sizes!"),
    "gene_track": ("gene_track", "plotato_add_gene_track", "gene_track!"),
    "seqlogo": ("seqlogo", "plotato_add_seqlogo", "seqlogo!"),
    "phylo_tree": ("phylo_tree", "plotato_add_phylo_tree", "phylo_tree!"),
    "waterfall": ("waterfall", "plotato_add_waterfall", "waterfall!"),
    "swimmer": ("swimmer", "plotato_add_swimmer", "swimmer!"),
    "oncoprint": ("oncoprint", "plotato_add_oncoprint", "oncoprint!"),
    "ramachandran": ("ramachandran", "plotato_add_ramachandran", "ramachandran!"),
    "circos_ideogram": ("circos", "plotato_add_circos_ideogram", "circos!"),
    "cytometry_gate": (
        "cytometry_gate",
        "plotato_add_cytometry_gate",
        "cytometry_gate!",
    ),
    "available_journals": (
        "available_journals",
        "plotato_apply_journal_preset",
        "journal_preset!",
    ),
    "journal_preset": (
        "journal_preset",
        "plotato_apply_journal_preset",
        "journal_preset!",
    ),
    "adjust_text": (
        "adjust_text",
        "plotato_add_adjusted_labels",
        "adjust_text!",
    ),
}

# Language-specific Rust helpers that intentionally do not need 1:1 FFI/Julia mirrors.
RUST_ONLY_EXEMPT: dict[str, str] = {}

# Core figure/accessibility parity entries outside `crates/plotato/src/sci.rs`
# mapped as `rust_symbol -> (python_symbol, c_ffi_fn, julia_fn)`.
CORE_PARITY_MAP: dict[str, tuple[str, str, str]] = {
    "Figure::check": ("check", "plotato_figure_check_json", "check_figure"),
    "Figure::to_cvd_png": ("simulate_cvd", "plotato_figure_to_cvd_png", "to_cvd_png"),
    "simulate_cvd_rgb": ("simulate_cvd", "plotato_simulate_cvd_rgb", "simulate_cvd"),
    "Figure::apply_patch": (
        "apply_patch",
        "plotato_figure_apply_patch",
        "apply_patch!",
    ),
}


def _count_params(arg_list: str, *, is_c: bool) -> int:
    cleaned = arg_list.strip()
    if not cleaned or (is_c and cleaned == "void"):
        return 0
    return len([part for part in cleaned.split(",") if part.strip()])


def _extract_ffi_exports(ffi_rs: str) -> dict[str, int]:
    prod = ffi_rs.split("#[cfg(test)]", 1)[0]
    exports: dict[str, int] = {}
    pattern = re.compile(
        r'pub\s+(?:unsafe\s+)?extern\s+"C"\s+fn\s+([a-zA-Z0-9_]+)\s*\(([^)]*)\)',
        re.DOTALL,
    )
    for m in pattern.finditer(prod):
        exports[m.group(1)] = _count_params(m.group(2), is_c=False)
    return exports


def _extract_header_declarations(plotato_h: str) -> dict[str, int]:
    # Strip C block and line comments before extracting prototypes.
    no_comments = re.sub(r"/\*.*?\*/", "", plotato_h, flags=re.DOTALL)
    no_comments = re.sub(r"//[^\n]*", "", no_comments)
    decls: dict[str, int] = {}
    pattern = re.compile(r"\b(plotato_[a-zA-Z0-9_]+)\s*\(([^;]*?)\)\s*;", re.DOTALL)
    for m in pattern.finditer(no_comments):
        decls[m.group(1)] = _count_params(m.group(2), is_c=True)
    return decls


def main() -> int:
    sci_rs = (REPO_ROOT / "crates/plotato/src/sci.rs").read_text(encoding="utf-8")
    ffi_rs = (REPO_ROOT / "crates/plotato-ffi/src/lib.rs").read_text(encoding="utf-8")
    plotato_h = (REPO_ROOT / "include/plotato.h").read_text(encoding="utf-8")
    julia_jl = (REPO_ROOT / "julia/src/Plotato.jl").read_text(encoding="utf-8")
    py_init = (REPO_ROOT / "python/plotato/__init__.py").read_text(encoding="utf-8")
    py_axes = (REPO_ROOT / "python/plotato/axes.py").read_text(encoding="utf-8")
    py_geo = (REPO_ROOT / "python/plotato/figure.py").read_text(encoding="utf-8")

    # Strip #[cfg(test)] block from sci.rs before scanning pub fns.
    sci_prod = sci_rs.split("#[cfg(test)]")[0]
    rust_fns = sorted(set(re.findall(r"\bpub\s+fn\s+([a-zA-Z0-9_]+)\s*\(", sci_prod)))
    ffi_exports = _extract_ffi_exports(ffi_rs)
    ffi_fns = set(ffi_exports)
    header_decls = _extract_header_declarations(plotato_h)
    header_fns = set(header_decls)
    julia_fns = set(re.findall(r"\bfunction\s+([a-zA-Z0-9_!]+)\s*\(", julia_jl)) | set(
        re.findall(r"(?m)^([a-zA-Z0-9_!]+)\s*\(", julia_jl)
    )
    py_corpus = "\n".join(
        [
            py_init,
            py_axes,
            py_geo,
            (REPO_ROOT / "python/plotato/cvd.py").read_text(encoding="utf-8"),
            *[
                p.read_text(encoding="utf-8")
                for pattern in ("_axes_*.py", "_figure_*.py")
                for p in sorted((REPO_ROOT / "python/plotato").glob(pattern))
            ],
            *[
                p.read_text(encoding="utf-8")
                for sub in ("sci_proj", "chem", "bio")
                for p in (REPO_ROOT / "python/plotato" / sub).glob("*.py")
            ],
        ]
    )
    rust_core_corpus = "\n".join(
        [
            (REPO_ROOT / "crates/plotato/src/figure.rs").read_text(encoding="utf-8"),
            (REPO_ROOT / "crates/plotato-style/src/cvd.rs").read_text(encoding="utf-8"),
        ]
    )

    errors: list[str] = []

    # Assert exact 1:1 parity and parameter counts between Rust FFI and include/plotato.h.
    missing_from_header = sorted(ffi_fns - header_fns)
    extra_in_header = sorted(header_fns - ffi_fns)
    for fn in missing_from_header:
        errors.append(
            f"C99 FFI export `{fn}` in crates/plotato-ffi/src/lib.rs is missing from include/plotato.h"
        )
    for fn in extra_in_header:
        errors.append(
            f"C99 declaration `{fn}` in include/plotato.h is not exported by crates/plotato-ffi/src/lib.rs"
        )
    for fn in sorted(ffi_fns & header_fns):
        if ffi_exports[fn] != header_decls[fn]:
            errors.append(
                f"Parameter count mismatch for `{fn}`: Rust FFI has {ffi_exports[fn]}, "
                f"include/plotato.h has {header_decls[fn]}"
            )

    for fn in rust_fns:
        if fn in RUST_ONLY_EXEMPT:
            continue
        if fn not in SCI_PARITY_MAP:
            errors.append(
                f"Rust facade `sci::{fn}` is missing from SCI_PARITY_MAP in scripts/check_api_parity.py"
            )
            continue
        py_sym, c_fn, jl_fn = SCI_PARITY_MAP[fn]
        if not re.search(
            rf"\b(?:def|class)\s+{re.escape(py_sym)}\b|\b{re.escape(py_sym)}\b",
            py_corpus,
        ):
            errors.append(
                f"Python symbol `{py_sym}` (for Rust `sci::{fn}`) not found in python/plotato/"
            )
        if c_fn not in ffi_fns:
            errors.append(
                f"C99 FFI function `{c_fn}` (for Rust `sci::{fn}`) not found in crates/plotato-ffi/src/lib.rs"
            )
        if jl_fn not in julia_fns:
            errors.append(
                f"Julia function `{jl_fn}` (for Rust `sci::{fn}`) not found in julia/src/Plotato.jl"
            )

    for rust_sym, (py_sym, c_fn, jl_fn) in CORE_PARITY_MAP.items():
        rust_fn_name = rust_sym.split("::")[-1]
        if not re.search(
            rf"\bpub\s+fn\s+{re.escape(rust_fn_name)}\b", rust_core_corpus
        ):
            errors.append(
                f"Rust symbol `{rust_sym}` not found in crates/plotato/src/figure.rs or crates/plotato-style/src/cvd.rs"
            )
        if not re.search(
            rf"\b(?:def|class)\s+{re.escape(py_sym)}\b|\b{re.escape(py_sym)}\b",
            py_corpus,
        ):
            errors.append(
                f"Python symbol `{py_sym}` (for Rust `{rust_sym}`) not found in python/plotato/"
            )
        if c_fn not in ffi_fns:
            errors.append(
                f"C99 FFI function `{c_fn}` (for Rust `{rust_sym}`) not found in crates/plotato-ffi/src/lib.rs"
            )
        if jl_fn not in julia_fns:
            errors.append(
                f"Julia function `{jl_fn}` (for Rust `{rust_sym}`) not found in julia/src/Plotato.jl"
            )

    # Ensure every C99 FFI export also has a Julia caller in Plotato.jl.
    ffi_checked_fns = sorted(
        f
        for f in ffi_fns
        if f.startswith("plotato_")
        and f not in {"plotato_free_buffer", "plotato_figure_free"}
    )
    for c_fn in ffi_checked_fns:
        if c_fn not in julia_jl:
            errors.append(f"C99 FFI `{c_fn}` is never called in julia/src/Plotato.jl")

    if errors:
        print("4-language API parity check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"4-language API parity check PASSED: {len(rust_fns)} Rust sci methods, "
        f"{len(ffi_fns)} C99 FFI exports ({len(header_fns)} declared in include/plotato.h), "
        f"all matched across Python, Rust, C99, and Julia."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
