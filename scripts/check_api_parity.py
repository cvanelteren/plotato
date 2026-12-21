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
}

# Language-specific Rust helpers that intentionally do not need 1:1 FFI/Julia mirrors.
RUST_ONLY_EXEMPT: dict[str, str] = {}


def main() -> int:
    sci_rs = (REPO_ROOT / "crates/plotato/src/sci.rs").read_text(encoding="utf-8")
    ffi_rs = (REPO_ROOT / "crates/plotato-ffi/src/lib.rs").read_text(encoding="utf-8")
    julia_jl = (REPO_ROOT / "julia/src/Plotato.jl").read_text(encoding="utf-8")
    py_init = (REPO_ROOT / "python/plotato/__init__.py").read_text(encoding="utf-8")
    py_axes = (REPO_ROOT / "python/plotato/axes.py").read_text(encoding="utf-8")
    py_geo = (REPO_ROOT / "python/plotato/figure.py").read_text(encoding="utf-8")

    # Strip #[cfg(test)] block from sci.rs before scanning pub fns.
    sci_prod = sci_rs.split("#[cfg(test)]")[0]
    rust_fns = sorted(set(re.findall(r"\bpub\s+fn\s+([a-zA-Z0-9_]+)\s*\(", sci_prod)))
    ffi_fns = set(
        re.findall(r'pub\s+unsafe\s+extern\s+"C"\s+fn\s+([a-zA-Z0-9_]+)\s*\(', ffi_rs)
    )
    julia_fns = set(re.findall(r"\bfunction\s+([a-zA-Z0-9_!]+)\s*\(", julia_jl)) | set(
        re.findall(r"(?m)^([a-zA-Z0-9_!]+)\s*\(", julia_jl)
    )
    py_corpus = "\n".join(
        [
            py_init,
            py_axes,
            py_geo,
            *[
                p.read_text(encoding="utf-8")
                for sub in ("sci_proj", "chem", "bio")
                for p in (REPO_ROOT / "python/plotato" / sub).glob("*.py")
            ],
        ]
    )

    errors: list[str] = []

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

    # Ensure every C99 scientific FFI export also has a Julia caller in Plotato.jl.
    ffi_sci_fns = sorted(
        f
        for f in ffi_fns
        if f.startswith("plotato_")
        and f not in {"plotato_free_buffer", "plotato_figure_free"}
    )
    for c_fn in ffi_sci_fns:
        if c_fn not in julia_jl:
            errors.append(f"C99 FFI `{c_fn}` is never called in julia/src/Plotato.jl")

    if errors:
        print("4-language API parity check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"4-language API parity check PASSED: {len(rust_fns)} Rust sci methods, "
        f"{len(ffi_sci_fns)} C99 FFI symbols, all matched across Python, Rust, C99, and Julia."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
