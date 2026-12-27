#!/usr/bin/env python3
"""Verify 4-language API parity across Rust, Python, C99 FFI, and Julia.

Ensures every scientific plotting entry point in `crates/plotato/src/sci.rs`
has matching bindings in Python (`plotato`), C99 FFI (`crates/plotato-ffi/src/**/*.rs`),
and Julia (`julia/src/`), outside a small explicit allowlist of
genuinely language-specific helpers.
"""

from __future__ import annotations

import ast
import re
import sys
from collections.abc import Callable
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from julia_source import read_julia_source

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
    "dendrogram": ("clustermap", "plotato_add_dendrogram", "dendrogram!"),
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

# Core figure/accessibility/streaming/grammar parity entries outside `crates/plotato/src/sci.rs`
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
    "StreamPlot::add_stream": (
        "stream_plot",
        "plotato_add_stream_line",
        "stream_line!",
    ),
    "StreamPlot::push": ("append", "plotato_stream_push", "stream_push!"),
    "StreamPlot::push_batch": (
        "extend",
        "plotato_stream_push_batch",
        "stream_push_batch!",
    ),
    "StreamPlot::clear_stream": ("clear", "plotato_stream_clear", "stream_clear!"),
    "StreamPlot::sync": ("flush", "plotato_stream_sync", "stream_sync!"),
    "StreamPlot::take_frame_deltas_json": (
        "frame_delta_json",
        "plotato_stream_frame_delta_json",
        "stream_frame_delta_json",
    ),
    "Grammar::new": ("grammar", "plotato_grammar_build_figure", "Grammar"),
    "Grammar::render": ("render", "plotato_render_grammar_spec", "render_grammar_spec"),
}

# Explicit inventory of C99 FFI exports not yet wrapped in `r/src/plotato_r.c`.
# Adding a new C99 FFI export requires either wiring it in R or explicitly listing it here.
R_UNSUPPORTED_EXEMPT: frozenset[str] = frozenset(
    {
        "plotato_add_adjusted_labels",
        "plotato_add_arrhenius",
        "plotato_add_bar",
        "plotato_add_beeswarm",
        "plotato_add_bifurcation",
        "plotato_add_bland_altman",
        "plotato_add_bode_magnitude",
        "plotato_add_bode_phase",
        "plotato_add_card",
        "plotato_add_chord",
        "plotato_add_circos_ideogram",
        "plotato_add_country_choropleth",
        "plotato_add_curved_quiver",
        "plotato_add_cyclic_voltammetry",
        "plotato_add_cytometry_gate",
        "plotato_add_datashade_categorical",
        "plotato_add_datashade_lines",
        "plotato_add_datashade_points",
        "plotato_add_dendrogram",
        "plotato_add_dose_response",
        "plotato_add_energy_diagram",
        "plotato_add_fixed_points",
        "plotato_add_forest",
        "plotato_add_gene_track",
        "plotato_add_geo_raster",
        "plotato_add_geo_scalebar",
        "plotato_add_geojson_choropleth",
        "plotato_add_great_circle",
        "plotato_add_grouped_boxplot",
        "plotato_add_grouped_violin",
        "plotato_add_heatmap",
        "plotato_add_ipf_triangle",
        "plotato_add_ir_spectrum",
        "plotato_add_kaplan_meier",
        "plotato_add_line",
        "plotato_add_manhattan",
        "plotato_add_miami",
        "plotato_add_molecule2d_preset",
        "plotato_add_ms_mirror",
        "plotato_add_nmr_spectrum",
        "plotato_add_north_arrow",
        "plotato_add_nyquist",
        "plotato_add_oncoprint",
        "plotato_add_parallel_coords",
        "plotato_add_phylo_tree",
        "plotato_add_poincare_geodesics",
        "plotato_add_poincare_grid",
        "plotato_add_poincare_nodes",
        "plotato_add_qqplot",
        "plotato_add_quaternary_frame",
        "plotato_add_quaternary_line",
        "plotato_add_quaternary_scatter",
        "plotato_add_radar",
        "plotato_add_raincloud",
        "plotato_add_ramachandran",
        "plotato_add_ridgeline",
        "plotato_add_risk_table",
        "plotato_add_sankey",
        "plotato_add_scatter",
        "plotato_add_scrna_dotplot",
        "plotato_add_seqlogo",
        "plotato_add_series_colorbar",
        "plotato_add_skewt_grid",
        "plotato_add_skewt_sounding",
        "plotato_add_smith_grid",
        "plotato_add_smith_impedance",
        "plotato_add_stat_bracket",
        "plotato_add_stereonet_grid",
        "plotato_add_stereonet_planes",
        "plotato_add_stereonet_poles",
        "plotato_add_stereonet_small_circle",
        "plotato_add_stream_line",
        "plotato_add_swimmer",
        "plotato_add_ternary_scatter",
        "plotato_add_tie_line",
        "plotato_add_tissot",
        "plotato_add_trajectory",
        "plotato_add_treemap",
        "plotato_add_upset",
        "plotato_add_upset_bars",
        "plotato_add_upset_matrix",
        "plotato_add_upset_set_sizes",
        "plotato_add_volcano",
        "plotato_add_waterfall",
        "plotato_compose_grid",
        "plotato_configure_broken_axes",
        "plotato_figure_axes_at_cell",
        "plotato_grammar_build_figure",
        "plotato_hierarchical_cluster_order",
        "plotato_mann_whitney_u_pvalue",
        "plotato_render_grammar_spec",
        "plotato_set_axes_date_format",
        "plotato_set_axes_geo",
        "plotato_set_basemap",
        "plotato_set_ternary",
        "plotato_simulate_cvd_rgb",
        "plotato_stream_clear",
        "plotato_stream_frame_delta_json",
        "plotato_stream_push",
        "plotato_stream_push_batch",
        "plotato_stream_sync",
        "plotato_welch_ttest_pvalue",
    }
)


def _count_params(arg_list: str, *, is_c: bool) -> int:
    cleaned = arg_list.strip()
    if not cleaned or (is_c and cleaned == "void"):
        return 0
    return len([part for part in cleaned.split(",") if part.strip()])


def _tokenize_rust(src: str) -> list[tuple[str, str]]:
    """Tokenize Rust source while discarding comments and tagging strings/chars."""
    n = len(src)
    tokens: list[tuple[str, str]] = []
    i = 0

    while i < n:
        ch = src[i]
        if ch.isspace():
            i += 1
            continue
        # Line comment
        if i + 1 < n and src[i : i + 2] == "//":
            nl = src.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        # Nested block comment
        if i + 1 < n and src[i : i + 2] == "/*":
            depth = 1
            j = i + 2
            while j < n and depth > 0:
                if j + 1 < n and src[j : j + 2] == "/*":
                    depth += 1
                    j += 2
                elif j + 1 < n and src[j : j + 2] == "*/":
                    depth -= 1
                    j += 2
                else:
                    j += 1
            i = j
            continue
        # Raw string literal: r#"..."#, br#"..."#, cr#"..."#
        if ch in ("r", "b", "c"):
            j = i
            if ch in ("b", "c") and j + 1 < n and src[j + 1] == "r":
                j += 1
            if src[j] == "r":
                k = j + 1
                while k < n and src[k] == "#":
                    k += 1
                if k < n and src[k] == '"':
                    hashes = "#" * (k - j - 1)
                    end_tok = '"' + hashes
                    end = src.find(end_tok, k + 1)
                    if end == -1:
                        tokens.append(("STRING", src[k + 1 :]))
                        i = n
                    else:
                        tokens.append(("STRING", src[k + 1 : end]))
                        i = end + len(end_tok)
                    continue
        # Normal / byte / c-string literal
        if ch == '"' or (i + 1 < n and ch in ("b", "c") and src[i + 1] == '"'):
            start = i + (2 if ch != '"' else 1)
            j = start
            chars: list[str] = []
            while j < n:
                if src[j] == "\\" and j + 1 < n:
                    esc = src[j + 1]
                    chars.append({"n": "\n", "r": "\r", "t": "\t"}.get(esc, esc))
                    j += 2
                elif src[j] == '"':
                    j += 1
                    break
                else:
                    chars.append(src[j])
                    j += 1
            tokens.append(("STRING", "".join(chars)))
            i = j
            continue
        # Char / byte-char literal (distinguished from lifetime `'a`)
        if (ch == "'" or (ch == "b" and i + 1 < n and src[i + 1] == "'")) and i + 2 < n:
            q = i + (1 if ch == "b" else 0)
            if q + 1 < n and src[q + 1] == "\\":
                end_ch = src.find("'", q + 2)
                if end_ch != -1 and end_ch - q <= 10:
                    tokens.append(("CHAR", src[q : end_ch + 1]))
                    i = end_ch + 1
                    continue
            elif q + 2 < n and src[q + 2] == "'":
                tokens.append(("CHAR", src[q : q + 3]))
                i = q + 3
                continue
        # Raw identifier `r#ident`
        if (
            ch == "r"
            and i + 2 < n
            and src[i + 1] == "#"
            and (src[i + 2].isalpha() or src[i + 2] == "_")
        ):
            j = i + 2
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(("IDENT", src[i + 2 : j]))
            i = j
            continue
        # Identifier
        if ch.isalpha() or ch == "_":
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(("IDENT", src[i:j]))
            i = j
            continue
        # Number literal
        if ch.isdigit():
            j = i + 1
            while j < n and (src[j].isalnum() or src[j] == "_"):
                j += 1
            tokens.append(("NUMBER", src[i:j]))
            i = j
            continue
        # Single punctuation character
        tokens.append(("PUNCT", ch))
        i += 1
    return tokens


def _find_matching_token(
    tokens: list[tuple[str, str]], open_idx: int, open_ch: str, close_ch: str
) -> int:
    depth = 1
    j = open_idx + 1
    n = len(tokens)
    while j < n and depth > 0:
        if tokens[j] == ("PUNCT", open_ch):
            depth += 1
        elif tokens[j] == ("PUNCT", close_ch):
            depth -= 1
        j += 1
    return j


def _parse_attr_tokens(
    attr_inner: list[tuple[str, str]],
) -> tuple[bool, str | None]:
    """Return `(is_cfg_test, path_override)` for the tokens inside `[...]`."""
    is_cfg_test = (
        len(attr_inner) == 4
        and attr_inner[0] == ("IDENT", "cfg")
        and attr_inner[1] == ("PUNCT", "(")
        and attr_inner[2] == ("IDENT", "test")
        and attr_inner[3] == ("PUNCT", ")")
    )
    path_override: str | None = None
    if (
        len(attr_inner) == 3
        and attr_inner[0] == ("IDENT", "path")
        and attr_inner[1] == ("PUNCT", "=")
        and attr_inner[2][0] == "STRING"
    ):
        path_override = attr_inner[2][1]
    return is_cfg_test, path_override


def _count_rust_param_tokens(param_tokens: list[tuple[str, str]]) -> int:
    if not param_tokens:
        return 0
    count = 1
    depth = 0
    for kind, val in param_tokens:
        if kind == "PUNCT":
            if val in ("(", "[", "{", "<"):
                depth += 1
            elif val in (")", "]", "}", ">") and depth > 0:
                depth -= 1
            elif val == "," and depth == 0:
                count += 1
    # Handle trailing comma at top level.
    if param_tokens[-1] == ("PUNCT", ","):
        count -= 1
    return max(count, 0)


def _scan_rust_module_tokens(
    tokens: list[tuple[str, str]],
    *,
    search_dir: Path | None,
    exports: dict[str, int],
    visit_file: Callable[[Path, Path], None] | None = None,
) -> None:
    """Scan a Rust module's token stream, honoring `#[cfg(test)]`, `#![cfg(test)]`, and `#[path]`."""
    n = len(tokens)
    i = 0

    # First pass over leading inner attributes `#![...]` (also handled inside loop).
    while i < n:
        # Collect outer attributes `#[...]` and handle inner attributes `#![...]`.
        is_cfg_test = False
        path_override: str | None = None

        while i < n and tokens[i] == ("PUNCT", "#"):
            if (
                i + 2 < n
                and tokens[i + 1] == ("PUNCT", "!")
                and tokens[i + 2] == ("PUNCT", "[")
            ):
                end = _find_matching_token(tokens, i + 2, "[", "]")
                inner_cfg_test, _ = _parse_attr_tokens(tokens[i + 3 : end - 1])
                if inner_cfg_test:
                    return
                i = end
                continue
            if i + 1 < n and tokens[i + 1] == ("PUNCT", "["):
                end = _find_matching_token(tokens, i + 1, "[", "]")
                attr_cfg_test, attr_path = _parse_attr_tokens(tokens[i + 2 : end - 1])
                if attr_cfg_test:
                    is_cfg_test = True
                if attr_path is not None:
                    path_override = attr_path
                i = end
                continue
            break

        if i >= n:
            break

        if is_cfg_test:
            # Skip the single gated item (`;` or balanced `{ ... }`).
            while i < n:
                if tokens[i] == ("PUNCT", ";"):
                    i += 1
                    break
                if tokens[i] == ("PUNCT", "{"):
                    i = _find_matching_token(tokens, i, "{", "}")
                    break
                if tokens[i] == ("PUNCT", "("):
                    i = _find_matching_token(tokens, i, "(", ")")
                    continue
                if tokens[i] == ("PUNCT", "["):
                    i = _find_matching_token(tokens, i, "[", "]")
                    continue
                i += 1
            continue

        # Parse optional visibility: `pub` or `pub(...)`
        item_start = i
        has_pub = False
        is_unrestricted_pub = False
        if tokens[i] == ("IDENT", "pub"):
            has_pub = True
            i += 1
            if i < n and tokens[i] == ("PUNCT", "("):
                i = _find_matching_token(tokens, i, "(", ")")
            else:
                is_unrestricted_pub = True

        # Check for module declaration: `[pub[(...)]] [unsafe] mod <name> (; | { ... })`
        j = i
        if j < n and tokens[j] == ("IDENT", "unsafe"):
            j += 1
        if j + 2 < n and tokens[j] == ("IDENT", "mod") and tokens[j + 1][0] == "IDENT":
            mod_name = tokens[j + 1][1]
            after_name = j + 2
            if tokens[after_name] == ("PUNCT", ";"):
                if search_dir is not None and visit_file is not None:
                    if path_override is not None:
                        target = search_dir / path_override
                        if target.exists():
                            visit_file(target, target.parent)
                    else:
                        cand_file = search_dir / f"{mod_name}.rs"
                        cand_dir = search_dir / mod_name / "mod.rs"
                        if cand_file.exists():
                            visit_file(cand_file, search_dir / mod_name)
                        elif cand_dir.exists():
                            visit_file(cand_dir, search_dir / mod_name)
                i = after_name + 1
                continue
            if tokens[after_name] == ("PUNCT", "{"):
                end = _find_matching_token(tokens, after_name, "{", "}")
                child_dir: Path | None = None
                if search_dir is not None:
                    if path_override is not None:
                        child_dir = search_dir / path_override
                    else:
                        child_dir = search_dir / mod_name
                _scan_rust_module_tokens(
                    tokens[after_name + 1 : end - 1],
                    search_dir=child_dir,
                    exports=exports,
                    visit_file=visit_file,
                )
                i = end
                continue

        # Check for `pub [unsafe] extern "C" fn <name>(<params>)`
        if is_unrestricted_pub:
            k = i
            if k < n and tokens[k] == ("IDENT", "unsafe"):
                k += 1
            if (
                k + 4 < n
                and tokens[k] == ("IDENT", "extern")
                and tokens[k + 1] == ("STRING", "C")
                and tokens[k + 2] == ("IDENT", "fn")
                and tokens[k + 3][0] == "IDENT"
                and tokens[k + 4] == ("PUNCT", "(")
            ):
                fn_name = tokens[k + 3][1]
                params_end = _find_matching_token(tokens, k + 4, "(", ")")
                exports[fn_name] = _count_rust_param_tokens(
                    tokens[k + 5 : params_end - 1]
                )
                i = params_end
                while i < n:
                    if tokens[i] == ("PUNCT", ";"):
                        i += 1
                        break
                    if tokens[i] == ("PUNCT", "{"):
                        i = _find_matching_token(tokens, i, "{", "}")
                        break
                    if tokens[i] == ("PUNCT", "("):
                        i = _find_matching_token(tokens, i, "(", ")")
                        continue
                    if tokens[i] == ("PUNCT", "["):
                        i = _find_matching_token(tokens, i, "[", "]")
                        continue
                    i += 1
                continue

        # Skip any other top-level item cleanly (`;` or balanced `{ ... }`).
        if not has_pub:
            i = item_start
        while i < n:
            if tokens[i] == ("PUNCT", ";"):
                i += 1
                break
            if tokens[i] == ("PUNCT", "{"):
                i = _find_matching_token(tokens, i, "{", "}")
                break
            if tokens[i] == ("PUNCT", "("):
                i = _find_matching_token(tokens, i, "(", ")")
                continue
            if tokens[i] == ("PUNCT", "["):
                i = _find_matching_token(tokens, i, "[", "]")
                continue
            i += 1


def _extract_ffi_exports(ffi_rs: str) -> dict[str, int]:
    exports: dict[str, int] = {}
    _scan_rust_module_tokens(_tokenize_rust(ffi_rs), search_dir=None, exports=exports)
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


def _extract_ffi_exports_dir(ffi_src_dir: Path) -> dict[str, int]:
    """Walk production Rust modules reachable from `lib.rs` (skipping `#[cfg(test)]`)."""
    exports: dict[str, int] = {}
    lib_rs = ffi_src_dir / "lib.rs"
    if not lib_rs.exists():
        return exports

    visited: set[tuple[Path, Path]] = set()

    def _visit(rs_path: Path, search_dir: Path) -> None:
        key = (rs_path.resolve(), search_dir.resolve())
        if key in visited or not rs_path.exists():
            return
        visited.add(key)
        tokens = _tokenize_rust(rs_path.read_text(encoding="utf-8"))
        _scan_rust_module_tokens(
            tokens,
            search_dir=search_dir,
            exports=exports,
            visit_file=_visit,
        )

    _visit(lib_rs, lib_rs.parent)
    return exports


def _collect_python_defined_symbols(pkg_dir: Path) -> set[str]:
    """Collect real AST-defined Python function, class, method, and re-exported names."""
    symbols: set[str] = set()
    for py_path in sorted(pkg_dir.rglob("*.py")):
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                symbols.add(node.name)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name != "*":
                        symbols.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        symbols.add(target.id)
                        if target.id == "_LAZY_IMPORTS" and isinstance(
                            node.value, ast.Dict
                        ):
                            for key in node.value.keys:
                                if isinstance(key, ast.Constant) and isinstance(
                                    key.value, str
                                ):
                                    symbols.add(key.value)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                symbols.add(node.target.id)
    return symbols


def _load_python_runtime_containers() -> list[object] | None:
    """Import ``plotato`` and return public API containers for runtime ``hasattr`` checks."""
    try:
        import plotato
        from plotato import Axes, Figure, Grammar, StreamPlot, bio, chem, cvd, sci_proj

        return [plotato, Axes, Figure, Grammar, StreamPlot, bio, chem, cvd, sci_proj]
    except Exception:
        return None


def _extract_julia_defined_fns(julia_jl: str) -> set[str]:
    """Extract Julia function and struct names after stripping docstrings and `#` comments."""
    no_docs = re.sub(r'""".*?"""', "", julia_jl, flags=re.DOTALL)
    no_comments = re.sub(r"#[^\n]*", "", no_docs)
    return (
        set(re.findall(r"\bfunction\s+([a-zA-Z0-9_!]+)\s*\(", no_comments))
        | set(re.findall(r"(?m)^([a-zA-Z0-9_!]+)\s*\(", no_comments))
        | set(
            re.findall(
                r"(?m)^\s*(?:mutable\s+)?struct\s+([a-zA-Z0-9_!]+)\b", no_comments
            )
        )
    )


def main() -> int:
    sci_rs = (REPO_ROOT / "crates/plotato/src/sci.rs").read_text(encoding="utf-8")
    ffi_src_dir = REPO_ROOT / "crates/plotato-ffi/src"
    plotato_h = (REPO_ROOT / "include/plotato.h").read_text(encoding="utf-8")
    julia_jl = read_julia_source(REPO_ROOT / "julia/src/Plotato.jl")
    r_c = (REPO_ROOT / "r/src/plotato_r.c").read_text(encoding="utf-8")

    # Strip #[cfg(test)] block from sci.rs before scanning pub fns.
    sci_prod = sci_rs.split("#[cfg(test)]")[0]
    rust_fns = sorted(set(re.findall(r"\bpub\s+fn\s+([a-zA-Z0-9_]+)\s*\(", sci_prod)))
    ffi_exports = _extract_ffi_exports_dir(ffi_src_dir)
    ffi_fns = set(ffi_exports)
    header_decls = _extract_header_declarations(plotato_h)
    header_fns = set(header_decls)
    julia_fns = _extract_julia_defined_fns(julia_jl)
    py_ast_symbols = _collect_python_defined_symbols(REPO_ROOT / "python/plotato")
    py_runtime_containers = _load_python_runtime_containers()

    def _has_python_symbol(sym: str) -> bool:
        if sym not in py_ast_symbols:
            return False
        if py_runtime_containers is not None:
            return any(hasattr(obj, sym) for obj in py_runtime_containers)
        return True

    rust_core_corpus = "\n".join(
        [
            (REPO_ROOT / "crates/plotato/src/figure.rs").read_text(encoding="utf-8"),
            (REPO_ROOT / "crates/plotato/src/streaming.rs").read_text(encoding="utf-8"),
            (REPO_ROOT / "crates/plotato/src/grammar.rs").read_text(encoding="utf-8"),
            (REPO_ROOT / "crates/plotato-style/src/cvd.rs").read_text(encoding="utf-8"),
        ]
    )

    errors: list[str] = []

    # Assert exact 1:1 parity and parameter counts between Rust FFI and include/plotato.h.
    missing_from_header = sorted(ffi_fns - header_fns)
    extra_in_header = sorted(header_fns - ffi_fns)
    for fn in missing_from_header:
        errors.append(
            f"C99 FFI export `{fn}` in crates/plotato-ffi/src/ is missing from include/plotato.h"
        )
    for fn in extra_in_header:
        errors.append(
            f"C99 declaration `{fn}` in include/plotato.h is not exported by crates/plotato-ffi/src/"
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
        if not _has_python_symbol(py_sym):
            errors.append(
                f"Python symbol `{py_sym}` (for Rust `sci::{fn}`) not defined/exposed in python/plotato/"
            )
        if c_fn not in ffi_fns:
            errors.append(
                f"C99 FFI function `{c_fn}` (for Rust `sci::{fn}`) not found in crates/plotato-ffi/src/"
            )
        if jl_fn not in julia_fns:
            errors.append(
                f"Julia function `{jl_fn}` (for Rust `sci::{fn}`) not found in julia/src/"
            )

    for rust_sym, (py_sym, c_fn, jl_fn) in CORE_PARITY_MAP.items():
        rust_fn_name = rust_sym.split("::")[-1]
        if not re.search(
            rf"\bpub\s+fn\s+{re.escape(rust_fn_name)}\b", rust_core_corpus
        ):
            errors.append(
                f"Rust symbol `{rust_sym}` not found in crates/plotato/src/{{figure,streaming,grammar}}.rs or crates/plotato-style/src/cvd.rs"
            )
        if not _has_python_symbol(py_sym):
            errors.append(
                f"Python symbol `{py_sym}` (for Rust `{rust_sym}`) not defined/exposed in python/plotato/"
            )
        if c_fn not in ffi_fns:
            errors.append(
                f"C99 FFI function `{c_fn}` (for Rust `{rust_sym}`) not found in crates/plotato-ffi/src/"
            )
        if jl_fn not in julia_fns:
            errors.append(
                f"Julia function `{jl_fn}` (for Rust `{rust_sym}`) not found in julia/src/"
            )

    # Ensure every C99 FFI export also has a Julia caller (strip comments first).
    julia_no_comments = re.sub(r"#[^\n]*", "", julia_jl)
    ffi_checked_fns = sorted(
        f
        for f in ffi_fns
        if f.startswith("plotato_")
        and f not in {"plotato_free_buffer", "plotato_figure_free"}
    )
    for c_fn in ffi_checked_fns:
        if not re.search(rf"\b{re.escape(c_fn)}\b", julia_no_comments):
            errors.append(f"C99 FFI `{c_fn}` is never called in julia/src/")

    # Ensure every C99 FFI export is either called in R (`r/src/plotato_r.c`) or
    # explicitly tracked in `R_UNSUPPORTED_EXEMPT` so coverage gaps remain deliberate.
    r_no_comments = re.sub(r"/\*.*?\*/", "", r_c, flags=re.DOTALL)
    r_no_comments = re.sub(r"//[^\n]*", "", r_no_comments)
    r_called_fns = {
        m.group(1)
        for m in re.finditer(r"\b(plotato_[a-zA-Z0-9_]+)\s*\(", r_no_comments)
    } & ffi_fns
    for c_fn in sorted(ffi_fns - r_called_fns - R_UNSUPPORTED_EXEMPT):
        errors.append(
            f"C99 FFI `{c_fn}` is neither wrapped in r/src/plotato_r.c nor listed in R_UNSUPPORTED_EXEMPT"
        )
    for c_fn in sorted(R_UNSUPPORTED_EXEMPT & r_called_fns):
        errors.append(
            f"C99 FFI `{c_fn}` is now wrapped in r/src/plotato_r.c; remove it from R_UNSUPPORTED_EXEMPT"
        )
    for c_fn in sorted(R_UNSUPPORTED_EXEMPT - ffi_fns):
        errors.append(
            f"Stale entry `{c_fn}` in R_UNSUPPORTED_EXEMPT is not exported by crates/plotato-ffi/src/"
        )

    if errors:
        print("4-language API parity check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    runtime_note = (
        "AST + runtime hasattr" if py_runtime_containers is not None else "AST-only"
    )
    print(
        f"4-language API parity check PASSED ({runtime_note}): {len(rust_fns)} Rust sci methods, "
        f"{len(CORE_PARITY_MAP)} core/streaming/grammar entries, "
        f"{len(ffi_fns)} C99 FFI exports ({len(header_fns)} declared in include/plotato.h, "
        f"{len(r_called_fns)} wrapped in R + {len(R_UNSUPPORTED_EXEMPT)} explicitly exempt), "
        f"all matched across Python, Rust, C99, and Julia."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
