#!/usr/bin/env python3
"""Introspect Plotato's real public API across Python, Rust, Julia, and C ABI.

Writes website/src/data/api_reference.json so /api lists every real public
function, class, and method with its exact signature and concise summary.
"""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

import plotato as plt  # noqa: E402
from plotato.axes import Axes  # noqa: E402
from plotato.figure import Figure  # noqa: E402

OUT_JSON = REPO_ROOT / "website" / "src" / "data" / "api_reference.json"


def first_doc_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    if not doc:
        return ""
    for line in doc.splitlines():
        s = line.strip()
        if s:
            # Strip markdown/rst backticks cleanly for concise plain text
            s = s.replace("``", "`")
            if len(s) > 150:
                s = s[:147].rstrip() + "..."
            return s
    return ""


def clean_sig(obj: Any, drop_self: bool = False) -> str:
    try:
        sig = inspect.signature(obj)
        params = list(sig.parameters.values())
        if drop_self and params and params[0].name in ("self", "cls"):
            params = params[1:]
        # Format concisely without noisy typing module prefixes
        parts: list[str] = []
        for p in params:
            s = str(p)
            s = re.sub(r":\s*[^=]+(?==|$)", "", s)
            s = s.strip()
            parts.append(s)
        joined = ", ".join(parts)
        if len(joined) > 92:
            joined = joined[:89].rstrip(", ") + ", ..."
        return f"({joined})"
    except Exception:
        return "(...)"


def classify_python_top(name: str, obj: Any) -> str:
    low = name.lower()
    if name in ("subplots", "figure", "Figure", "Axes", "SubplotGrid", "Mappable", "Proj", "show", "close"):
        return "Figure & layout"
    if "backend" in low or name in ("render_figure", "available_backends", "set_notebook_format", "get_notebook_format", "set_show_mode", "get_show_mode", "load_ipython_extension"):
        return "Backends & runtime"
    if "rc" in low or name in ("rc", "rc_ultraplot", "rc_matplotlib", "load_plotatorc", "load_ultraplotrc", "load_user_rc", "available_themes"):
        return "Config & rc"
    if "cmap" in low or "color" in low or "cycle" in low or "hue" in low or "luminance" in low or "saturation" in low or "alpha" in low or name in ("to_hex", "to_rgb", "to_rgba", "to_xyz", "to_xyza", "get_colors", "register_fonts", "show_fonts"):
        return "Colors & colormaps"
    if "scale" in low or "norm" in low or name in ("Normalize", "BoundaryNorm", "CenteredNorm", "DiscreteNorm", "DivergingNorm", "LogNorm", "NoNorm", "PowerNorm", "SegmentedNorm", "SymLogNorm", "TwoSlopeNorm"):
        return "Scales & norms"
    if "locator" in low or "formatter" in low:
        return "Ticks & formatters"
    if "legend" in low or name in ("LegendEntry", "curvedtext"):
        return "Legends & annotations"
    if "anim" in low or name == "save_gif":
        return "Animation"
    if name in ("arange", "edges", "edges2d", "units", "version", "available_geo_projections", "from_matplotlib"):
        return "Utilities & interop"
    return "Top-level plotting"


def classify_axes_method(name: str) -> str:
    if name in {
        "plot", "plotx", "scatter", "scatterx", "bar", "barh", "step", "stepx",
        "area", "areax", "fill", "fill_between", "fill_betweenx", "errorbar",
        "parametric", "lollipop", "lollipoph", "stem", "stemx", "pie", "pie_label",
        "stairs", "broken_barh", "eventplot", "axhline", "axvline", "axhspan",
        "axvspan", "axline", "hlines", "vlines", "bar_label", "table",
        "acorr", "xcorr", "psd", "csd", "cohere", "specgram",
        "magnitude_spectrum", "phase_spectrum", "angle_spectrum",
    }:
        return "1D & relational"
    if name in {
        "hist", "histh", "hist2d", "boxplot", "box", "boxh", "violinplot",
        "violin", "violinh", "raincloud", "ridgeline", "ridgelineh",
        "beeswarm", "swarmplot", "stripplot", "kde", "kdeplot", "ecdf", "rugplot",
    }:
        return "Distributions & stats"
    if name in {
        "contour", "contourf", "pcolormesh", "pcolor", "pcolorfast", "heatmap",
        "imshow", "matshow", "spy", "hexbin", "tricontour", "tricontourf",
        "tripcolor", "triplot", "clabel", "plot_corr", "scatter_corr",
    }:
        return "2D & scalar fields"
    if name in {
        "quiver", "quiverkey", "curved_quiver", "streamplot", "barbs",
        "graph", "chord", "chord_diagram", "sankey", "treemap", "phylogeny", "radar",
    }:
        return "Vectors, networks & trees"
    if name in {
        "plot3d", "scatter3d", "plot_surface", "plot_wireframe", "bar3d",
        "quiver3d", "contour3d", "voxels", "view_init",
    }:
        return "3D plotting"
    if name in {
        "add_beam", "add_scalebar", "get_coords_overlay", "pixel_to_world",
        "world_to_pixel", "set_global", "coastlines", "gridlines",
    } or name.startswith("wcs"):
        return "Geo & astronomy (WCS)"
    if name in {
        "colorbar", "legend", "panel", "panel_axes", "inset", "inset_axes",
        "twinx", "twiny", "altx", "alty", "dualx", "dualy", "secondary_xaxis",
        "secondary_yaxis", "indicate_inset_zoom",
    }:
        return "Guides, panels & twins"
    if name in {
        "text", "annotate", "arrow", "curvedtext", "add_patch", "add_artist",
        "add_collection", "add_line",
    }:
        return "Text & patches"
    return "Formatting & axes state"


def extract_python_api() -> dict[str, list[dict[str, str]]]:
    top_entries: list[dict[str, str]] = []
    for name in sorted(getattr(plt, "__all__", [])):
        if name.startswith("_"):
            continue
        obj = getattr(plt, name, None)
        if obj is None:
            continue
        kind = "class" if inspect.isclass(obj) else ("function" if callable(obj) else "object")
        sig = clean_sig(obj) if callable(obj) else ""
        top_entries.append({
            "symbol": f"plt.{name}",
            "name": name,
            "signature": f"plt.{name}{sig}" if sig else f"plt.{name}",
            "group": classify_python_top(name, obj),
            "kind": kind,
            "desc": first_doc_line(obj),
        })

    fig_entries: list[dict[str, str]] = []
    for name, member in sorted(inspect.getmembers(Figure)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            fig_entries.append({
                "symbol": f"fig.{name}",
                "name": name,
                "signature": f"fig.{name}",
                "group": "Figure property",
                "kind": "property",
                "desc": first_doc_line(member.fget),
            })
        elif callable(member):
            fig_entries.append({
                "symbol": f"fig.{name}",
                "name": name,
                "signature": f"fig.{name}{clean_sig(member, drop_self=True)}",
                "group": "Export & viewer" if name.startswith(("to_", "save", "show", "render")) else "Figure method",
                "kind": "method",
                "desc": first_doc_line(member),
            })

    ax_entries: list[dict[str, str]] = []
    for name, member in sorted(inspect.getmembers(Axes)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            ax_entries.append({
                "symbol": f"ax.{name}",
                "name": name,
                "signature": f"ax.{name}",
                "group": "Formatting & axes state",
                "kind": "property",
                "desc": first_doc_line(member.fget),
            })
        elif callable(member):
            ax_entries.append({
                "symbol": f"ax.{name}",
                "name": name,
                "signature": f"ax.{name}{clean_sig(member, drop_self=True)}",
                "group": classify_axes_method(name),
                "kind": "method",
                "desc": first_doc_line(member),
            })

    return {
        "top_level": top_entries,
        "figure": fig_entries,
        "axes": ax_entries,
    }


def extract_rust_api() -> list[dict[str, str]]:
    src = (REPO_ROOT / "crates" / "plotato" / "src" / "lib.rs").read_text(encoding="utf-8")
    entries: list[dict[str, str]] = []
    current_owner = "plotato"
    lines = src.splitlines()
    for i, line in enumerate(lines):
        m_impl = re.match(r"^\s*impl(?:<[^>]+>)?\s+(\w+)", line)
        if m_impl:
            current_owner = m_impl.group(1)
        m_fn = re.match(r"^\s*pub fn (\w+)\s*\((.*)", line)
        if m_fn:
            fn_name = m_fn.group(1)
            # Gather multi-line signature up to `{`
            sig_parts = [line.strip()]
            j = i + 1
            while "{" not in sig_parts[-1] and j < min(i + 10, len(lines)):
                sig_parts.append(lines[j].strip())
                j += 1
            sig = " ".join(sig_parts).split("{")[0].strip()
            sig = re.sub(r"\s+", " ", sig)
            # Grab doc comment immediately above
            docs: list[str] = []
            k = i - 1
            while k >= 0 and lines[k].strip().startswith("///"):
                docs.insert(0, lines[k].strip().lstrip("/").strip())
                k -= 1
            desc = docs[0] if docs else ""
            owner = "plotato" if fn_name == "subplots" else current_owner
            entries.append({
                "symbol": f"{owner}::{fn_name}",
                "name": fn_name,
                "signature": sig,
                "group": owner,
                "kind": "fn",
                "desc": desc,
            })
    return entries


def extract_julia_api() -> list[dict[str, str]]:
    src = (REPO_ROOT / "julia" / "src" / "Plotato.jl").read_text(encoding="utf-8")
    m_exp = re.search(r"export\s+([\s\S]*?)\n\n", src)
    exported: list[str] = []
    if m_exp:
        raw = m_exp.group(1)
        exported = [tok.strip() for tok in raw.replace("\n", ",").split(",") if tok.strip()]

    entries: list[dict[str, str]] = []
    for sym in exported:
        m_fn = re.search(rf"function\s+{re.escape(sym)}\s*\(([^)]*)\)", src)
        sig = f"{sym}({re.sub(r'\s+', ' ', m_fn.group(1)).strip()})" if m_fn else sym
        # Look for docstring right above function
        desc = ""
        if m_fn:
            prefix = src[: m_fn.start()].rstrip()
            if prefix.endswith('"""'):
                doc_start = prefix.rfind('"""', 0, len(prefix) - 3)
                if doc_start != -1:
                    doc_body = prefix[doc_start + 3 : -3].strip().splitlines()
                    for dl in doc_body:
                        s = dl.strip()
                        if s and not s.startswith(sym):
                            desc = s
                            break
        group = "Export" if sym in ("to_svg", "to_png", "to_pdf", "to_html", "savefig") else (
            "Plotting" if sym.endswith("!") and sym not in ("free!", "set_library!") else "Figure & runtime"
        )
        entries.append({
            "symbol": f"Plotato.{sym}",
            "name": sym,
            "signature": sig,
            "group": group,
            "kind": "function" if m_fn else "type",
            "desc": desc,
        })
    return entries


def extract_c_abi() -> list[dict[str, str]]:
    src = (REPO_ROOT / "include" / "plotato.h").read_text(encoding="utf-8")
    entries: list[dict[str, str]] = []
    for m in re.finditer(r"(/\*\*[\s\S]*?\*/)?\s*([A-Za-z_][A-Za-z0-9_*\s]+?)\s*(plotato_[a-z0-9_]+)\s*\(([^;]*)\);", src):
        raw_doc, ret, name, args = m.group(1) or "", m.group(2).strip(), m.group(3), m.group(4)
        sig = re.sub(r"\s+", " ", f"{ret} {name}({args.strip()})")
        desc = ""
        if raw_doc:
            for line in raw_doc.splitlines():
                s = line.strip().lstrip("/*").rstrip("*/").strip()
                if s:
                    desc = s
                    break
        group = "Rendering" if "render" in name else ("Memory & errors" if ("free" in name or "error" in name) else "Figure & series")
        entries.append({
            "symbol": name,
            "name": name,
            "signature": sig,
            "group": group,
            "kind": "c-fn",
            "desc": desc,
        })
    return entries


def main() -> None:
    py = extract_python_api()
    rs = extract_rust_api()
    jl = extract_julia_api()
    c_abi = extract_c_abi()

    payload = {
        "counts": {
            "python_top": len(py["top_level"]),
            "python_figure": len(py["figure"]),
            "python_axes": len(py["axes"]),
            "python_total": len(py["top_level"]) + len(py["figure"]) + len(py["axes"]),
            "rust": len(rs),
            "julia": len(jl),
            "c_abi": len(c_abi),
        },
        "python": py,
        "rust": rs,
        "julia": jl,
        "c_abi": c_abi,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print("Generated API index:", payload["counts"])


if __name__ == "__main__":
    main()
