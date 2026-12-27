"""Python/Rust/Julia/C ABI symbol extractors and entry builders for the API reference index."""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from typing import Any

from .config import (
    COMMON_PARAM_DOCS,
    ICON_MAP,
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
from .curated import CURATED_EXAMPLES


def make_slug(prefix: str, name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "-", name).strip("-").lower()
    return f"{prefix}-{clean}"


def resolve_delegated(name: str, member: Any) -> Any:
    """When Axes.<name> is a thin wrapper taking (*args, **kwargs), resolve the richer helper."""
    try:
        sig = inspect.signature(member)
        pnames = [p for p in sig.parameters if p != "self"]
        if set(pnames) <= {
            "args",
            "kwargs",
            "data",
            "columns",
            "x",
            "y",
            "u",
            "v",
            "matrix",
            "edges_or_adj",
            "tree",
            "dataset",
            "flows",
            "values",
            "labels",
        }:
            for mod in (extra_plots, plot_types, plot3d, sci_proj, chem, bio):
                fn = getattr(mod, name, None)
                if callable(fn):
                    fn_sig = inspect.signature(fn)
                    if len(fn_sig.parameters) > len(sig.parameters):
                        return fn
    except Exception:
        pass
    return member


def clean_annotation(ann: Any) -> str:
    if ann is inspect.Parameter.empty or ann is inspect.Signature.empty:
        return ""
    s = str(ann)
    s = re.sub(r"<class '([^']+)'>", r"\1", s)
    s = s.replace("typing.", "").replace("collections.abc.", "")
    s = s.strip("'\"")
    if len(s) > 48:
        s = s[:45].rstrip() + "..."
    return s


def clean_default(val: Any) -> str:
    if val is inspect.Parameter.empty:
        return ""
    r = repr(val)
    if len(r) > 36:
        r = r[:33] + "..."
    return r


SPHINX_ROLE_RE = re.compile(r":(?:[a-zA-Z0-9_]+:)?([a-zA-Z0-9_-]+):`([^`]+)`")
RST_DOUBLE_BACKTICK_RE = re.compile(r"(?<!`)``([^`]+)``(?!`)")


def clean_rst_inline(text: str) -> str:
    """Convert Sphinx/reST inline roles and double-backticks into clean Markdown inline code."""
    if not text:
        return text

    prose_roles = {
        "ref",
        "doc",
        "term",
        "pep",
        "rfc",
        "kbd",
        "guilabel",
        "menuselection",
    }

    def _replace_role(match: re.Match[str]) -> str:
        role = match.group(1).lower()
        body = match.group(2).strip()
        # Explicit title syntax: :role:`Display Text <target>`
        explicit = re.match(r"^(.*?)\s*<([^>]+)>$", body)
        if explicit:
            label = explicit.group(1).strip() or explicit.group(2).strip()
        else:
            if body.startswith("~"):
                target = body[1:].strip()
                label = target.rsplit(".", 1)[-1] if "." in target else target
            else:
                label = body
        if role in prose_roles:
            return label
        return f"`{label}`"

    cleaned = SPHINX_ROLE_RE.sub(_replace_role, text)
    cleaned = RST_DOUBLE_BACKTICK_RE.sub(r"`\1`", cleaned)
    return cleaned


def parse_doc_sections(doc: str) -> tuple[str, str, dict[str, str], str]:
    """Return (summary, full_desc, param_docs_from_doc, returns_str)."""
    if not doc:
        return "", "", {}, ""
    lines = doc.splitlines()
    summary = ""
    for ln in lines:
        if ln.strip():
            summary = clean_rst_inline(ln.strip())
            break
    # Extract Parameters / Returns if NumPy-style sections exist
    param_docs: dict[str, str] = {}
    returns_str = ""
    desc_lines: list[str] = []
    section = "desc"
    cur_param = ""
    section_names = (
        "Parameters",
        "Returns",
        "Yields",
        "Raises",
        "Notes",
        "Example",
        "Examples",
        "See Also",
        "Attributes",
    )
    for i, raw in enumerate(lines):
        s = raw.strip()
        if (
            s in section_names
            and i + 1 < len(lines)
            and set(lines[i + 1].strip()) <= {"-"}
            and len(lines[i + 1].strip()) >= 3
        ):
            section = s.lower()
            cur_param = ""
            continue
        if set(s) <= {"-"} and len(s) >= 3:
            continue
        if section == "desc":
            desc_lines.append(raw)
        elif section == "parameters":
            if raw and not raw.startswith(" ") and ":" in s:
                cur_param = s.split(":", 1)[0].strip()
                param_docs.setdefault(cur_param, "")
            elif cur_param and s:
                param_docs[cur_param] = (param_docs[cur_param] + " " + s).strip()
        elif section == "returns":
            if s:
                returns_str = (returns_str + " " + s).strip()

    full_desc = clean_rst_inline("\n".join(desc_lines).strip())
    param_docs = {k: clean_rst_inline(v) for k, v in param_docs.items()}
    returns_str = clean_rst_inline(returns_str)
    if len(summary) > 155:
        summary = summary[:152].rstrip() + "..."
    return summary, full_desc, param_docs, returns_str


def extract_params(
    obj: Any, drop_first: bool, doc_params: dict[str, str]
) -> tuple[list[dict[str, str]], str]:
    params_out: list[dict[str, str]] = []
    ret_ann = ""
    try:
        sig = inspect.signature(obj)
        ret_ann = clean_annotation(sig.return_annotation)
        plist = list(sig.parameters.values())
        if drop_first and plist and plist[0].name in ("self", "cls", "ax"):
            plist = plist[1:]
        for p in plist:
            pname = p.name
            prefix = (
                "**"
                if p.kind == inspect.Parameter.VAR_KEYWORD
                else ("*" if p.kind == inspect.Parameter.VAR_POSITIONAL else "")
            )
            pdesc = doc_params.get(pname) or COMMON_PARAM_DOCS.get(pname) or ""
            params_out.append(
                {
                    "name": f"{prefix}{pname}",
                    "type": clean_annotation(p.annotation),
                    "default": clean_default(p.default),
                    "desc": pdesc,
                }
            )
    except Exception:
        pass
    return params_out, ret_ann


def format_sig(symbol: str, params: list[dict[str, str]], max_len: int = 96) -> str:
    parts = []
    for p in params:
        if p["default"]:
            parts.append(f"{p['name']}={p['default']}")
        else:
            parts.append(p["name"])
    joined = ", ".join(parts)
    if len(joined) > max_len:
        joined = joined[: max_len - 3].rstrip(", ") + ", ..."
    return f"{symbol}({joined})"


def default_example(
    symbol: str,
    name: str,
    params: list[dict[str, str]],
    lang: str,
    kind: str = "method",
) -> str:
    if symbol in CURATED_EXAMPLES:
        return CURATED_EXAMPLES[symbol]["example"]
    if lang == "python":
        if kind == "property":
            if symbol.startswith("ax."):
                return f"import plotato as plt\n\nfig, ax = plt.subplots(refwidth=3.4)\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nvalue = ax.{name}"
            if symbol.startswith("fig."):
                return f"import plotato as plt\n\nfig, ax = plt.subplots()\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nvalue = fig.{name}"
            return f"import plotato as plt\n\nvalue = plt.{name}"
        if symbol.startswith("ax."):
            req = [
                p["name"]
                for p in params
                if not p["default"] and not p["name"].startswith("*")
            ]
            call_args = ", ".join(req[:3])
            return f'import plotato as plt\n\nfig, ax = plt.subplots(refwidth=3.4)\nax.{name}({call_args})\nfig.save("{name}.svg")'
        if symbol.startswith("fig."):
            req = [
                p["name"]
                for p in params
                if not p["default"] and not p["name"].startswith("*")
            ]
            call_args = ", ".join(req[:2])
            return f"import plotato as plt\n\nfig, ax = plt.subplots()\nax.plot([0, 1, 2], [0.4, 1.2, 0.9])\nfig.{name}({call_args})"
        req = [
            p["name"]
            for p in params
            if not p["default"] and not p["name"].startswith("*")
        ]
        call_args = ", ".join(req[:2])
        return f"import plotato as plt\n\nresult = plt.{name}({call_args})"
    if lang == "rust":
        if symbol.startswith("AxesHandle::"):
            return f'use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.axes(0).{name}(/* ... */);\nfig.save("output.svg")?;'
        if symbol.startswith("AxesGroup::"):
            return f'use plotato::subplots;\n\nlet mut fig = subplots(1, 2);\nfig.all_axes().{name}(/* ... */);\nfig.save("output.svg")?;'
        if symbol.startswith("Figure::"):
            return f"use plotato::subplots;\n\nlet mut fig = subplots(1, 1);\nfig.{name}(/* ... */);"
        return 'use plotato::subplots;\n\nlet mut fig = subplots(1, 2);\nfig.save("output.svg")?;'
    if lang == "julia":
        return f'using Plotato\n\nfig, ax = subplots(1, 1)\n{name}(ax, ...)\nsavefig(fig, "output.svg")'
    return f'#include "plotato.h"\n\n/* Call {name}(...) against libplotato_ffi */\n'


def classify_python_top(name: str, obj: Any) -> str:
    low = name.lower()
    if name in (
        "subplots",
        "figure",
        "facet",
        "FacetGrid",
        "Figure",
        "Axes",
        "SubplotGrid",
        "Mappable",
        "Proj",
        "show",
        "close",
    ):
        return "Figure & layout"
    if (
        "backend" in low
        or "quarto" in low
        or name
        in (
            "render_figure",
            "available_backends",
            "set_notebook_format",
            "get_notebook_format",
            "set_show_mode",
            "get_show_mode",
            "load_ipython_extension",
        )
    ):
        return "Backends & runtime"
    if "rc" in low or name in (
        "rc",
        "rc_ultraplot",
        "rc_matplotlib",
        "load_plotatorc",
        "load_ultraplotrc",
        "load_user_rc",
        "available_themes",
    ):
        return "Config & rc"
    if (
        "cmap" in low
        or "color" in low
        or "cycle" in low
        or "hue" in low
        or "luminance" in low
        or "saturation" in low
        or "alpha" in low
        or name
        in (
            "to_hex",
            "to_rgb",
            "to_rgba",
            "to_xyz",
            "to_xyza",
            "get_colors",
            "register_fonts",
            "show_fonts",
        )
    ):
        return "Colors & colormaps"
    if (
        "scale" in low
        or "norm" in low
        or name
        in (
            "Normalize",
            "BoundaryNorm",
            "CenteredNorm",
            "DiscreteNorm",
            "DivergingNorm",
            "LogNorm",
            "NoNorm",
            "PowerNorm",
            "SegmentedNorm",
            "SymLogNorm",
            "TwoSlopeNorm",
        )
    ):
        return "Scales & norms"
    if "locator" in low or "formatter" in low:
        return "Ticks & formatters"
    if "legend" in low or name in ("LegendEntry", "curvedtext"):
        return "Legends & annotations"
    if "anim" in low or name == "save_gif":
        return "Animation"
    if name in (
        "arange",
        "edges",
        "edges2d",
        "units",
        "version",
        "available_geo_projections",
        "available_basemaps",
        "builtin_countries",
        "haversine_km",
        "from_matplotlib",
        "read_shapefile",
        "read_geopackage",
        "list_geopackage_layers",
        "read_geoparquet",
    ):
        return "Utilities & interop"
    return "Top-level plotting"


def classify_axes_method(name: str) -> str:
    if name in {
        "plot",
        "plotx",
        "scatter",
        "scatterx",
        "bar",
        "barh",
        "step",
        "stepx",
        "area",
        "areax",
        "fill",
        "fill_between",
        "fill_betweenx",
        "errorbar",
        "parametric",
        "lollipop",
        "lollipoph",
        "stem",
        "stemx",
        "pie",
        "pie_label",
        "stairs",
        "broken_barh",
        "eventplot",
        "axhline",
        "axvline",
        "axhspan",
        "axvspan",
        "axline",
        "hlines",
        "vlines",
        "bar_label",
        "table",
        "acorr",
        "xcorr",
        "psd",
        "csd",
        "cohere",
        "specgram",
        "magnitude_spectrum",
        "phase_spectrum",
        "angle_spectrum",
    }:
        return "1D & relational"
    if name in {
        "hist",
        "histh",
        "hist2d",
        "boxplot",
        "box",
        "boxh",
        "violinplot",
        "violin",
        "violinh",
        "raincloud",
        "ridgeline",
        "ridgelineh",
        "beeswarm",
        "swarmplot",
        "stripplot",
        "kde",
        "kdeplot",
        "ecdf",
        "rugplot",
        "volcano",
        "forest",
        "qqplot",
        "bland_altman",
        "parallel_coords",
    }:
        return "Distributions & stats"
    if name in {
        "contour",
        "contourf",
        "pcolormesh",
        "pcolor",
        "pcolorfast",
        "heatmap",
        "imshow",
        "matshow",
        "spy",
        "hexbin",
        "tricontour",
        "tricontourf",
        "tripcolor",
        "triplot",
        "clabel",
        "plot_corr",
        "scatter_corr",
    }:
        return "2D & scalar fields"
    if name in {
        "quiver",
        "quiverkey",
        "curved_quiver",
        "streamplot",
        "barbs",
        "graph",
        "chord",
        "chord_diagram",
        "sankey",
        "treemap",
        "phylogeny",
        "radar",
    }:
        return "Vectors, networks & trees"
    if name in {"fixed_points", "equilibria", "bifurcation", "trajectory"}:
        return "Dynamical systems"
    if name in {
        "stereonet",
        "stereonet_planes",
        "stereonet_poles",
        "stereonet_small_circle",
        "ipf_triangle",
        "smith",
        "smith_impedance",
        "skewt",
        "skewt_sounding",
        "poincare",
        "poincare_geodesics",
        "poincare_nodes",
        "quaternary",
        "quaternary_scatter",
        "quaternary_line",
    }:
        return "Scientific projections"
    if name in {
        "energy_diagram",
        "nmr_spectrum",
        "ir_spectrum",
        "ms_mirror",
        "spectrum",
        "cyclic_voltammetry",
        "nyquist",
        "arrhenius",
        "tie_line",
        "molecule2d",
    }:
        return "Chemistry & spectroscopy"
    if name in {
        "stat_annotate",
        "kaplan_meier",
        "dose_response",
        "manhattan",
        "miami",
        "dotplot",
        "gene_track",
        "seqlogo",
        "phylo_tree",
        "oncoprint",
        "waterfall",
        "swimmer",
        "ramachandran",
        "circos",
        "circos_bed",
        "bed",
        "cytometry_gate",
    }:
        return "Biosciences & clinical"
    if name in {
        "plot3d",
        "scatter3d",
        "plot_surface",
        "plot_wireframe",
        "bar3d",
        "quiver3d",
        "contour3d",
        "voxels",
        "view_init",
    }:
        return "3D plotting"
    if name in {
        "add_beam",
        "add_scalebar",
        "get_coords_overlay",
        "pixel_to_world",
        "world_to_pixel",
        "set_global",
        "coastlines",
        "gridlines",
        "basemap",
        "choropleth",
        "geo_raster",
        "geo_vector",
        "geojson",
        "great_circle",
        "tissot",
        "north_arrow",
        "geo_scalebar",
        "hawkeye",
    } or name.startswith("wcs"):
        return "Geo & astronomy (WCS)"
    if name in {
        "colorbar",
        "legend",
        "panel",
        "panel_axes",
        "inset",
        "inset_axes",
        "twinx",
        "twiny",
        "altx",
        "alty",
        "dualx",
        "dualy",
        "secondary_xaxis",
        "secondary_yaxis",
        "indicate_inset_zoom",
    }:
        return "Guides, panels & twins"
    if name in {
        "text",
        "annotate",
        "adjust_text",
        "arrow",
        "curvedtext",
        "add_patch",
        "add_artist",
        "add_collection",
        "add_line",
    }:
        return "Text & patches"
    return "Formatting & axes state"


def build_entry(
    *,
    slug: str,
    symbol: str,
    name: str,
    lang: str,
    section: str,
    group: str,
    kind: str,
    obj: Any = None,
    drop_first: bool = False,
    raw_sig: str | None = None,
    raw_desc: str = "",
) -> dict[str, Any]:
    curated = CURATED_EXAMPLES.get(symbol, {})
    if obj is not None:
        resolved = resolve_delegated(name, obj) if symbol.startswith("ax.") else obj
        doc_primary = inspect.getdoc(obj) or ""
        doc_resolved = inspect.getdoc(resolved) or ""
        raw_doc = doc_resolved if len(doc_resolved) > len(doc_primary) else doc_primary
        summary, full_desc, doc_params, ret_doc = parse_doc_sections(raw_doc)
        curated_param_docs = curated.get("param_docs")
        if isinstance(curated_param_docs, dict):
            doc_params = {**doc_params, **curated_param_docs}
        params, ret_ann = extract_params(
            resolved, drop_first=drop_first, doc_params=doc_params
        )
        returns = curated.get("returns") or ret_doc or ret_ann
        if kind == "property":
            sig_short = symbol
            sig_full = f"{symbol} -> {returns}" if returns else symbol
        else:
            sig_short = (
                format_sig(symbol, params, max_len=92) if callable(resolved) else symbol
            )
            sig_full = (
                format_sig(symbol, params, max_len=800)
                if callable(resolved)
                else symbol
            )
    else:
        summary = raw_desc
        full_desc = raw_desc
        curated_params = curated.get("params")
        params = (
            [dict(p) for p in curated_params]
            if isinstance(curated_params, list)
            else []
        )
        sig_short = raw_sig or symbol
        sig_full = raw_sig or symbol
        returns = curated.get("returns", "")

    notes = curated.get("notes", "")
    if notes and notes not in full_desc:
        full_desc = (full_desc + "\n\n" + notes).strip() if full_desc else notes

    return {
        "slug": slug,
        "symbol": symbol,
        "name": name,
        "lang": lang,
        "section": section,
        "group": group,
        "kind": kind,
        "signature": sig_short,
        "full_signature": sig_full,
        "desc": summary,
        "full_desc": full_desc,
        "params": params,
        "returns": returns,
        "example": default_example(symbol, name, params, lang, kind=kind),
        "icon": ICON_MAP.get(name, "") if lang == "python" else "",
    }


def extract_python_api() -> dict[str, list[dict[str, Any]]]:
    top_entries: list[dict[str, Any]] = []
    for name in sorted(getattr(plt, "__all__", [])):
        if name.startswith("_"):
            continue
        obj = getattr(plt, name, None)
        if obj is None:
            continue
        kind = (
            "module"
            if inspect.ismodule(obj)
            else (
                "class"
                if inspect.isclass(obj)
                else ("function" if callable(obj) else "object")
            )
        )
        top_entries.append(
            build_entry(
                slug=make_slug("plt", name),
                symbol=f"plt.{name}",
                name=name,
                lang="python",
                section="Python top-level",
                group=classify_python_top(name, obj),
                kind=kind,
                obj=obj,
                drop_first=False,
            )
        )

    for mod_name, mod_obj, group_label in SCI_SUBMODULES:
        for name in sorted(getattr(mod_obj, "__all__", [])):
            if name.startswith("_"):
                continue
            obj = getattr(mod_obj, name, None)
            if obj is None:
                continue
            kind = (
                "class"
                if inspect.isclass(obj)
                else ("function" if callable(obj) else "constant")
            )
            top_entries.append(
                build_entry(
                    slug=make_slug(f"plt-{mod_name}", name),
                    symbol=f"plotato.{mod_name}.{name}",
                    name=name,
                    lang="python",
                    section="Python top-level",
                    group=group_label,
                    kind=kind,
                    obj=obj,
                    drop_first=False,
                )
            )

    fig_entries: list[dict[str, Any]] = []
    for name, member in sorted(inspect.getmembers(Figure)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            fig_entries.append(
                build_entry(
                    slug=make_slug("fig", name),
                    symbol=f"fig.{name}",
                    name=name,
                    lang="python",
                    section="Python Figure",
                    group="Figure property",
                    kind="property",
                    obj=member.fget,
                    drop_first=True,
                )
            )
        elif callable(member):
            fig_entries.append(
                build_entry(
                    slug=make_slug("fig", name),
                    symbol=f"fig.{name}",
                    name=name,
                    lang="python",
                    section="Python Figure",
                    group="Export & viewer"
                    if name.startswith(("to_", "save", "show", "render"))
                    else "Figure method",
                    kind="method",
                    obj=member,
                    drop_first=True,
                )
            )

    ax_entries: list[dict[str, Any]] = []
    for name, member in sorted(inspect.getmembers(Axes)):
        if name.startswith("_"):
            continue
        if isinstance(member, property):
            ax_entries.append(
                build_entry(
                    slug=make_slug("ax", name),
                    symbol=f"ax.{name}",
                    name=name,
                    lang="python",
                    section="Python Axes",
                    group="Formatting & axes state",
                    kind="property",
                    obj=member.fget,
                    drop_first=True,
                )
            )
        elif callable(member):
            ax_entries.append(
                build_entry(
                    slug=make_slug("ax", name),
                    symbol=f"ax.{name}",
                    name=name,
                    lang="python",
                    section="Python Axes",
                    group=classify_axes_method(name),
                    kind="method",
                    obj=member,
                    drop_first=True,
                )
            )

    return {"top_level": top_entries, "figure": fig_entries, "axes": ax_entries}


def extract_rust_api() -> list[dict[str, Any]]:
    src_dir = REPO_ROOT / "crates" / "plotato" / "src"
    preferred_order = [
        "lib.rs",
        "figure.rs",
        "axes.rs",
        "group.rs",
        "index.rs",
        "error.rs",
    ]
    files: list[Path] = []
    for fname in preferred_order:
        p = src_dir / fname
        if p.exists():
            files.append(p)
    for p in sorted(src_dir.glob("*.rs")):
        if p not in files:
            files.append(p)

    entries: list[dict[str, Any]] = []
    for path in files:
        src = path.read_text(encoding="utf-8")
        if "#[cfg(test)]" in src:
            src = src.split("#[cfg(test)]", 1)[0]
        current_owner = "plotato"
        lines = src.splitlines()
        for i, line in enumerate(lines):
            # Ignore trait impls (`impl Trait for Type`); only inherent impl blocks hold `pub fn`.
            if re.match(r"^\s*impl(?:<[^>]+>)?\s+.*\s+for\s+", line):
                continue
            m_impl = re.match(r"^\s*impl(?:<[^>]+>)?\s+(\w+)", line)
            if m_impl:
                current_owner = m_impl.group(1)
            m_fn = re.match(r"^\s*pub fn (\w+)\b", line)
            if m_fn:
                fn_name = m_fn.group(1)
                sig_parts = [line.strip()]
                j = i + 1
                while "{" not in sig_parts[-1] and j < min(i + 25, len(lines)):
                    sig_parts.append(lines[j].strip())
                    j += 1
                sig = re.sub(r"\s+", " ", " ".join(sig_parts).split("{")[0].strip())
                docs: list[str] = []
                k = i - 1
                while k >= 0 and lines[k].strip().startswith("///"):
                    docs.insert(0, lines[k].strip().lstrip("/").strip())
                    k -= 1
                desc = " ".join(docs).strip()
                owner = "plotato" if fn_name == "subplots" else current_owner
                entries.append(
                    build_entry(
                        slug=make_slug(f"rust-{owner.lower()}", fn_name),
                        symbol=f"{owner}::{fn_name}",
                        name=fn_name,
                        lang="rust",
                        section="Rust crate",
                        group=owner,
                        kind="fn",
                        raw_sig=sig,
                        raw_desc=desc,
                    )
                )
    return entries


def extract_julia_api() -> list[dict[str, Any]]:
    import importlib.util as _importlib_util

    helper_path = REPO_ROOT / "scripts" / "julia_source.py"
    spec = _importlib_util.spec_from_file_location("_plotato_julia_source", helper_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {helper_path}")
    mod = _importlib_util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    src = mod.read_julia_source(REPO_ROOT / "julia" / "src" / "Plotato.jl")
    m_exp = re.search(r"export\s+([\s\S]*?)\n\n", src)
    exported: list[str] = []
    if m_exp:
        exported = [
            tok.strip()
            for tok in m_exp.group(1).replace("\n", ",").split(",")
            if tok.strip()
        ]

    entries: list[dict[str, Any]] = []
    for sym in exported:
        m_fn = re.search(rf"function\s+{re.escape(sym)}\s*\(([^)]*)\)", src)
        if m_fn:
            clean_args = re.sub(r"\s+", " ", m_fn.group(1)).strip()
            sig = f"{sym}({clean_args})"
        else:
            sig = sym
        desc = ""
        if m_fn:
            prefix = src[: m_fn.start()].rstrip()
            if prefix.endswith('"""'):
                doc_start = prefix.rfind('"""', 0, len(prefix) - 3)
                if doc_start != -1:
                    for dl in prefix[doc_start + 3 : -3].strip().splitlines():
                        s = dl.strip()
                        if s and not s.startswith(sym):
                            desc = s
                            break
        group = (
            "Export"
            if sym
            in (
                "to_svg",
                "to_png",
                "to_png_cpu",
                "to_pdf",
                "to_html",
                "to_embed_html",
                "savefig",
            )
            else (
                "Plotting"
                if sym.endswith("!") and sym not in ("free!", "set_library!")
                else "Figure & runtime"
            )
        )
        entries.append(
            build_entry(
                slug=make_slug("julia", sym.replace("!", "_bang")),
                symbol=f"Plotato.{sym}",
                name=sym,
                lang="julia",
                section="Julia (Plotato.jl)",
                group=group,
                kind="function" if m_fn else "type",
                raw_sig=sig,
                raw_desc=desc,
            )
        )
    return entries


def extract_c_abi() -> list[dict[str, Any]]:
    src = (REPO_ROOT / "include" / "plotato.h").read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    pattern = re.compile(
        r"(/\*\*(?:(?!\*/).)*\*/)?\s*([A-Za-z_][A-Za-z0-9_*\s]+?)\s*(plotato_[a-z0-9_]+)\s*\(([^;]*)\);",
        re.DOTALL,
    )
    for m in pattern.finditer(src):
        raw_doc, ret, name, args = (
            m.group(1) or "",
            m.group(2).strip(),
            m.group(3),
            m.group(4),
        )
        sig = re.sub(r"\s+", " ", f"{ret} {name}({args.strip()})")
        desc = ""
        if raw_doc:
            for line in raw_doc.splitlines():
                s = line.strip().lstrip("/*").rstrip("*/").strip()
                if s:
                    desc = s
                    break
        group = (
            "Rendering"
            if "render" in name
            else (
                "Memory & errors"
                if ("free" in name or "error" in name)
                else "Figure & series"
            )
        )
        entries.append(
            build_entry(
                slug=make_slug("c", name),
                symbol=name,
                name=name,
                lang="c-abi",
                section="C99 ABI",
                group=group,
                kind="c-fn",
                raw_sig=sig,
                raw_desc=desc,
            )
        )
    return entries
