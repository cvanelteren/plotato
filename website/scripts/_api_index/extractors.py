"""Python/Rust/Julia/R/C ABI symbol extractors and entry builders for the API reference index."""

from __future__ import annotations

import dataclasses
import inspect
import re
from pathlib import Path
from typing import Any

from .c_examples import build_c_abi_example
from .config import (
    COMMON_PARAM_DOCS,
    ICON_MAP,
    INDEXED_CLASSES,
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
from .parsers import (
    RST_DOUBLE_BACKTICK_RE,  # noqa: F401
    SPHINX_ROLE_RE,  # noqa: F401
    clean_doc_param_type,
    clean_rst_inline,  # noqa: F401
    clean_summary,
    find_delegation_target,
    is_autogen_stub_example,
    is_self_contained_python_example,
    parse_c_doc,
    parse_c_params,
    parse_doc_rich,
    parse_julia_doc,
    parse_julia_params,
    parse_r_source_file,
    parse_rd_file,
    parse_rust_doc,
    parse_rust_fn_signature,
)


def make_slug(prefix: str, name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_]+", "-", name).strip("-").lower()
    return f"{prefix}-{clean}"


def resolve_delegated(name: str, member: Any) -> Any:
    """Resolve an ``Axes.<name>`` thin wrapper to its real underlying plotting helper via AST."""
    target, _ = find_delegation_target(
        name,
        member,
        owner_cls=Axes,
        fallback_modules=(extra_plots, plot_types, plot3d, sci_proj, chem, bio),
    )
    return target if target is not None else member


def clean_annotation(ann: Any) -> str:
    if ann is inspect.Parameter.empty or ann is inspect.Signature.empty:
        return ""
    if not isinstance(ann, str):
        import types
        from typing import Union, get_args, get_origin

        alias_entries: list[tuple[Any, str]] | None = getattr(
            clean_annotation, "_typing_alias_entries", None
        )
        if alias_entries is None:
            canonical_aliases = (
                "ArrayLike",
                "DataKeyOrArray",
                "DataContainer",
                "ColorLike",
                "ColorSequence",
                "RGBColor",
                "RGBAColor",
                "ColormapLike",
                "CycleLike",
                "NormLike",
                "ScaleLike",
                "BoundsLike",
                "SizeLike",
                "AlphaLike",
                "LevelsLike",
                "LabelLike",
                "GuidePlacement",
                "TransformLike",
                "LocatorLike",
                "FormatterLike",
                "UpSetMembershipsLike",
                "LineStyleLike",
                "LineStyleName",
                "DashTuple",
                "MarkerLike",
                "MarkerName",
                "ScalarValue",
                "NumericScalar",
                "AxisLimit",
                "LegendLoc",
                "PanelSide",
                "TitleLoc",
                "AbcLoc",
                "TickDir",
                "ExtendKind",
                "StepWhere",
                "OrientationKind",
                "ViolinSide",
                "BackendName",
                "BasemapName",
                "ScalebarUnits",
                "StabilityKind",
                "ScaleName",
                "GeoProjectionName",
                "ProjectionName",
            )
            alias_entries = []
            try:
                from plotato import _typing as _pt

                seen_vals: list[Any] = []
                for alias_name in canonical_aliases:
                    val = getattr(_pt, alias_name, None)
                    if val is None:
                        continue
                    if isinstance(val, type) and val in (int, float, str, bool, bytes):
                        continue
                    if any(val == prev for prev in seen_vals):
                        continue
                    seen_vals.append(val)
                    alias_entries.append((val, alias_name))
            except ImportError:
                pass
            clean_annotation._typing_alias_entries = alias_entries  # type: ignore[attr-defined]

        def _match_alias(obj: Any) -> str | None:
            for val, alias_name in alias_entries:
                try:
                    if obj is val or obj == val:
                        return alias_name
                except TypeError:
                    continue
            origin = get_origin(obj)
            if origin in (Union, types.UnionType):
                args = get_args(obj)
                non_none = [a for a in args if a is not type(None)]
                if non_none and len(non_none) < len(args):
                    if len(non_none) == 1:
                        inner = _match_alias(non_none[0])
                        if inner is not None:
                            return f"{inner} | None"
                    else:
                        reconstructed = non_none[0]
                        for item in non_none[1:]:
                            reconstructed = reconstructed | item
                        inner = _match_alias(reconstructed)
                        if inner is not None:
                            return f"{inner} | None"
            return None

        matched = _match_alias(ann)
        if matched is not None:
            return matched

    s = str(ann)
    s = re.sub(r"<class '([^']+)'>", r"\1", s)
    s = (
        s.replace("plotato._typing.", "")
        .replace("plotato.typing.", "")
        .replace("typing.", "")
        .replace("collections.abc.", "")
    )
    s = s.strip("'\"")
    if len(s) > 64:
        s = s[:61].rstrip() + "..."
    return s


def clean_default(val: Any) -> str:
    if val is inspect.Parameter.empty:
        return ""
    if type(val) is object:
        return "<unset>"
    r = repr(val)
    r = re.sub(r" at 0x[0-9a-fA-F]+>", ">", r)
    if len(r) > 36:
        r = r[:33] + "..."
    return r


def parse_doc_sections(doc: str) -> tuple[str, str, dict[str, str], str]:
    """Return ``(summary, full_desc, param_docs_from_doc, returns_str)``."""
    rich = parse_doc_rich(doc)
    return (
        rich["summary"],
        rich["full_desc"],
        rich["param_docs"],
        rich["returns"],
    )


def _select_param_type(ann_type: str, doc_type: str, has_default: bool) -> str:
    """Prefer documented accepted types when the Python annotation is empty or bare ``Any``."""
    cleaned_doc = clean_doc_param_type(doc_type, has_default=has_default)
    if not cleaned_doc:
        return ann_type
    if not ann_type or ann_type in ("Any", "object", "Any | None", "Optional[Any]"):
        return cleaned_doc
    return ann_type


def extract_params(
    obj: Any,
    drop_first: bool,
    doc_params: dict[str, str],
    doc_param_types: dict[str, str] | None = None,
    delegated: Any = None,
    hardcoded_kw: set[str] | None = None,
) -> tuple[list[dict[str, str]], str]:
    params_out: list[dict[str, str]] = []
    ret_ann = ""
    doc_types = doc_param_types or {}
    skip_kw = hardcoded_kw or set()

    def _sig_params(fn: Any, strip_first: bool) -> tuple[list[inspect.Parameter], str]:
        try:
            sig = inspect.signature(fn)
            ra = clean_annotation(sig.return_annotation)
            plist = list(sig.parameters.values())
            if (
                strip_first
                and plist
                and plist[0].name in ("self", "cls", "ax", "axes", "host_ax")
            ):
                plist = plist[1:]
            return plist, ra
        except (TypeError, ValueError):
            return [], ""

    primary_plist, ret_ann = _sig_params(obj, drop_first)
    if delegated is not None and delegated is not obj:
        del_plist, del_ret = _sig_params(delegated, True)
        if not ret_ann:
            ret_ann = del_ret

        # Keep wrapper's explicit non-varargs params first, enriched by delegated metadata
        del_by_name = {
            p.name: p
            for p in del_plist
            if p.kind
            not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        }
        del_has_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in del_plist)
        seen_names: set[str] = set()
        merged: list[inspect.Parameter] = []

        for p in primary_plist:
            if p.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            seen_names.add(p.name)
            # If wrapper left annotation as Any/empty, enrich from delegated param
            dp = del_by_name.get(p.name)
            if dp is not None:
                ann = (
                    dp.annotation
                    if clean_annotation(p.annotation) in ("", "Any")
                    and clean_annotation(dp.annotation) not in ("", "Any")
                    else p.annotation
                )
                default = (
                    dp.default
                    if p.default is inspect.Parameter.empty
                    and dp.default is not inspect.Parameter.empty
                    else p.default
                )
                merged.append(p.replace(annotation=ann, default=default))
            else:
                merged.append(p)

        # Append all explicit parameters exposed by the delegated target
        for dp in del_plist:
            if dp.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if dp.name in seen_names or dp.name in skip_kw or dp.name.startswith("_"):
                continue
            seen_names.add(dp.name)
            merged.append(dp)

        if del_has_kw:
            for dp in del_plist:
                if dp.kind == inspect.Parameter.VAR_KEYWORD:
                    merged.append(dp)
                    break
        plist = merged
    else:
        plist = primary_plist

    for p in plist:
        pname = p.name
        prefix = (
            "**"
            if p.kind == inspect.Parameter.VAR_KEYWORD
            else ("*" if p.kind == inspect.Parameter.VAR_POSITIONAL else "")
        )
        pdefault = clean_default(p.default)
        ann_type = clean_annotation(p.annotation)
        ptype = _select_param_type(
            ann_type,
            doc_types.get(pname, ""),
            has_default=bool(pdefault),
        )
        pdesc = doc_params.get(pname) or COMMON_PARAM_DOCS.get(pname) or ""
        params_out.append(
            {
                "name": f"{prefix}{pname}",
                "type": ptype,
                "default": pdefault,
                "desc": pdesc,
            }
        )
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
            return f"import plotato as plt\n\nvalue = {symbol}"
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
        if "." in symbol and not symbol.startswith(("plt.", "plotato.")):
            return f"import plotato as plt\n\n# Call on an instance of {symbol.split('.', 1)[0]}\nresult = obj.{name}({call_args})"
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
    if lang == "r":
        return f'library(plotato)\n\nfig <- plotato_figure()\nfig <- {name}(fig)\nplt_save(fig, "output.svg")'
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
        "AxesGrid",
        "SubplotGrid",
        "GridSpec",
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
    raw_full_desc: str | None = None,
    raw_params: list[dict[str, str]] | None = None,
    raw_returns: str = "",
    raw_notes: str = "",
    raw_raises: list[dict[str, str]] | None = None,
    raw_yields: str = "",
    raw_attributes: list[dict[str, str]] | None = None,
    raw_see_also: list[dict[str, str]] | None = None,
    raw_example: str = "",
) -> dict[str, Any]:
    curated = CURATED_EXAMPLES.get(symbol, {})
    notes_extra = ""
    raises: list[dict[str, str]] = []
    yields = ""
    attributes: list[dict[str, str]] = []
    see_also: list[dict[str, str]] = []
    source_example = ""

    if obj is not None:
        delegated_target: Any = None
        hardcoded_kw: set[str] = set()
        if symbol.startswith("ax."):
            delegated_target, hardcoded_kw = find_delegation_target(
                name,
                obj,
                owner_cls=Axes,
                fallback_modules=(extra_plots, plot_types, plot3d, sci_proj, chem, bio),
            )
        resolved = delegated_target if delegated_target is not None else obj

        doc_primary = inspect.getdoc(obj) or ""
        doc_resolved = inspect.getdoc(resolved) or "" if resolved is not obj else ""
        # Normalize CPython version differences in types.UnionType.__doc__
        # (Python 3.10–3.12 / 3.13.18 use "Represent a PEP 604 union type",
        # while Python 3.13.0 uses "Represent a union type").
        if doc_primary.startswith("Represent a union type"):
            doc_primary = doc_primary.replace(
                "Represent a union type", "Represent a PEP 604 union type", 1
            )
        if doc_resolved.startswith("Represent a union type"):
            doc_resolved = doc_resolved.replace(
                "Represent a union type", "Represent a PEP 604 union type", 1
            )
        rich_primary = parse_doc_rich(doc_primary)
        rich_resolved = (
            parse_doc_rich(doc_resolved) if doc_resolved else parse_doc_rich("")
        )

        # Prefer richer prose between primary wrapper and delegated helper
        if len(rich_resolved["full_desc"]) > len(rich_primary["full_desc"]):
            summary = rich_resolved["summary"] or rich_primary["summary"]
            full_desc = rich_resolved["full_desc"]
        else:
            summary = rich_primary["summary"] or rich_resolved["summary"]
            full_desc = rich_primary["full_desc"] or rich_resolved["full_desc"]

        doc_params = {**rich_resolved["param_docs"], **rich_primary["param_docs"]}
        doc_param_types = {
            **rich_resolved["param_types"],
            **rich_primary["param_types"],
        }
        if inspect.isclass(obj):
            for attr_item in rich_primary["attributes"] or rich_resolved["attributes"]:
                aname = attr_item.get("name", "")
                if aname and aname not in doc_params and attr_item.get("desc"):
                    doc_params[aname] = attr_item["desc"]
                if aname and aname not in doc_param_types and attr_item.get("type"):
                    doc_param_types[aname] = attr_item["type"]
        curated_param_docs = curated.get("param_docs")
        if isinstance(curated_param_docs, dict):
            doc_params = {**doc_params, **curated_param_docs}

        params, ret_ann = extract_params(
            obj,
            drop_first=drop_first,
            doc_params=doc_params,
            doc_param_types=doc_param_types,
            delegated=delegated_target,
            hardcoded_kw=hardcoded_kw,
        )
        ret_doc = rich_primary["returns"] or rich_resolved["returns"]
        returns = curated.get("returns") or ret_doc or ret_ann
        yields = rich_primary["yields"] or rich_resolved["yields"]
        notes_extra = rich_primary["notes"] or rich_resolved["notes"]
        raises = rich_primary["raises"] or rich_resolved["raises"]
        attributes = rich_primary["attributes"] or rich_resolved["attributes"]
        see_also = rich_primary["see_also"] or rich_resolved["see_also"]

        # Populate dataclass fields as attributes when none documented explicitly
        if not attributes and inspect.isclass(obj) and dataclasses.is_dataclass(obj):
            for fld in dataclasses.fields(obj):
                if fld.name.startswith("_"):
                    continue
                attributes.append(
                    {
                        "name": fld.name,
                        "type": clean_annotation(fld.type),
                        "desc": doc_params.get(fld.name, ""),
                    }
                )

        cand_ex = rich_primary["example"] or rich_resolved["example"]
        if cand_ex and is_self_contained_python_example(cand_ex):
            source_example = cand_ex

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
        summary = clean_summary(raw_desc) if raw_desc else ""
        full_desc = raw_full_desc if raw_full_desc is not None else raw_desc
        curated_params = curated.get("params")
        if raw_params:
            if isinstance(curated_params, list):
                curated_by_name = {
                    p["name"]: p
                    for p in curated_params
                    if isinstance(p, dict) and p.get("name")
                }
                params = []
                for p in raw_params:
                    cp = curated_by_name.get(p["name"], {})
                    params.append(
                        {
                            "name": p["name"],
                            "type": p.get("type") or cp.get("type", ""),
                            "default": p.get("default") or cp.get("default", ""),
                            "desc": p.get("desc") or cp.get("desc", ""),
                        }
                    )
            else:
                params = [dict(p) for p in raw_params]
        elif isinstance(curated_params, list):
            params = [dict(p) for p in curated_params]
        else:
            params = []
        sig_short = raw_sig or symbol
        sig_full = raw_sig or symbol
        returns = curated.get("returns") or raw_returns
        yields = raw_yields
        notes_extra = raw_notes
        raises = list(raw_raises) if raw_raises else []
        attributes = list(raw_attributes) if raw_attributes else []
        see_also = list(raw_see_also) if raw_see_also else []
        if raw_example and not is_autogen_stub_example(raw_example, lang=lang):
            source_example = raw_example

    curated_notes = curated.get("notes", "")
    if curated_notes:
        if notes_extra and curated_notes not in notes_extra:
            notes_extra = (notes_extra + "\n\n" + curated_notes).strip()
        elif not notes_extra:
            notes_extra = curated_notes

    if source_example:
        example = source_example
        source_has_example = True
    elif symbol in CURATED_EXAMPLES:
        example = CURATED_EXAMPLES[symbol]["example"]
        source_has_example = True
    else:
        example = default_example(symbol, name, params, lang, kind=kind)
        source_has_example = False

    entry: dict[str, Any] = {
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
        "example": example,
        "icon": ICON_MAP.get(name, "") if lang == "python" else "",
        "_source_has_example": source_has_example,
        "_source_has_full_desc": bool(full_desc),
        "_source_has_returns": bool(returns),
    }
    if notes_extra:
        entry["notes"] = notes_extra
    if yields:
        entry["yields"] = yields
    if raises:
        entry["raises"] = raises
    if attributes:
        entry["attributes"] = attributes
    if see_also:
        entry["see_also"] = see_also
    return entry


def _extract_class_members(cls_name: str, cls_obj: Any) -> list[dict[str, Any]]:
    """Extract public methods and properties defined on Plotato classes in ``cls_obj.__mro__``."""
    entries: list[dict[str, Any]] = []
    seen: dict[str, Any] = {}
    for base in cls_obj.__mro__:
        if not getattr(base, "__module__", "").startswith("plotato"):
            continue
        for member_name, raw_member in base.__dict__.items():
            if member_name.startswith("_") or member_name in seen:
                continue
            if isinstance(
                raw_member, (property, staticmethod, classmethod)
            ) or callable(raw_member):
                seen[member_name] = raw_member

    for member_name in sorted(seen):
        raw_member = seen[member_name]
        if isinstance(raw_member, property):
            entries.append(
                build_entry(
                    slug=make_slug(f"cls-{cls_name.lower()}", member_name),
                    symbol=f"{cls_name}.{member_name}",
                    name=member_name,
                    lang="python",
                    section="Python classes",
                    group=cls_name,
                    kind="property",
                    obj=raw_member.fget,
                    drop_first=True,
                )
            )
        elif isinstance(raw_member, staticmethod):
            entries.append(
                build_entry(
                    slug=make_slug(f"cls-{cls_name.lower()}", member_name),
                    symbol=f"{cls_name}.{member_name}",
                    name=member_name,
                    lang="python",
                    section="Python classes",
                    group=cls_name,
                    kind="method",
                    obj=raw_member.__func__,
                    drop_first=False,
                )
            )
        elif isinstance(raw_member, classmethod):
            entries.append(
                build_entry(
                    slug=make_slug(f"cls-{cls_name.lower()}", member_name),
                    symbol=f"{cls_name}.{member_name}",
                    name=member_name,
                    lang="python",
                    section="Python classes",
                    group=cls_name,
                    kind="method",
                    obj=raw_member.__func__,
                    drop_first=True,
                )
            )
        else:
            entries.append(
                build_entry(
                    slug=make_slug(f"cls-{cls_name.lower()}", member_name),
                    symbol=f"{cls_name}.{member_name}",
                    name=member_name,
                    lang="python",
                    section="Python classes",
                    group=cls_name,
                    kind="method",
                    obj=raw_member,
                    drop_first=True,
                )
            )
    return entries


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

    class_entries: list[dict[str, Any]] = []
    for cls_name, cls_obj in INDEXED_CLASSES:
        class_entries.extend(_extract_class_members(cls_name, cls_obj))

    return {
        "top_level": top_entries,
        "figure": fig_entries,
        "axes": ax_entries,
        "classes": class_entries,
    }


def _collect_rust_doc_lines(lines: list[str], item_idx: int) -> list[str]:
    """Collect contiguous `///` doc lines immediately preceding ``item_idx`` (skipping #[attr])."""
    docs: list[str] = []
    k = item_idx - 1
    while k >= 0:
        s = lines[k].strip()
        if s.startswith("///"):
            content = s[3:]
            content = content.removeprefix(" ")
            docs.insert(0, content)
            k -= 1
        elif s.startswith("#[") or s == "":
            if docs:
                break
            if s.startswith("#["):
                k -= 1
            else:
                break
        else:
            break
    return docs


def _parse_rust_type_fields(
    lines: list[str], start_idx: int, kind: str
) -> list[dict[str, str]]:
    """Extract documented `pub` struct fields or enum variants from a Rust type block."""
    attrs: list[dict[str, str]] = []
    # Find opening '{'
    j = start_idx
    brace_depth = 0
    found_brace = False
    pending_docs: list[str] = []
    while j < len(lines):
        ln = lines[j]
        s = ln.strip()
        if not found_brace:
            if "{" in ln:
                found_brace = True
                brace_depth += ln.count("{") - ln.count("}")
                if brace_depth <= 0:
                    break
            elif ";" in ln:
                break
            j += 1
            continue

        if brace_depth == 1:
            if s.startswith("///"):
                content = s[3:]
                content = content.removeprefix(" ")
                pending_docs.append(content)
            elif s.startswith("#[") or not s:
                pass
            elif kind == "struct":
                m_fld = re.match(r"^pub\s+([A-Za-z_]\w*)\s*:\s*([^,]+),?", s)
                if m_fld:
                    fdoc = parse_rust_doc(pending_docs)["full_desc"]
                    attrs.append(
                        {
                            "name": m_fld.group(1),
                            "type": m_fld.group(2).strip(),
                            "desc": fdoc,
                        }
                    )
                    pending_docs = []
                else:
                    pending_docs = []
            elif kind == "enum":
                m_var = re.match(
                    r"^([A-Z][A-Za-z0-9_]*)(?:\(([^)]*)\)|\{[^}]*\})?\s*,?", s
                )
                if m_var:
                    vdoc = parse_rust_doc(pending_docs)["full_desc"]
                    attrs.append(
                        {
                            "name": m_var.group(1),
                            "type": (m_var.group(2) or "").strip(),
                            "desc": vdoc,
                        }
                    )
                    pending_docs = []
                else:
                    pending_docs = []

        brace_depth += ln.count("{") - ln.count("}")
        if brace_depth <= 0:
            break
        j += 1
    return attrs


def extract_rust_api() -> list[dict[str, Any]]:
    src_dir = REPO_ROOT / "crates" / "plotato" / "src"

    def _is_rust_test_file(path: Path, root: Path) -> bool:
        rel_parts = path.relative_to(root).parts
        if "tests" in rel_parts[:-1]:
            return True
        return path.name == "tests.rs" or path.name.endswith(("_tests.rs", "_test.rs"))

    def _iter_rust_module_files(stem: str) -> list[Path]:
        out: list[Path] = []
        single = src_dir / f"{stem}.rs"
        if single.is_file():
            out.append(single)
        subdir = src_dir / stem
        if subdir.is_dir():
            mod_rs = subdir / "mod.rs"
            if mod_rs.is_file():
                out.append(mod_rs)
            for p in sorted(subdir.rglob("*.rs")):
                if p == mod_rs or _is_rust_test_file(p, subdir):
                    continue
                out.append(p)
        return out

    preferred_stems = [
        "lib",
        "figure",
        "axes",
        "group",
        "index",
        "error",
    ]
    files: list[Path] = []
    seen_files: set[Path] = set()
    for stem in preferred_stems:
        for p in _iter_rust_module_files(stem):
            if p not in seen_files:
                files.append(p)
                seen_files.add(p)
    for p in sorted(src_dir.rglob("*.rs")):
        if p in seen_files or _is_rust_test_file(p, src_dir):
            continue
        files.append(p)
        seen_files.add(p)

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
                continue

            m_type = re.match(r"^pub\s+(struct|enum)\s+([A-Z][A-Za-z0-9_]*)\b", line)
            if m_type:
                tkind, tname = m_type.group(1), m_type.group(2)
                doc_lines = _collect_rust_doc_lines(lines, i)
                parsed = parse_rust_doc(doc_lines)
                attrs = _parse_rust_type_fields(lines, i, tkind)
                entries.append(
                    build_entry(
                        slug=make_slug(f"rust-{tkind}", tname),
                        symbol=f"plotato::{tname}",
                        name=tname,
                        lang="rust",
                        section="Rust crate",
                        group="Types & configs",
                        kind=tkind,
                        raw_sig=f"pub {tkind} {tname}",
                        raw_desc=parsed["summary"],
                        raw_full_desc=parsed["full_desc"],
                        raw_notes=parsed["notes"],
                        raw_raises=parsed["raises"],
                        raw_attributes=attrs,
                        raw_example=parsed["example"],
                    )
                )
                continue

            m_fn = re.match(r"^\s*pub fn (\w+)\b", line)
            if m_fn:
                fn_name = m_fn.group(1)
                sig_parts = [line.strip()]
                j = i + 1
                while "{" not in sig_parts[-1] and j < min(i + 25, len(lines)):
                    sig_parts.append(lines[j].strip())
                    j += 1
                sig = re.sub(r"\s+", " ", " ".join(sig_parts).split("{")[0].strip())
                doc_lines = _collect_rust_doc_lines(lines, i)
                parsed = parse_rust_doc(doc_lines)
                params, ret_type = parse_rust_fn_signature(sig, parsed["param_docs"])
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
                        raw_desc=parsed["summary"],
                        raw_full_desc=parsed["full_desc"],
                        raw_params=params,
                        raw_returns=parsed["returns"] or ret_type,
                        raw_notes=parsed["notes"],
                        raw_raises=parsed["raises"],
                        raw_example=parsed["example"],
                    )
                )
    return entries


def _find_julia_def(src: str, sym: str) -> tuple[str, str, int, str]:
    """Locate Julia function, short-form def, or struct for ``sym``.

    Returns ``(kind, sig, start_offset, raw_args_str)``.
    """
    # 1. Explicit `function sym(...)` with balanced parentheses
    m_fn = re.search(rf"(?:^|\n)function\s+{re.escape(sym)}\s*\(", src)
    if m_fn:
        open_idx = m_fn.end() - 1
        depth = 1
        pos = open_idx + 1
        while pos < len(src) and depth > 0:
            if src[pos] == "(":
                depth += 1
            elif src[pos] == ")":
                depth -= 1
            pos += 1
        raw_args = (
            re.sub(r"\s+", " ", src[open_idx + 1 : pos - 1]).strip().rstrip(",").strip()
        )
        start = m_fn.start() + (1 if src[m_fn.start()] == "\n" else 0)
        return "function", f"{sym}({raw_args})", start, raw_args

    # 2. Short-form one-liner `sym(...) = ...`
    m_short = re.search(
        rf"(?:^|\n){re.escape(sym)}\s*\(([^)\n]*)\)\s*(?:::\s*[^\s=]+)?\s*=",
        src,
    )
    if m_short:
        raw_args = re.sub(r"\s+", " ", m_short.group(1)).strip()
        start = m_short.start() + (1 if src[m_short.start()] == "\n" else 0)
        return "function", f"{sym}({raw_args})", start, raw_args

    # 3. Struct or abstract type
    m_type = re.search(
        rf"(?:^|\n)(?:mutable\s+)?(?:struct|abstract\s+type)\s+{re.escape(sym)}\b",
        src,
    )
    if m_type:
        start = m_type.start() + (1 if src[m_type.start()] == "\n" else 0)
        return "type", sym, start, ""

    return "type", sym, -1, ""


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
        kind, sig, start_idx, raw_args = _find_julia_def(src, sym)
        raw_doc = ""
        if start_idx >= 0:
            prefix = src[:start_idx].rstrip()
            if prefix.endswith('"""'):
                doc_start = prefix.rfind('"""', 0, len(prefix) - 3)
                if doc_start != -1:
                    raw_doc = prefix[doc_start + 3 : -3]
        parsed = parse_julia_doc(raw_doc, sym)
        params = parse_julia_params(raw_args, parsed["param_docs"]) if raw_args else []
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
                kind=kind,
                raw_sig=sig,
                raw_desc=parsed["summary"],
                raw_full_desc=parsed["full_desc"],
                raw_params=params,
                raw_returns=parsed["returns"],
                raw_notes=parsed["notes"],
                raw_example=parsed["example"],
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
            re.sub(r"\s+", " ", m.group(2)).strip(),
            m.group(3),
            m.group(4),
        )
        sig = re.sub(r"\s+", " ", f"{ret} {name}({args.strip()})")
        parsed = parse_c_doc(raw_doc)
        params = parse_c_params(args, parsed["param_docs"])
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
                raw_desc=parsed["summary"],
                raw_full_desc=parsed["full_desc"],
                raw_params=params,
                raw_returns=parsed["returns"] or ret,
                raw_notes=parsed["notes"],
                raw_see_also=parsed["see_also"],
                raw_example=build_c_abi_example(name, ret, params),
            )
        )
    return entries


_R_FILE_GROUPS: dict[str, str] = {
    "figure.R": "Figure & styling",
    "layers.R": "Core layers",
    "stats.R": "Statistics & distributions",
    "bio.R": "Biosciences & clinical",
    "sci_chem.R": "Chemistry & sci projections",
    "geo.R": "Geo & WCS",
    "grammar_stream.R": "Grammar & streaming",
    "interactive.R": "Interactive & reactive",
    "render.R": "Rendering & export",
}


def extract_r_api() -> list[dict[str, Any]]:
    """Extract all exported R functions from ``r/NAMESPACE``, ``r/R/*.R``, and ``r/man/*.Rd``."""
    r_root = REPO_ROOT / "r"
    ns_path = r_root / "NAMESPACE"
    if not ns_path.exists():
        return []

    exported = sorted(
        set(
            re.findall(
                r"export\(\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*\)",
                ns_path.read_text(encoding="utf-8"),
            )
        )
    )

    r_funcs: dict[str, dict[str, Any]] = {}
    r_src_dir = r_root / "R"
    if r_src_dir.exists():
        for path in sorted(r_src_dir.glob("*.R")):
            r_funcs.update(parse_r_source_file(path))

    rd_by_alias: dict[str, dict[str, Any]] = {}
    rd_dir = r_root / "man"
    if rd_dir.exists():
        for path in sorted(rd_dir.glob("*.Rd")):
            parsed_rd = parse_rd_file(path)
            for alias in parsed_rd["aliases"]:
                rd_by_alias[alias] = parsed_rd

    entries: list[dict[str, Any]] = []
    for fn_name in exported:
        fn_meta = r_funcs.get(fn_name, {})
        rd_meta = rd_by_alias.get(fn_name, {})

        # Merge parameters: start with R formals and populate descriptions from roxygen + Rd
        rd_pdocs = rd_meta.get("param_docs", {})
        rox_pdocs = fn_meta.get("rox_params", {})
        params: list[dict[str, str]] = []
        for formal in fn_meta.get("formals", []):
            pname = formal["name"]
            pdesc = rox_pdocs.get(pname) or rd_pdocs.get(pname) or ""
            params.append(
                {
                    "name": pname,
                    "type": "",
                    "default": formal.get("default", ""),
                    "desc": pdesc,
                }
            )

        sig_short = (
            format_sig(fn_name, params, max_len=92) if params else f"{fn_name}()"
        )
        sig_full = (
            format_sig(fn_name, params, max_len=800) if params else f"{fn_name}()"
        )

        rox_desc = fn_meta.get("rox_desc", "")
        rd_desc = rd_meta.get("description", "")
        rd_title = rd_meta.get("title", "")
        full_desc = rox_desc or rd_desc or rd_title
        summary = clean_summary(full_desc.split("\n\n", 1)[0]) if full_desc else ""
        returns = fn_meta.get("rox_return") or rd_meta.get("value", "")
        notes = rd_meta.get("details", "")
        example = fn_meta.get("rox_example") or rd_meta.get("example", "")
        src_file = fn_meta.get("file", "")
        group = _R_FILE_GROUPS.get(src_file, "R API")

        entries.append(
            build_entry(
                slug=make_slug("r", fn_name),
                symbol=fn_name,
                name=fn_name,
                lang="r",
                section="R (plotato)",
                group=group,
                kind="function",
                raw_sig=sig_full if len(sig_full) <= 92 else sig_short,
                raw_desc=summary,
                raw_full_desc=full_desc,
                raw_params=params,
                raw_returns=returns,
                raw_notes=notes,
                raw_example=example,
            )
        )
        # Keep full_signature exact even when sig_short truncated
        entries[-1]["signature"] = sig_short
        entries[-1]["full_signature"] = sig_full

    return entries
