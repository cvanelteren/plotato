"""Thin 3-tool Code Mode and MCP wrapper for Plotato.

Exposes three token-efficient tools for AI coding agents and Model Context
Protocol (MCP) clients:

1. :func:`plotato_schema` — compact, live-introspected Python API signatures,
   topic directory, ``rc`` keys, and ``FigureSpec`` field inventory + example.
2. :func:`plotato_exec` — renders either declarative ``FigureSpec`` JSON
   directly in Rust (no Python ``exec``) or a Plotato Python script inside an
   isolated subprocess with AST screening, restricted builtins, and a hard
   timeout.
3. :func:`plotato_inspect` — inspects a ``Figure`` or ``FigureSpec`` JSON via
   Plotato's real Rust layout solver and reports bounds, geometry, layout
   warnings, and an accessible summary. Through :class:`CodeModeServer` / MCP,
   it also accepts a cached ``figure_id`` returned by ``plotato_exec``.

Security note
-------------
In default restricted mode (``allow_unsafe=False``), ``plotato_exec(code=...)``
provides defense-in-depth (static AST allowlist, restricted builtins, no dunder
or frame-introspection attribute access, blocked ``Figure.save()``, clean
environment, and an isolated subprocess with a hard timeout). It is intended
for trusted/semi-trusted agent plotting workflows, not as an OS-level VM or
container boundary for hostile multi-tenant code.

Run as an MCP JSON-RPC 2.0 server over stdio::

    python -m plotato.codemode
    plotato-mcp --output-dir ./figures
"""

from __future__ import annotations

import argparse
import ast
import base64
import collections
import copy
import inspect
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TextIO

import plotato as plt
from plotato._codemode_worker import BLOCKED_SUBMODULES, SAFE_IMPORT_ROOTS
from plotato.axes import Axes
from plotato.figure import Figure

__all__ = [
    "MCP_TOOLS",
    "CodeModeExecError",
    "CodeModeServer",
    "main",
    "plotato_exec",
    "plotato_inspect",
    "plotato_schema",
    "serve_mcp",
]

SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)

_VALID_OUTPUT_FORMATS: frozenset[str] = frozenset(
    {"png", "svg", "pdf", "html", "typst", "json"}
)

_MAX_SPEC_BYTES: int = 20 * 1024 * 1024  # 20 MiB guard for external JSON specs
_MAX_CODE_BYTES: int = 256 * 1024  # 256 KiB guard for inline Python snippets

# Top-level constructors prioritized on bare symbol lookup (e.g. "subplots").
_BARE_TOP_LEVEL_PRIORITY: frozenset[str] = frozenset({"subplots", "figure", "facet"})

# Names forbidden as direct references or calls in restricted AST mode.
_BANNED_AST_NAMES: frozenset[str] = frozenset(
    {
        "__builtins__",
        "__cached__",
        "__file__",
        "__import__",
        "__loader__",
        "__spec__",
        "breakpoint",
        "compile",
        "copyright",
        "credits",
        "delattr",
        "dir",
        "eval",
        "exec",
        "exit",
        "getattr",
        "globals",
        "help",
        "input",
        "license",
        "locals",
        "memoryview",
        "object",
        "open",
        "quit",
        "setattr",
        "super",
        "type",
        "vars",
    }
)

# Frame / generator / coroutine introspection and file-I/O attributes blocked in restricted mode.
_BANNED_AST_ATTRS: frozenset[str] = frozenset(
    {
        "ag_code",
        "ag_frame",
        "cr_code",
        "cr_frame",
        "f_back",
        "f_builtins",
        "f_code",
        "f_globals",
        "f_locals",
        "fromfile",
        "func_code",
        "func_globals",
        "genfromtxt",
        "gi_code",
        "gi_frame",
        "load",
        "load_plotatorc",
        "load_ultraplotrc",
        "load_user_rc",
        "loadtxt",
        "memmap",
        "read_csv",
        "read_json",
        "read_parquet",
        "register_fonts",
        "save",
        "save_animation",
        "save_gif",
        "savefig",
        "savetxt",
        "savez",
        "savez_compressed",
        "tb_frame",
        "tb_next",
        "to_csv",
        "to_parquet",
        "tofile",
    }
)


class CodeModeExecError(RuntimeError):
    """Execution error raised by ``plotato_exec`` with captured worker diagnostics.

    Parameters
    ----------
    message : str
        Primary error message summarizing the failed code or spec execution.
    error_type : str, default 'RuntimeError'
        Original exception class name reported by the worker subprocess.
    stdout : str, default ''
        Captured standard output produced before the error occurred.
    stderr : str, default ''
        Captured standard error produced before the error occurred.
    traceback_text : str, default ''
        Formatted Python traceback string captured from the isolated worker.
    """

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "RuntimeError",
        stdout: str = "",
        stderr: str = "",
        traceback_text: str = "",
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.codemode_stdout = stdout
        self.codemode_stderr = stderr
        self.codemode_traceback = traceback_text


class _UnknownToolError(Exception):
    """Internal sentinel for unknown MCP tool names (mapped to JSON-RPC -32602)."""


@dataclass
class _CachedFigure:
    spec_doc: dict[str, Any]
    layout_doc: dict[str, Any]
    render_dpi: float | None = None


# Curated topic catalog mapped to live Plotato symbols so signatures never drift.
_TOPIC_SPECS: dict[str, tuple[str, tuple[tuple[str, str], ...]]] = {
    "figure": (
        "Figure creation, layout, journal presets, and export",
        (
            ("plt.subplots", "top:subplots"),
            ("plt.figure", "top:figure"),
            ("plt.compose", "top:compose"),
            ("plt.spacer", "top:spacer"),
            ("plt.facet", "top:facet"),
            ("plt.FacetGrid", "top:FacetGrid"),
            ("plt.GridSpec", "top:GridSpec"),
            ("Figure.format", "Figure:format"),
            ("Figure.apply_journal", "Figure:apply_journal"),
            ("Figure.check", "Figure:check"),
            ("Figure.simulate_cvd", "Figure:simulate_cvd"),
            ("Figure.cvd_preview", "Figure:cvd_preview"),
            ("Figure.set_size_inches", "Figure:set_size_inches"),
            ("Figure.save", "Figure:save"),
            ("Figure.to_png", "Figure:to_png"),
            ("Figure.to_svg", "Figure:to_svg"),
            ("Figure.to_pdf", "Figure:to_pdf"),
            ("Figure.to_embed_html", "Figure:to_embed_html"),
            ("Figure.to_typst", "Figure:to_typst"),
            ("Figure.to_json", "Figure:to_json"),
            ("Figure.from_json", "Figure:from_json"),
            ("Figure.apply_patch", "Figure:apply_patch"),
            ("Figure.update_series", "Figure:update_series"),
            ("Figure.layout_json", "Figure:layout_json"),
            ("Figure.to_widget", "Figure:to_widget"),
            ("Figure.colorbar", "Figure:colorbar"),
            ("Figure.legend", "Figure:legend"),
        ),
    ),
    "axes": (
        "Core Axes configuration, twins, panels, insets, and annotations",
        (
            ("Axes.format", "Axes:format"),
            ("Axes.set_title", "Axes:set_title"),
            ("Axes.set_xlabel", "Axes:set_xlabel"),
            ("Axes.set_ylabel", "Axes:set_ylabel"),
            ("Axes.set_xlim", "Axes:set_xlim"),
            ("Axes.set_ylim", "Axes:set_ylim"),
            ("Axes.set_xscale", "Axes:set_xscale"),
            ("Axes.set_yscale", "Axes:set_yscale"),
            ("Axes.set_xticks", "Axes:set_xticks"),
            ("Axes.set_yticks", "Axes:set_yticks"),
            ("Axes.tick_params", "Axes:tick_params"),
            ("Axes.legend", "Axes:legend"),
            ("Axes.colorbar", "Axes:colorbar"),
            ("Axes.twinx", "Axes:twinx"),
            ("Axes.twiny", "Axes:twiny"),
            ("Axes.panel", "Axes:panel"),
            ("Axes.inset_axes", "Axes:inset_axes"),
            ("Axes.text", "Axes:text"),
            ("Axes.annotate", "Axes:annotate"),
            ("Axes.add_patch", "Axes:add_patch"),
            ("Axes.clear", "Axes:clear"),
        ),
    ),
    "1d": (
        "1D lines, scatters, bars, areas, stems, errorbars, and reference lines",
        (
            ("Axes.plot", "Axes:plot"),
            ("Axes.scatter", "Axes:scatter"),
            ("Axes.step", "Axes:step"),
            ("Axes.bar", "Axes:bar"),
            ("Axes.barh", "Axes:barh"),
            ("Axes.area", "Axes:area"),
            ("Axes.fill", "Axes:fill"),
            ("Axes.fill_between", "Axes:fill_between"),
            ("Axes.fill_betweenx", "Axes:fill_betweenx"),
            ("Axes.stackplot", "Axes:stackplot"),
            ("Axes.stairs", "Axes:stairs"),
            ("Axes.stem", "Axes:stem"),
            ("Axes.errorbar", "Axes:errorbar"),
            ("Axes.lollipop", "Axes:lollipop"),
            ("Axes.parametric", "Axes:parametric"),
            ("Axes.eventplot", "Axes:eventplot"),
            ("Axes.pie", "Axes:pie"),
            ("Axes.axhline", "Axes:axhline"),
            ("Axes.axvline", "Axes:axvline"),
            ("Axes.axhspan", "Axes:axhspan"),
            ("Axes.axvspan", "Axes:axvspan"),
            ("Axes.hlines", "Axes:hlines"),
            ("Axes.vlines", "Axes:vlines"),
        ),
    ),
    "2d": (
        "2D scalar fields, heatmaps, contours, vectors, and grids",
        (
            ("Axes.pcolormesh", "Axes:pcolormesh"),
            ("Axes.pcolor", "Axes:pcolor"),
            ("Axes.imshow", "Axes:imshow"),
            ("Axes.heatmap", "Axes:heatmap"),
            ("Axes.contour", "Axes:contour"),
            ("Axes.contourf", "Axes:contourf"),
            ("Axes.tricontour", "Axes:tricontour"),
            ("Axes.tricontourf", "Axes:tricontourf"),
            ("Axes.tripcolor", "Axes:tripcolor"),
            ("Axes.quiver", "Axes:quiver"),
            ("Axes.curved_quiver", "Axes:curved_quiver"),
            ("Axes.streamplot", "Axes:streamplot"),
            ("Axes.barbs", "Axes:barbs"),
            ("Axes.hexbin", "Axes:hexbin"),
            ("Axes.hist2d", "Axes:hist2d"),
            ("Axes.datashade", "Axes:datashade"),
        ),
    ),
    "stats": (
        "Distributions, categorical plots, statistical diagnostics, and flows",
        (
            ("Axes.hist", "Axes:hist"),
            ("Axes.kde", "Axes:kde"),
            ("Axes.ecdf", "Axes:ecdf"),
            ("Axes.boxplot", "Axes:boxplot"),
            ("Axes.violinplot", "Axes:violinplot"),
            ("Axes.raincloud", "Axes:raincloud"),
            ("Axes.ridgeline", "Axes:ridgeline"),
            ("Axes.beeswarm", "Axes:beeswarm"),
            ("Axes.volcano", "Axes:volcano"),
            ("Axes.forest", "Axes:forest"),
            ("Axes.qqplot", "Axes:qqplot"),
            ("Axes.bland_altman", "Axes:bland_altman"),
            ("Axes.treemap", "Axes:treemap"),
            ("Axes.sankey", "Axes:sankey"),
            ("Axes.chord", "Axes:chord"),
            ("Axes.parallel_coords", "Axes:parallel_coords"),
            ("Axes.radar", "Axes:radar"),
        ),
    ),
    "dynamical": (
        "Dynamical systems: equilibria, bifurcations, and phase trajectories",
        (
            ("Axes.fixed_points", "Axes:fixed_points"),
            ("Axes.bifurcation", "Axes:bifurcation"),
            ("Axes.trajectory", "Axes:trajectory"),
        ),
    ),
    "geo": (
        "Cartographic projections, rasters, choropleths, and vector overlays",
        (
            ("plt.Proj", "top:Proj"),
            ("Axes.geo_raster", "Axes:geo_raster"),
            ("Axes.geo_vector", "Axes:geo_vector"),
            ("Axes.geo_scalebar", "Axes:geo_scalebar"),
            ("Axes.choropleth", "Axes:choropleth"),
            ("plt.available_geo_projections", "top:available_geo_projections"),
            ("plt.available_basemaps", "top:available_basemaps"),
            ("plt.builtin_countries", "top:builtin_countries"),
        ),
    ),
    "3d": (
        "3D surfaces, meshes, scatter, lines, bars, contours, and voxels",
        (
            ("Axes.plot3d", "Axes:plot3d"),
            ("Axes.line3d", "Axes:line3d"),
            ("Axes.scatter3d", "Axes:scatter3d"),
            ("Axes.plot_surface", "Axes:plot_surface"),
            ("Axes.mesh3d", "Axes:mesh3d"),
            ("Axes.bar3d", "Axes:bar3d"),
            ("Axes.quiver3d", "Axes:quiver3d"),
            ("Axes.contour3d", "Axes:contour3d"),
            ("Axes.voxels", "Axes:voxels"),
        ),
    ),
    "formatting": (
        "Axes and figure formatting, ticks, spines, and rc settings",
        (
            ("Axes.format", "Axes:format"),
            ("Figure.format", "Figure:format"),
            ("Axes.tick_params", "Axes:tick_params"),
            ("Axes.set_xlabel", "Axes:set_xlabel"),
            ("Axes.set_ylabel", "Axes:set_ylabel"),
            ("Axes.set_title", "Axes:set_title"),
            ("Axes.set_xlim", "Axes:set_xlim"),
            ("Axes.set_ylim", "Axes:set_ylim"),
        ),
    ),
    "guides": (
        "Legends, colorbars, marginal panels, insets, and secondary axes",
        (
            ("Axes.legend", "Axes:legend"),
            ("Figure.legend", "Figure:legend"),
            ("Axes.colorbar", "Axes:colorbar"),
            ("Figure.colorbar", "Figure:colorbar"),
            ("Axes.panel", "Axes:panel"),
            ("Axes.panel_axes", "Axes:panel_axes"),
            ("Axes.inset_axes", "Axes:inset_axes"),
            ("Axes.secondary_xaxis", "Axes:secondary_xaxis"),
            ("Axes.secondary_yaxis", "Axes:secondary_yaxis"),
        ),
    ),
    "colormaps": (
        "Colormaps, color cycles, and normalization objects",
        (
            ("plt.available_colormaps", "top:available_colormaps"),
            ("plt.available_cycles", "top:available_cycles"),
            ("plt.Colormap", "top:Colormap"),
            ("plt.ContinuousColormap", "top:ContinuousColormap"),
            ("plt.DiscreteColormap", "top:DiscreteColormap"),
            ("plt.Cycle", "top:Cycle"),
            ("plt.Normalize", "top:Normalize"),
            ("plt.LogNorm", "top:LogNorm"),
            ("plt.TwoSlopeNorm", "top:TwoSlopeNorm"),
            ("plt.BoundaryNorm", "top:BoundaryNorm"),
        ),
    ),
    "themes": (
        "Built-in themes and publication journal presets",
        (
            ("plt.available_themes", "top:available_themes"),
            ("plt.available_journals", "top:available_journals"),
            ("Figure.apply_journal", "Figure:apply_journal"),
        ),
    ),
    "backends": (
        "Rendering backends and text modes (mathtext, typst, plain)",
        (
            ("plt.available_backends", "top:available_backends"),
            ("plt.list_backends", "top:list_backends"),
            ("Figure.to_png", "Figure:to_png"),
            ("Figure.to_svg", "Figure:to_svg"),
            ("Figure.to_pdf", "Figure:to_pdf"),
            ("Figure.to_embed_html", "Figure:to_embed_html"),
            ("Figure.to_typst", "Figure:to_typst"),
            ("plt.enable_quarto", "top:enable_quarto"),
            ("plt.quarto_embed", "top:quarto_embed"),
        ),
    ),
    "animation": (
        "Native Rust APNG, GIF, MP4, and interactive HTML5 frame-scrubber animations",
        (
            ("plt.Animation", "top:Animation"),
            ("plt.FuncAnimation", "top:FuncAnimation"),
            ("plt.ArtistAnimation", "top:ArtistAnimation"),
            ("plt.animation_runtime_js", "top:animation_runtime_js"),
            ("plt.animation_script_tag", "top:animation_script_tag"),
            ("plt.save_animation", "top:save_animation"),
            ("plt.save_gif", "top:save_gif"),
        ),
    ),
    "accessibility": (
        "Color Vision Deficiency (CVD) simulation, WCAG contrast, and publication linting",
        (
            ("Figure.check", "Figure:check"),
            ("Figure.simulate_cvd", "Figure:simulate_cvd"),
            ("Figure.cvd_preview", "Figure:cvd_preview"),
            ("plt.simulate_cvd", "top:simulate_cvd"),
            ("plt.wcag_contrast", "top:wcag_contrast"),
            ("plt.check_palette", "top:check_palette"),
        ),
    ),
}

_SPECIAL_TOPICS: dict[str, str] = {
    "bio": "Biosciences & clinical plotting helpers (plotato.bio)",
    "chem": "Chemistry & spectroscopy helpers (plotato.chem)",
    "sci_proj": "Scientific projections: stereonet, Smith, Skew-T, IPF (plotato.sci_proj)",
    "rc": "Global style and runtime configuration keys (plt.rc)",
    "spec": "Declarative Rust FigureSpec JSON field inventory and minimal example",
}


# ---------------------------------------------------------------------------
# Strict argument validation helpers
# ---------------------------------------------------------------------------


def _require_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a boolean, got {type(val).__name__}")
    return val


def _require_str_or_none(val: Any, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise TypeError(f"{name} must be a string or None, got {type(val).__name__}")
    return val


def _require_dict_or_none(val: Any, name: str) -> dict[str, Any] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise TypeError(f"{name} must be a dict or None, got {type(val).__name__}")
    return val


def _safe_getattr(owner: Any, attr: str) -> tuple[Any, str | None]:
    try:
        return getattr(owner, attr), None
    except (AttributeError, ImportError, ModuleNotFoundError) as exc:
        return None, str(exc)


def _resolve_target(ref: str) -> tuple[Any, str | None]:
    owner, attr = ref.split(":", 1)
    if owner == "top":
        return _safe_getattr(plt, attr)
    if owner == "Figure":
        return _safe_getattr(Figure, attr)
    if owner == "Axes":
        return _safe_getattr(Axes, attr)
    mod, err = _safe_getattr(plt, owner)
    if mod is None:
        return None, err
    return _safe_getattr(mod, attr)


def _resolve_topic_entries(
    entries: tuple[tuple[str, str], ...],
) -> tuple[list[tuple[str, str, Any]], list[dict[str, str]]]:
    resolved: list[tuple[str, str, Any]] = []
    unavailable: list[dict[str, str]] = []
    for label, ref in entries:
        obj, err = _resolve_target(ref)
        if obj is not None:
            resolved.append((label, ref, obj))
        elif err is not None:
            unavailable.append({"symbol": label, "reason": err})
    return resolved, unavailable


def _compact_signature(obj: Any, *, drop_self: bool = False, max_len: int = 180) -> str:
    if isinstance(obj, property):
        if obj.fget is not None:
            try:
                ret = inspect.signature(obj.fget).return_annotation
                if ret is not inspect.Signature.empty:
                    return f"property -> {ret}"
            except (TypeError, ValueError):
                pass
        return "property"
    try:
        sig = inspect.signature(obj)
    except (TypeError, ValueError):
        return "(...)"
    params = list(sig.parameters.values())
    if drop_self and params and params[0].name in ("self", "cls"):
        sig = sig.replace(parameters=params[1:])
    rendered = str(sig)
    if len(rendered) > max_len:
        rendered = rendered[: max_len - 3].rstrip(", ") + "...)"
    return rendered


def _first_doc_line(obj: Any) -> str:
    doc = inspect.getdoc(obj) or ""
    for line in doc.splitlines():
        clean = line.strip()
        if clean:
            return clean[:180]
    return ""


def _describe_symbol(
    label: str,
    obj: Any,
    *,
    drop_self: bool,
    detail: Literal["compact", "full"],
) -> dict[str, Any]:
    max_len = 2000 if detail == "full" else 180
    entry: dict[str, Any] = {
        "symbol": label,
        "signature": _compact_signature(obj, drop_self=drop_self, max_len=max_len),
        "summary": _first_doc_line(obj),
    }
    if detail == "full":
        doc = inspect.getdoc(obj) or ""
        entry["doc"] = doc[:2400]
        try:
            sig = inspect.signature(obj)
            params_out: list[dict[str, Any]] = []
            for p in sig.parameters.values():
                if drop_self and p.name in ("self", "cls"):
                    continue
                p_info: dict[str, Any] = {
                    "name": p.name,
                    "kind": p.kind.name.lower(),
                }
                if p.annotation is not inspect.Parameter.empty:
                    p_info["type"] = str(p.annotation)
                if p.default is not inspect.Parameter.empty:
                    p_info["default"] = repr(p.default)[:120]
                params_out.append(p_info)
            entry["parameters"] = params_out
        except (TypeError, ValueError):
            pass
    return entry


def _build_spec_schema_doc() -> dict[str, Any]:
    sample_fig, sample_ax = plt.subplots(figsize=(4.0, 3.0))
    sample_ax.plot([0.0, 1.0, 2.0], [0.0, 1.0, 4.0], label="y = x^2")
    sample_ax.format(title="Sample", xlabel="Time ($t$)", ylabel="Value ($y$)")
    sample_spec = json.loads(sample_fig.to_json())
    return {
        "topic": "spec",
        "description": _SPECIAL_TOPICS["spec"],
        "kind": "field_inventory",
        "schema_version": int(sample_spec.get("schema_version", 1)),
        "top_level_keys": list(sample_spec.keys()),
        "axes_keys": list(sample_spec["axes"][0].keys())
        if sample_spec.get("axes")
        else [],
        "axes_config_keys": (
            list(sample_spec["axes"][0]["config"].keys())
            if sample_spec.get("axes")
            and isinstance(sample_spec["axes"][0].get("config"), dict)
            else []
        ),
        "notes": [
            "This endpoint returns a live field inventory and a working minimal FigureSpec example (not a JSON Schema validator).",
            "Pass a FigureSpec JSON string or dict to plotato_exec(spec=...) for direct Rust rendering without Python exec.",
            "Round-trip any Python-built Figure with fig.to_json() and Figure.from_json(json_str).",
            "Use plotato_inspect(spec) to validate layout bounds, overlaps, and canvas clipping.",
        ],
        "minimal_example": sample_spec,
    }


def _build_rc_schema(detail: Literal["compact", "full"], limit: int) -> dict[str, Any]:
    all_keys = sorted(plt.rc.keys())
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for key in all_keys:
        prefix = key.split(".", 1)[0]
        groups[prefix].append(key)
    out: dict[str, Any] = {
        "topic": "rc",
        "description": _SPECIAL_TOPICS["rc"],
        "total_keys": len(all_keys),
        "groups": {k: len(v) for k, v in sorted(groups.items())},
        "usage": 'with plt.rc.context({"font.size": 10, "text.mode": "mathtext"}): ...',
    }
    if detail == "full":
        sample_items = {}
        for key in all_keys[:limit]:
            val = plt.rc[key]
            sample_items[key] = (
                val
                if isinstance(val, (bool, int, float, str, type(None)))
                else repr(val)
            )
        out["keys"] = sample_items
    else:
        out["common_keys"] = {
            k: plt.rc[k]
            for k in (
                "figure.facecolor",
                "font.family",
                "font.size",
                "axes.grid",
                "axes.linewidth",
                "cycle",
                "cmap",
                "text.mode",
                "text.usetypst",
                "text.typst.preamble",
                "savefig.dpi",
            )
            if k in plt.rc
        }
    return out


def _build_submodule_schema(
    mod_name: str,
    detail: Literal["compact", "full"],
    limit: int,
) -> dict[str, Any]:
    mod, mod_err = _safe_getattr(plt, mod_name)
    if mod is None:
        return {
            "topic": mod_name,
            "description": _SPECIAL_TOPICS[mod_name],
            "available": False,
            "reason": mod_err or f"Submodule plotato.{mod_name} is unavailable.",
            "total_symbols": 0,
            "returned": 0,
            "symbols": [],
        }
    names = sorted(n for n in getattr(mod, "__all__", []) if not n.startswith("_"))
    resolved: list[tuple[str, Any]] = []
    unavailable: list[dict[str, str]] = []
    for name in names:
        obj, err = _safe_getattr(mod, name)
        if obj is not None:
            resolved.append((name, obj))
        elif err is not None:
            unavailable.append({"symbol": f"plotato.{mod_name}.{name}", "reason": err})
    items = [
        _describe_symbol(
            f"plotato.{mod_name}.{name}",
            obj,
            drop_self=False,
            detail=detail,
        )
        for name, obj in resolved[:limit]
    ]
    out: dict[str, Any] = {
        "topic": mod_name,
        "description": _SPECIAL_TOPICS[mod_name],
        "total_symbols": len(resolved),
        "returned": len(items),
        "symbols": items,
    }
    if unavailable:
        out["unavailable_symbols"] = unavailable
    return out


def _resolve_exact_symbol(name: str) -> tuple[str, Any, bool] | None:
    cleaned = name.strip()
    if not cleaned:
        return None

    explicit_top = False
    if cleaned.startswith("plotato."):
        cleaned = cleaned[len("plotato.") :]
        explicit_top = True
    elif cleaned.startswith("plt."):
        cleaned = cleaned[len("plt.") :]
        explicit_top = True

    if "." in cleaned:
        owner, attr = cleaned.split(".", 1)
        if not attr or attr.startswith("_"):
            return None
        if owner == "Figure":
            obj, _ = _safe_getattr(Figure, attr)
            return (f"Figure.{attr}", obj, True) if obj is not None else None
        if owner == "Axes":
            obj, _ = _safe_getattr(Axes, attr)
            return (f"Axes.{attr}", obj, True) if obj is not None else None
        if owner in ("bio", "chem", "sci_proj"):
            mod, _ = _safe_getattr(plt, owner)
            if mod is None:
                return None
            obj, _ = _safe_getattr(mod, attr)
            return (f"plotato.{owner}.{attr}", obj, False) if obj is not None else None
        return None

    if cleaned.startswith("_"):
        return None

    # Explicit `plt.<name>` or `plotato.<name>` MUST resolve only on the top-level module.
    if explicit_top:
        obj, _ = _safe_getattr(plt, cleaned)
        return (f"plt.{cleaned}", obj, False) if obj is not None else None

    # Bare name lookup: prioritize top-level constructors for `subplots` and `figure`.
    if cleaned in _BARE_TOP_LEVEL_PRIORITY:
        obj, _ = _safe_getattr(plt, cleaned)
        if obj is not None:
            return (f"plt.{cleaned}", obj, False)

    obj, _ = _safe_getattr(Axes, cleaned)
    if obj is not None:
        return (f"Axes.{cleaned}", obj, True)
    obj, _ = _safe_getattr(Figure, cleaned)
    if obj is not None:
        return (f"Figure.{cleaned}", obj, True)
    obj, _ = _safe_getattr(plt, cleaned)
    if obj is not None:
        return (f"plt.{cleaned}", obj, False)
    return None


def _search_symbols(
    query: str,
    *,
    detail: Literal["compact", "full"],
    limit: int,
) -> dict[str, Any]:
    needle = query.strip().lower()
    if not needle:
        return plotato_schema(detail=detail, limit=limit)

    candidates: list[tuple[int, str, Any, bool]] = []
    seen: set[str] = set()

    def _add(label: str, obj: Any, drop_self: bool) -> None:
        if label in seen or obj is None:
            return
        short = label.split(".")[-1].lower()
        full_l = label.lower()
        doc_l = _first_doc_line(obj).lower()
        if short == needle or full_l == needle:
            score = 0
        elif short.startswith(needle):
            score = 1
        elif needle in full_l:
            score = 2
        elif needle in doc_l:
            score = 3
        else:
            return
        seen.add(label)
        candidates.append((score, label, obj, drop_self))

    for name in sorted(getattr(plt, "__all__", [])):
        if not name.startswith("_"):
            obj, _ = _safe_getattr(plt, name)
            _add(f"plt.{name}", obj, False)
    for name in sorted(dir(Figure)):
        if not name.startswith("_"):
            val, _ = _safe_getattr(Figure, name)
            if callable(val):
                _add(f"Figure.{name}", val, True)
    for name in sorted(dir(Axes)):
        if not name.startswith("_"):
            val, _ = _safe_getattr(Axes, name)
            if callable(val):
                _add(f"Axes.{name}", val, True)
    for mod_name in ("bio", "chem", "sci_proj"):
        mod, _ = _safe_getattr(plt, mod_name)
        if mod is not None:
            for name in sorted(getattr(mod, "__all__", [])):
                if not name.startswith("_"):
                    obj, _ = _safe_getattr(mod, name)
                    _add(f"plotato.{mod_name}.{name}", obj, False)

    candidates.sort(key=lambda item: (item[0], item[1]))
    matches = [
        _describe_symbol(label, obj, drop_self=drop_self, detail=detail)
        for _, label, obj, drop_self in candidates[:limit]
    ]

    rc_matches = [k for k in sorted(plt.rc.keys()) if needle in k.lower()][:10]
    cmap_matches = [c for c in plt.available_colormaps() if needle in c.lower()][:10]
    proj_matches = [p for p in plt.available_geo_projections() if needle in p.lower()][
        :10
    ]

    result: dict[str, Any] = {
        "query": query,
        "total_matches": len(candidates),
        "returned": len(matches),
        "matches": matches,
    }
    if rc_matches:
        result["rc_matches"] = rc_matches
    if cmap_matches:
        result["colormap_matches"] = cmap_matches
    if proj_matches:
        result["geo_projection_matches"] = proj_matches
    return result


def plotato_schema(
    topic: str | None = None,
    *,
    query: str | None = None,
    detail: Literal["compact", "full"] = "compact",
    limit: int = 25,
) -> dict[str, Any]:
    """Return compact, live-introspected Plotato API schemas on demand.

    Parameters
    ----------
    topic : str, optional
        Category name (e.g. ``"1d"``, ``"2d"``, ``"stats"``, ``"geo"``,
        ``"figure"``, ``"axes"``, ``"bio"``, ``"chem"``, ``"sci_proj"``,
        ``"rc"``, ``"spec"``) or exact symbol (e.g. ``"Axes.plot"``,
        ``"plt.subplots"``). Omit to list all available topics and quickstart info.
    query : str, optional
        Case-insensitive keyword search across public Plotato symbols, ``rc``
        keys, colormaps, and geo projections.
    detail : {"compact", "full"}, default "compact"
        ``"compact"`` returns short signatures and 1-line summaries; ``"full"``
        includes parsed parameter lists and extended docstrings.
    limit : int, default 25
        Maximum number of symbols to return (clamped to ``1..100``).

    Returns
    -------
    dict of str to Any
        Compact JSON-serializable schema dictionary containing topic summaries,
        matching symbols, signatures, and optional ``rc``/colormap/projection hints.

    Examples
    --------
    >>> from plotato.codemode import plotato_schema
    >>> catalog = plotato_schema()
    >>> assert catalog["package"] == "plotato" and len(catalog["topics"]) > 0
    """
    topic_str = _require_str_or_none(topic, "topic")
    query_str = _require_str_or_none(query, "query")
    if not isinstance(detail, str) or detail not in ("compact", "full"):
        raise ValueError(f"detail must be 'compact' or 'full', got {detail!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    eff_limit = min(limit, 100)

    if query_str is not None and (
        topic_str is None or topic_str.strip().lower() == "search"
    ):
        return _search_symbols(query_str, detail=detail, limit=eff_limit)

    if topic_str is None:
        topics_summary: list[dict[str, Any]] = []
        for k, (desc, entries) in _TOPIC_SPECS.items():
            resolved, _ = _resolve_topic_entries(entries)
            topics_summary.append(
                {"topic": k, "description": desc, "count": len(resolved)}
            )
        for k, desc in _SPECIAL_TOPICS.items():
            topics_summary.append({"topic": k, "description": desc})
        return {
            "package": "plotato",
            "version": plt.version(),
            "topics": topics_summary,
            "backends": list(plt.available_backends()),
            "text_modes": ["mathtext", "typst", "plain"],
            "journals": list(plt.available_journals()),
            "themes_count": len(plt.available_themes()),
            "colormaps_count": len(plt.available_colormaps()),
            "quickstart": (
                "fig, ax = plt.subplots(figsize=(5, 3.2))\n"
                "x = np.linspace(0, 2 * np.pi, 200)\n"
                'ax.plot(x, np.sin(x), label="sin")\n'
                'ax.format(xlabel="Phase ($x$)", ylabel="Amplitude ($y$)", title="Wave")\n'
                "ax.legend()"
            ),
            "usage": {
                "topic_lookup": 'plotato_schema(topic="1d")',
                "symbol_lookup": 'plotato_schema(topic="Axes.pcolormesh", detail="full")',
                "search": 'plotato_schema(query="violin")',
                "spec_schema": 'plotato_schema(topic="spec")',
            },
        }

    key = topic_str.strip().lower()
    if key == "spec":
        return _build_spec_schema_doc()
    if key == "rc":
        return _build_rc_schema(detail, eff_limit)
    if key in ("bio", "chem", "sci_proj"):
        return _build_submodule_schema(key, detail, eff_limit)
    if key in _TOPIC_SPECS:
        desc, entries = _TOPIC_SPECS[key]
        resolved, unavailable = _resolve_topic_entries(entries)
        symbols = [
            _describe_symbol(
                label,
                obj,
                drop_self=ref.startswith(("Figure:", "Axes:")),
                detail=detail,
            )
            for label, ref, obj in resolved[:eff_limit]
        ]
        out: dict[str, Any] = {
            "topic": key,
            "description": desc,
            "total_symbols": len(resolved),
            "returned": len(symbols),
            "symbols": symbols,
        }
        if unavailable:
            out["available"] = len(resolved) > 0
            out["unavailable_symbols"] = unavailable
        if key == "colormaps":
            cmaps = list(plt.available_colormaps())
            out["colormaps_sample"] = cmaps[:30]
            out["colormaps_total"] = len(cmaps)
            out["cycles"] = list(plt.available_cycles())
        elif key == "themes":
            out["themes"] = list(plt.available_themes())
            out["journals"] = list(plt.available_journals())
        elif key == "backends":
            out["backends"] = list(plt.available_backends())
            out["text_modes"] = ["mathtext", "typst", "plain"]
        elif key == "geo":
            out["projections"] = list(plt.available_geo_projections())
            out["basemaps"] = list(plt.available_basemaps())
        return out

    exact = _resolve_exact_symbol(topic_str)
    if exact is not None:
        label, obj, drop_self = exact
        return {
            "topic": topic_str,
            "found": True,
            "symbol": _describe_symbol(label, obj, drop_self=drop_self, detail=detail),
        }

    # Unknown topic — return helpful search suggestions instead of throwing.
    suggestions = _search_symbols(topic_str, detail="compact", limit=min(eff_limit, 10))
    return {
        "topic": topic_str,
        "found": False,
        "available_topics": sorted([*_TOPIC_SPECS.keys(), *_SPECIAL_TOPICS.keys()]),
        "suggestions": suggestions.get("matches", []),
    }


def _validate_code_ast(code: str) -> None:
    """Static AST pre-check for restricted codemode (``allow_unsafe=False``)."""
    try:
        tree = ast.parse(code, filename="<plotato_codemode>", mode="exec")
    except SyntaxError as exc:
        raise SyntaxError(f"Syntax error in codemode snippet: {exc}") from exc

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                root = mod.split(".", 1)[0]
                if root not in SAFE_IMPORT_ROOTS or any(
                    mod == b or mod.startswith(b + ".") for b in BLOCKED_SUBMODULES
                ):
                    raise PermissionError(
                        f"Import of {mod!r} is blocked in restricted codemode."
                    )
        elif isinstance(node, ast.ImportFrom):
            if node.level != 0 or not node.module:
                raise PermissionError(
                    "Relative imports are blocked in restricted codemode."
                )
            mod = node.module
            root = mod.split(".", 1)[0]
            if root not in SAFE_IMPORT_ROOTS or any(
                mod == b or mod.startswith(b + ".") for b in BLOCKED_SUBMODULES
            ):
                raise PermissionError(
                    f"Import from {mod!r} is blocked in restricted codemode."
                )
            for alias in node.names:
                if alias.name == "*" or alias.name.startswith("_"):
                    raise PermissionError(
                        f"Importing {alias.name!r} from {mod!r} is blocked in restricted codemode."
                    )
                full = f"{mod}.{alias.name}"
                if any(
                    full == b or full.startswith(b + ".") for b in BLOCKED_SUBMODULES
                ):
                    raise PermissionError(
                        f"Import of {full!r} is blocked in restricted codemode."
                    )
        elif isinstance(node, ast.Name) and node.id in _BANNED_AST_NAMES:
            raise PermissionError(
                f"Reference to {node.id!r} is blocked in restricted codemode."
            )
        elif isinstance(node, ast.Attribute) and (
            node.attr.startswith("__") or node.attr in _BANNED_AST_ATTRS
        ):
            raise PermissionError(
                f"Attribute access {node.attr!r} is blocked in restricted codemode."
            )


def _rect_intersection_area(a: dict[str, Any], b: dict[str, Any]) -> float:
    ax0 = float(a.get("x", 0.0))
    ay0 = float(a.get("y", 0.0))
    ax1 = ax0 + max(0.0, float(a.get("width", 0.0)))
    ay1 = ay0 + max(0.0, float(a.get("height", 0.0)))
    bx0 = float(b.get("x", 0.0))
    by0 = float(b.get("y", 0.0))
    bx1 = bx0 + max(0.0, float(b.get("width", 0.0)))
    by1 = by0 + max(0.0, float(b.get("height", 0.0)))
    ix = min(ax1, bx1) - max(ax0, bx0)
    iy = min(ay1, by1) - max(ay0, by0)
    if ix <= 0.0 or iy <= 0.0:
        return 0.0
    return ix * iy


def _check_rect_in_canvas(
    rect: dict[str, Any],
    fig_w: float,
    fig_h: float,
    *,
    tol: float = 1.5,
) -> bool:
    x = float(rect.get("x", 0.0))
    y = float(rect.get("y", 0.0))
    w = float(rect.get("width", 0.0))
    h = float(rect.get("height", 0.0))
    return x >= -tol and y >= -tol and (x + w) <= fig_w + tol and (y + h) <= fig_h + tol


def _measure_text_pt(
    text: str,
    font_size_pt: float,
    *,
    bold: bool = False,
    italic: bool = False,
    font_family: str = "",
    text_mode: str = "mathtext",
) -> tuple[float, float]:
    if not text:
        return 0.0, font_size_pt
    try:
        from plotato._plotato import measure_text_size_pt

        w, h = measure_text_size_pt(
            text,
            float(font_size_pt),
            bool(bold),
            None,
            str(font_family),
            bool(italic),
            str(text_mode).lower(),
        )
        return float(w), float(h)
    except Exception:  # noqa: BLE001
        return len(text) * 0.55 * font_size_pt, font_size_pt * 1.2


def _positioned_text_rect(
    text_obj: dict[str, Any],
    *,
    font_family: str,
    text_mode: str,
) -> dict[str, float] | None:
    text = text_obj.get("text")
    if not isinstance(text, str) or not text.strip():
        return None
    x = float(text_obj.get("x", 0.0))
    y = float(text_obj.get("y", 0.0))
    fs = float(text_obj.get("font_size", 9.0))
    weight = str(text_obj.get("weight", "Normal"))
    align = str(text_obj.get("align", "Center"))
    rot_deg = float(text_obj.get("rotation_deg", 0.0) or 0.0)

    w, h = _measure_text_pt(
        text,
        fs,
        bold=(weight.lower() == "bold"),
        italic=False,
        font_family=font_family,
        text_mode=text_mode,
    )
    if align == "Left":
        x0, x1 = x, x + w
    elif align == "Right":
        x0, x1 = x - w, x
    else:
        x0, x1 = x - 0.5 * w, x + 0.5 * w
    y0, y1 = y - 0.5 * h, y + 0.5 * h

    if abs(rot_deg) > 1e-3:
        rad = math.radians(rot_deg)
        c, s = math.cos(rad), math.sin(rad)
        corners = ((x0, y0), (x1, y0), (x1, y1), (x0, y1))
        xs: list[float] = []
        ys: list[float] = []
        for cx, cy in corners:
            dx, dy = cx - x, cy - y
            xs.append(x + dx * c - dy * s)
            ys.append(y + dx * s + dy * c)
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)

    return {"x": x0, "y": y0, "width": max(0.0, x1 - x0), "height": max(0.0, y1 - y0)}


def _map_axis_value_to_frac(
    val: float,
    lo: float,
    hi: float,
    scale_spec: Any,
    *,
    invert: bool = False,
) -> float | None:
    if not (math.isfinite(val) and math.isfinite(lo) and math.isfinite(hi)):
        return None
    if lo == hi:
        return None

    frac: float | None = None
    if isinstance(scale_spec, dict) and "Log" in scale_spec:
        if val > 0.0 and lo > 0.0 and hi > 0.0:
            llo = math.log(lo)
            lhi = math.log(hi)
            if lhi != llo:
                frac = (math.log(val) - llo) / (lhi - llo)
    elif isinstance(scale_spec, dict) and "Logit" in scale_spec:
        if 0.0 < val < 1.0 and 0.0 < lo < 1.0 and 0.0 < hi < 1.0:

            def _logit(v: float) -> float:
                return math.log(v / (1.0 - v))

            llo, lhi = _logit(lo), _logit(hi)
            if lhi != llo:
                frac = (_logit(val) - llo) / (lhi - llo)
    elif scale_spec == "Logit":
        if 0.0 < val < 1.0 and 0.0 < lo < 1.0 and 0.0 < hi < 1.0:
            llo = math.log(lo / (1.0 - lo))
            lhi = math.log(hi / (1.0 - hi))
            if lhi != llo:
                frac = (math.log(val / (1.0 - val)) - llo) / (lhi - llo)
    elif isinstance(scale_spec, dict) and "Symlog" in scale_spec:
        cfg = scale_spec["Symlog"]
        lt = float(cfg.get("linthresh", 1.0)) if isinstance(cfg, dict) else 1.0
        ls = float(cfg.get("linscale", 1.0)) if isinstance(cfg, dict) else 1.0
        base = float(cfg.get("base", 10.0)) if isinstance(cfg, dict) else 10.0
        if lt > 0.0 and ls > 0.0 and base > 1.0:
            ln_base = math.log(base)

            def _symlog(v: float) -> float:
                av = abs(v)
                if av <= lt:
                    return (v / lt) * ls
                return math.copysign(ls + math.log(av / lt) / ln_base, v)

            slo, shi = _symlog(lo), _symlog(hi)
            if shi != slo:
                frac = (_symlog(val) - slo) / (shi - slo)

    if frac is None:
        frac = (val - lo) / (hi - lo)
    if invert:
        frac = 1.0 - frac
    return frac


def _projection_name(proj: Any) -> str:
    if isinstance(proj, str):
        return proj
    if isinstance(proj, dict) and proj:
        return next(iter(proj.keys()))
    return "Cartesian2D"


def _series_kind(series: Any) -> str:
    if isinstance(series, dict) and series:
        return next(iter(series.keys()))
    return str(type(series).__name__)


def _inspect_from_docs(
    spec_doc: dict[str, Any],
    layout_doc: dict[str, Any],
    *,
    check_overlaps: bool = True,
    render_dpi: float | None = None,
) -> dict[str, Any]:
    fig_w = float(layout_doc.get("figure_width_pt", 0.0))
    fig_h = float(layout_doc.get("figure_height_pt", 0.0))
    spec_dpi = float(layout_doc.get("dpi", spec_doc.get("dpi", 150.0)))
    raw_size_in = spec_doc.get("size_in")
    size_in = (
        list(raw_size_in)
        if isinstance(raw_size_in, list)
        else [round(fig_w / 72.0, 3), round(fig_h / 72.0, 3)]
    )
    theme_raw = spec_doc.get("theme", "ultraplot")
    theme_name = (
        theme_raw.get("name", "custom")
        if isinstance(theme_raw, dict)
        else str(theme_raw)
    )
    text_mode_raw = str(spec_doc.get("text_mode", "MathText"))
    text_mode_norm = text_mode_raw.lower()
    theme_layout = layout_doc.get("theme") or {}
    font_families = theme_layout.get("font_families") or []
    font_stack = (
        ", ".join(str(f) for f in font_families)
        if isinstance(font_families, list)
        else ""
    )

    suptitle_obj = layout_doc.get("suptitle")
    suptitle_text = suptitle_obj.get("text") if isinstance(suptitle_obj, dict) else None

    spec_axes = spec_doc.get("axes") or []
    layout_axes = layout_doc.get("axes") or []
    legends = layout_doc.get("legends") or []
    colorbars = layout_doc.get("colorbars") or []

    warnings: list[dict[str, Any]] = []
    axes_summaries: list[dict[str, Any]] = []

    if not layout_axes:
        warnings.append(
            {
                "code": "empty_figure",
                "severity": "warning",
                "message": "Figure contains no axes.",
            }
        )

    if (
        check_overlaps
        and fig_w > 0.0
        and fig_h > 0.0
        and isinstance(suptitle_obj, dict)
    ):
        sup_rect = _positioned_text_rect(
            suptitle_obj, font_family=font_stack, text_mode=text_mode_norm
        )
        if sup_rect and not _check_rect_in_canvas(sup_rect, fig_w, fig_h, tol=1.5):
            warnings.append(
                {
                    "code": "canvas_overflow",
                    "severity": "warning",
                    "element": "suptitle",
                    "message": "Figure suptitle extends outside figure canvas.",
                }
            )

    for idx, al in enumerate(layout_axes):
        ax_id = int(al.get("axes_id", idx))
        ax_spec = spec_axes[idx] if idx < len(spec_axes) else {}
        cfg = ax_spec.get("config") or {}
        proj_raw = ax_spec.get("projection", "Cartesian2D")
        proj_name = _projection_name(proj_raw)
        series_list = ax_spec.get("series") or []
        patches_list = ax_spec.get("patches") or []
        ann_list = ax_spec.get("annotations") or []
        plot_box = al.get("plot_box") or {}
        outer_box = al.get("outer_box") or {}
        x_bounds = al.get("x_bounds")
        y_bounds = al.get("y_bounds")
        z_bounds = al.get("z_bounds")
        x_major = (al.get("x_ticks") or {}).get("major") or []
        y_major = (al.get("y_ticks") or {}).get("major") or []

        title_obj = al.get("title")
        xlabel_obj = al.get("xlabel")
        ylabel_obj = al.get("ylabel")
        title_text = title_obj.get("text") if isinstance(title_obj, dict) else None
        xlabel_text = xlabel_obj.get("text") if isinstance(xlabel_obj, dict) else None
        ylabel_text = ylabel_obj.get("text") if isinstance(ylabel_obj, dict) else None

        axes_summaries.append(
            {
                "axes_id": ax_id,
                "projection": proj_name,
                "plot_box_pt": {
                    "x": round(float(plot_box.get("x", 0.0)), 2),
                    "y": round(float(plot_box.get("y", 0.0)), 2),
                    "width": round(float(plot_box.get("width", 0.0)), 2),
                    "height": round(float(plot_box.get("height", 0.0)), 2),
                },
                "x_bounds": list(x_bounds) if isinstance(x_bounds, list) else x_bounds,
                "y_bounds": list(y_bounds) if isinstance(y_bounds, list) else y_bounds,
                "z_bounds": list(z_bounds) if isinstance(z_bounds, list) else z_bounds,
                "title": title_text,
                "xlabel": xlabel_text,
                "ylabel": ylabel_text,
                "series_count": len(series_list),
                "series_kinds": [_series_kind(s) for s in series_list],
                "patch_count": len(patches_list),
                "annotation_count": len(ann_list),
                "x_tick_count": len(x_major),
                "y_tick_count": len(y_major),
                "has_twin_x": al.get("twin_x") is not None,
                "has_twin_y": al.get("twin_y") is not None,
                "inset_count": len(al.get("insets") or []),
            }
        )

        pw = float(plot_box.get("width", 0.0))
        ph = float(plot_box.get("height", 0.0))
        if pw <= 0.0 or ph <= 0.0:
            warnings.append(
                {
                    "code": "collapsed_plot_box",
                    "severity": "error",
                    "axes_id": ax_id,
                    "message": f"Axes {ax_id} plot box collapsed to {pw:.1f}x{ph:.1f} pt.",
                }
            )
        elif pw < 24.0 or ph < 24.0:
            warnings.append(
                {
                    "code": "tiny_plot_box",
                    "severity": "warning",
                    "axes_id": ax_id,
                    "message": (
                        f"Axes {ax_id} plot box is very small ({pw:.1f}x{ph:.1f} pt); "
                        "consider increasing figsize or reducing margins."
                    ),
                }
            )

        has_twins = al.get("twin_x") is not None or al.get("twin_y") is not None
        is_geo_like = proj_name in ("Geo", "Globe3D", "Polar", "Taylor")
        if (
            len(series_list) == 0
            and len(patches_list) == 0
            and len(ann_list) == 0
            and not has_twins
            and not is_geo_like
        ):
            warnings.append(
                {
                    "code": "empty_axes",
                    "severity": "warning",
                    "axes_id": ax_id,
                    "message": f"Axes {ax_id} has no series, patches, or annotations.",
                }
            )

        for axis_name, bnd in (("x", x_bounds), ("y", y_bounds), ("z", z_bounds)):
            if isinstance(bnd, list) and len(bnd) == 2:
                lo, hi = bnd[0], bnd[1]
                if (
                    lo is None
                    or hi is None
                    or not (
                        isinstance(lo, (int, float))
                        and isinstance(hi, (int, float))
                        and math.isfinite(lo)
                        and math.isfinite(hi)
                    )
                ):
                    warnings.append(
                        {
                            "code": "nonfinite_bounds",
                            "severity": "error",
                            "axes_id": ax_id,
                            "message": f"Axes {ax_id} has non-finite {axis_name}_bounds: {bnd!r}.",
                        }
                    )
                elif lo == hi and len(series_list) > 0:
                    warnings.append(
                        {
                            "code": "degenerate_bounds",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "message": f"Axes {ax_id} has degenerate {axis_name}_bounds [{lo}, {hi}].",
                        }
                    )

        if check_overlaps:
            if fig_w > 0.0 and fig_h > 0.0:
                if plot_box and not _check_rect_in_canvas(plot_box, fig_w, fig_h):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "element": "plot_box",
                            "message": f"Axes {ax_id} plot box extends outside figure canvas.",
                        }
                    )
                if outer_box and not _check_rect_in_canvas(
                    outer_box, fig_w, fig_h, tol=2.5
                ):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "element": "outer_box",
                            "message": f"Axes {ax_id} outer bounds extend outside figure canvas.",
                        }
                    )
                for elem_name, txt_obj in (
                    ("title", title_obj),
                    ("xlabel", xlabel_obj),
                    ("ylabel", ylabel_obj),
                ):
                    if isinstance(txt_obj, dict):
                        t_rect = _positioned_text_rect(
                            txt_obj,
                            font_family=font_stack,
                            text_mode=text_mode_norm,
                        )
                        if t_rect and not _check_rect_in_canvas(
                            t_rect, fig_w, fig_h, tol=1.5
                        ):
                            warnings.append(
                                {
                                    "code": "canvas_overflow",
                                    "severity": "warning",
                                    "axes_id": ax_id,
                                    "element": elem_name,
                                    "message": f"Axes {ax_id} {elem_name} extends outside figure canvas.",
                                }
                            )

            # Position- and glyph-width-aware horizontal x-tick crowding check
            show_x = bool(al.get("show_x_ticklabels", True))
            rot_x = abs(float(al.get("tick_rotation_x", 0.0) or 0.0))
            if (
                show_x
                and len(x_major) >= 2
                and rot_x < 15.0
                and pw > 0.0
                and isinstance(x_bounds, list)
                and len(x_bounds) == 2
                and isinstance(x_bounds[0], (int, float))
                and isinstance(x_bounds[1], (int, float))
            ):
                tick_fs = float(
                    al.get("tick_label_size_x")
                    or theme_layout.get("tick_label_size", 8.6)
                )
                tick_weight = str(al.get("tick_label_weight_x") or "Normal")
                xscale = cfg.get("xscale", "Linear")
                invert_x = bool(cfg.get("invert_x", False))
                pb_x = float(plot_box.get("x", 0.0))
                positioned_ticks: list[tuple[float, float, str]] = []
                for t in x_major:
                    if not isinstance(t, dict):
                        continue
                    t_val = t.get("value")
                    t_lbl = str(t.get("label", ""))
                    if not isinstance(t_val, (int, float)) or not t_lbl.strip():
                        continue
                    frac = _map_axis_value_to_frac(
                        float(t_val),
                        float(x_bounds[0]),
                        float(x_bounds[1]),
                        xscale,
                        invert=invert_x,
                    )
                    if frac is None:
                        continue
                    w_pt, _ = _measure_text_pt(
                        t_lbl,
                        tick_fs,
                        bold=(tick_weight.lower() == "bold"),
                        font_family=font_stack,
                        text_mode=text_mode_norm,
                    )
                    positioned_ticks.append((pb_x + frac * pw, w_pt, t_lbl))

                positioned_ticks.sort(key=lambda item: item[0])
                colliding_pairs = 0
                for i in range(len(positioned_ticks) - 1):
                    px_a, w_a, _ = positioned_ticks[i]
                    px_b, w_b, _ = positioned_ticks[i + 1]
                    if (px_a + 0.5 * w_a) > (px_b - 0.5 * w_b) - 0.5:
                        colliding_pairs += 1
                if colliding_pairs > 0:
                    warnings.append(
                        {
                            "code": "crowded_x_ticks",
                            "severity": "warning",
                            "axes_id": ax_id,
                            "colliding_pairs": colliding_pairs,
                            "message": (
                                f"Axes {ax_id} has {colliding_pairs} overlapping adjacent "
                                "x-tick label pair(s); consider fewer ticks or xrotation."
                            ),
                        }
                    )

    if check_overlaps:
        # Pairwise top-level axes plot_box overlap check
        for i in range(len(layout_axes)):
            pb_i = layout_axes[i].get("plot_box") or {}
            for j in range(i + 1, len(layout_axes)):
                pb_j = layout_axes[j].get("plot_box") or {}
                area = _rect_intersection_area(pb_i, pb_j)
                if area > 4.0:
                    warnings.append(
                        {
                            "code": "axes_overlap",
                            "severity": "warning",
                            "axes_ids": [
                                int(layout_axes[i].get("axes_id", i)),
                                int(layout_axes[j].get("axes_id", j)),
                            ],
                            "overlap_area_pt2": round(area, 1),
                            "message": (
                                f"Axes {i} and {j} plot boxes overlap ({area:.1f} pt^2)."
                            ),
                        }
                    )

        # Guide canvas overflow and pairwise legend/colorbar overlaps
        guide_rects: list[tuple[str, dict[str, Any]]] = []
        for idx, leg in enumerate(legends):
            rect = leg.get("box_rect")
            if isinstance(rect, dict):
                guide_rects.append((f"legend[{idx}]", rect))
                overflow = (
                    fig_w > 0.0
                    and fig_h > 0.0
                    and not _check_rect_in_canvas(rect, fig_w, fig_h, tol=2.0)
                )
                if not overflow and fig_w > 0.0:
                    leg_fs = float(
                        leg.get("fontsize") or theme_layout.get("legend_fontsize", 8.6)
                    )
                    for item in leg.get("items") or []:
                        lbl = (item.get("entry") or {}).get("label", "")
                        lx = item.get("label_x")
                        if (
                            isinstance(lbl, str)
                            and lbl
                            and isinstance(lx, (int, float))
                        ):
                            lw_pt, _ = _measure_text_pt(
                                lbl,
                                leg_fs,
                                font_family=font_stack,
                                text_mode=text_mode_norm,
                            )
                            if float(lx) < -1.5 or float(lx) + lw_pt > fig_w + 1.5:
                                overflow = True
                                break
                if overflow:
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "element": f"legend[{idx}]",
                            "message": f"Legend {idx} extends outside figure canvas.",
                        }
                    )
        for idx, cb in enumerate(colorbars):
            rect = cb.get("frame_rect") or cb.get("bar_rect")
            if isinstance(rect, dict):
                guide_rects.append((f"colorbar[{idx}]", rect))
                if (
                    fig_w > 0.0
                    and fig_h > 0.0
                    and not _check_rect_in_canvas(rect, fig_w, fig_h, tol=2.0)
                ):
                    warnings.append(
                        {
                            "code": "canvas_overflow",
                            "severity": "warning",
                            "element": f"colorbar[{idx}]",
                            "message": f"Colorbar {idx} extends outside figure canvas.",
                        }
                    )
        for i in range(len(guide_rects)):
            name_i, r_i = guide_rects[i]
            for j in range(i + 1, len(guide_rects)):
                name_j, r_j = guide_rects[j]
                area = _rect_intersection_area(r_i, r_j)
                if area > 4.0:
                    warnings.append(
                        {
                            "code": "guide_overlap",
                            "severity": "warning",
                            "elements": [name_i, name_j],
                            "overlap_area_pt2": round(area, 1),
                            "message": f"{name_i} and {name_j} overlap ({area:.1f} pt^2).",
                        }
                    )

    error_count = sum(1 for w in warnings if w.get("severity") == "error")
    warn_count = sum(1 for w in warnings if w.get("severity") == "warning")
    status = "errors" if error_count else ("warnings" if warn_count else "ok")

    total_series = sum(a["series_count"] for a in axes_summaries)
    titles = [a["title"] for a in axes_summaries if a["title"]]
    title_note = f", titled {', '.join(repr(t) for t in titles[:3])}" if titles else ""
    dpi_desc = (
        f"spec {spec_dpi:.0f} DPI, rendered {render_dpi:.0f} DPI"
        if render_dpi is not None and abs(render_dpi - spec_dpi) > 1e-3
        else f"{spec_dpi:.0f} DPI"
    )
    summary = (
        f"Figure ({size_in[0]:.2f}x{size_in[1]:.2f} in at {dpi_desc}, theme={theme_name}) "
        f"with {len(axes_summaries)} axes and {total_series} series{title_note}. "
        f"Layout check: {status} ({error_count} errors, {warn_count} warnings)."
    )

    figure_info: dict[str, Any] = {
        "schema_version": int(spec_doc.get("schema_version", 1)),
        "size_in": size_in,
        "size_pt": [round(fig_w, 2), round(fig_h, 2)],
        "dpi": spec_dpi,
        "spec_dpi": spec_dpi,
        "theme": theme_name,
        "text_mode": text_mode_raw,
        "axes_count": len(axes_summaries),
        "legend_count": len(legends),
        "colorbar_count": len(colorbars),
        "suptitle": suptitle_text,
    }
    if render_dpi is not None:
        figure_info["render_dpi"] = render_dpi

    return {
        "ok": error_count == 0,
        "status": status,
        "figure": figure_info,
        "axes": axes_summaries,
        "warnings": warnings,
        "summary": summary,
    }


def plotato_inspect(
    target: Figure | str | dict[str, Any],
    *,
    check_overlaps: bool = True,
    cvd: bool = False,
    journal: str | None = None,
) -> dict[str, Any]:
    """Inspect a Plotato ``Figure`` or ``FigureSpec`` JSON via the Rust layout solver.

    Parameters
    ----------
    target : Figure, str, or dict
        A live :class:`plotato.Figure`, a ``FigureSpec`` JSON string, or a
        parsed ``FigureSpec`` dict. (Cached ``figure_id`` strings are resolved
        through :class:`CodeModeServer` / MCP ``plotato_inspect``.)
    check_overlaps : bool, default True
        When True, checks canvas clipping, axes/guide overlaps, and x-tick crowding.
    cvd : bool, default False
        When True, runs the pure-Rust publication & CVD accessibility linter
        (:meth:`Figure.check`) and attaches the structured ``check`` report.
    journal : str, optional
        Optional target journal name (e.g. ``"nature"``, ``"science"``, ``"pnas"``,
        ``"cell"``, ``"ieee"``, ``"aps"``, ``"elsevier"``, ``"agu"``) for width
        and minimum font size validation via :meth:`Figure.check`.

    Returns
    -------
    dict of str to Any
        Structured layout inspection report containing ``ok``, ``status``, ``figure``,
        ``axes``, ``warnings``, ``summary``, and optional ``check`` QA details.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.codemode import plotato_inspect
    >>> x = np.linspace(0.0, 6.0, 40)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x))
    >>> info = plotato_inspect(fig)
    >>> assert info["figure"]["axes_count"] == 1
    """
    chk = _require_bool(check_overlaps, "check_overlaps")
    cvd_flag = _require_bool(cvd, "cvd")
    journal_name = _require_str_or_none(journal, "journal")
    if isinstance(target, Figure):
        snap = target._snapshot_flushed_handle()
        spec_doc = json.loads(snap.to_json())
        layout_doc = json.loads(snap.layout_json())
        out = _inspect_from_docs(spec_doc, layout_doc, check_overlaps=chk)
        if cvd_flag or journal_name is not None:
            from .cvd import CheckReport

            report = CheckReport.from_json(
                snap.check_json(journal=journal_name, cvd=cvd_flag)
            )
            out["check"] = report.to_dict()
            if not report.ok:
                out["ok"] = False
                out["status"] = "errors"
            elif report.warning_count > 0 and out["status"] == "ok":
                out["status"] = "warnings"
            out["summary"] = (
                f"{out['summary']} Publication check: score={report.score}/100 "
                f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
            )
        return out
    elif isinstance(target, dict):
        spec_str = json.dumps(target, separators=(",", ":"))
        if len(spec_str.encode("utf-8")) > _MAX_SPEC_BYTES:
            raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")
        fig = Figure.from_json(spec_str)
        spec_doc = json.loads(fig.to_json())
    elif isinstance(target, str):
        if len(target.encode("utf-8")) > _MAX_SPEC_BYTES:
            raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")
        spec_doc = json.loads(target)
        if not isinstance(spec_doc, dict):
            raise TypeError("FigureSpec JSON must decode to a JSON object.")
        fig = Figure.from_json(target)
        spec_doc = json.loads(fig.to_json())
    else:
        raise TypeError(
            f"target must be a Figure, JSON str, or dict, got {type(target).__name__}"
        )

    layout_doc = json.loads(fig.layout_json())
    out = _inspect_from_docs(spec_doc, layout_doc, check_overlaps=chk)
    if cvd_flag or journal_name is not None:
        report = fig.check(journal=journal_name, cvd=cvd_flag)
        out["check"] = report.to_dict()
        if not report.ok:
            out["ok"] = False
            out["status"] = "errors"
        elif report.warning_count > 0 and out["status"] == "ok":
            out["status"] = "warnings"
        out["summary"] = (
            f"{out['summary']} Publication check: score={report.score}/100 "
            f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
        )
    return out


def _png_dimensions(png_bytes: bytes) -> tuple[int | None, int | None]:
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return None, None


def _validate_output_path(
    output_path: str | os.PathLike[str],
    *,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> Path:
    if not allow_file_write:
        raise PermissionError("File output is disabled by server configuration.")
    raw_str = os.fspath(output_path)
    if not isinstance(raw_str, str) or not raw_str.strip():
        raise ValueError("output_path must be a non-empty file path.")
    if raw_str.endswith("/") or (os.sep != "/" and raw_str.endswith(os.sep)):
        raise IsADirectoryError(f"output_path {raw_str!r} refers to a directory.")
    resolved = Path(raw_str).expanduser().resolve()
    if allowed_output_dir is not None:
        root = Path(allowed_output_dir).expanduser().resolve()
        if resolved == root:
            raise IsADirectoryError(
                f"output_path {str(resolved)!r} cannot be the allowed output directory itself."
            )
        if not resolved.is_relative_to(root):
            raise PermissionError(
                f"output_path {str(resolved)!r} escapes allowed output directory {str(root)!r}."
            )
    if resolved.exists() and resolved.is_dir():
        raise IsADirectoryError(f"output_path {str(resolved)!r} is a directory.")
    return resolved


def _write_output_file(
    output_path: str | os.PathLike[str],
    rendered: dict[str, Any],
    *,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> str:
    resolved = _validate_output_path(
        output_path,
        allowed_output_dir=allowed_output_dir,
        allow_file_write=allow_file_write,
    )
    resolved.parent.mkdir(parents=True, exist_ok=True)
    if "data_base64" in rendered:
        resolved.write_bytes(base64.b64decode(rendered["data_base64"]))
    elif "text" in rendered:
        resolved.write_text(rendered["text"], encoding="utf-8")
    else:
        raise RuntimeError("Rendered payload contains neither binary nor text content.")
    return str(resolved)


def _worker_env() -> dict[str, str]:
    """Build a minimal environment for the isolated execution subprocess."""
    env: dict[str, str] = {"PLOTATO_NO_RC": "1", "PYTHONNOUSERSITE": "1"}
    for key in (
        "PATH",
        "HOME",
        "TMPDIR",
        "TEMP",
        "TMP",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "FONTCONFIG_FILE",
        "FONTCONFIG_PATH",
        "XDG_CACHE_HOME",
        "XDG_DATA_DIRS",
        "SYSTEMROOT",
        "WINDIR",
    ):
        val = os.environ.get(key)
        if val is not None:
            env[key] = val

    # Ensure the worker resolves the exact same `plotato` package as the host process.
    pkg_parent = str(Path(plt.__file__).resolve().parents[1])
    path_parts: list[str] = [pkg_parent]
    for entry in sys.path:
        if entry and entry not in path_parts:
            path_parts.append(entry)
    env["PYTHONPATH"] = os.pathsep.join(path_parts)
    return env


def _render_spec_in_process(
    spec: str | dict[str, Any],
    *,
    output_format: str,
    dpi: float,
    backend: str | None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    if isinstance(spec, dict):
        spec_str = json.dumps(spec, separators=(",", ":"))
    elif isinstance(spec, str):
        spec_str = spec
        spec_doc = json.loads(spec)
        if not isinstance(spec_doc, dict):
            raise TypeError("spec JSON must decode to a JSON object.")
    else:
        raise TypeError(
            f"spec must be a JSON string or dict, got {type(spec).__name__}"
        )

    if len(spec_str.encode("utf-8")) > _MAX_SPEC_BYTES:
        raise ValueError("FigureSpec JSON exceeds maximum allowed size (20 MiB).")

    fig = Figure.from_json(spec_str)
    eff_backend = backend
    if output_format == "png":
        if eff_backend is None and getattr(fig, "text_mode", "mathtext") != "typst":
            eff_backend = "cpu"
        raw = fig.to_png(dpi=dpi, backend=eff_backend)
        w_px, h_px = _png_dimensions(raw)
        rendered: dict[str, Any] = {
            "output_format": "png",
            "mime_type": "image/png",
            "size_bytes": len(raw),
            "width_px": w_px,
            "height_px": h_px,
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    elif output_format == "svg":
        text = fig.to_svg(backend=eff_backend)
        rendered = {
            "output_format": "svg",
            "mime_type": "image/svg+xml",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "pdf":
        raw = fig.to_pdf(backend=eff_backend)
        rendered = {
            "output_format": "pdf",
            "mime_type": "application/pdf",
            "size_bytes": len(raw),
            "data_base64": base64.b64encode(raw).decode("ascii"),
        }
    elif output_format == "html":
        text = fig.to_embed_html()
        rendered = {
            "output_format": "html",
            "mime_type": "text/html",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "typst":
        text = fig.to_typst()
        rendered = {
            "output_format": "typst",
            "mime_type": "text/plain",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    elif output_format == "json":
        text = fig.to_json()
        rendered = {
            "output_format": "json",
            "mime_type": "application/json",
            "size_bytes": len(text.encode("utf-8")),
            "text": text,
        }
    else:
        raise ValueError(f"Unsupported output_format: {output_format!r}")

    layout_doc = json.loads(fig.layout_json())
    canonical_spec_doc = json.loads(fig.to_json())
    return rendered, canonical_spec_doc, layout_doc


def _execute_plot(
    code: str | None = None,
    *,
    spec: str | dict[str, Any] | None = None,
    output_format: Literal["png", "svg", "pdf", "html", "typst", "json"] = "png",
    dpi: float = 150.0,
    backend: str | None = None,
    output_path: str | os.PathLike[str] | None = None,
    return_base64: bool = True,
    include_inspect: bool = True,
    include_spec: bool = False,
    timeout_s: float = 15.0,
    allow_unsafe: bool = False,
    data: dict[str, Any] | None = None,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> tuple[dict[str, Any], _CachedFigure]:
    t0 = time.perf_counter()

    if (code is None) == (spec is None):
        raise ValueError("Provide exactly one of `code` or `spec`.")

    if not isinstance(output_format, str):
        raise TypeError(
            f"output_format must be a string, got {type(output_format).__name__}"
        )
    fmt = output_format.strip().lower()
    if fmt not in _VALID_OUTPUT_FORMATS:
        raise ValueError(
            f"Unsupported output_format {output_format!r}; expected one of {sorted(_VALID_OUTPUT_FORMATS)}."
        )

    if (
        not isinstance(dpi, (int, float))
        or isinstance(dpi, bool)
        or not math.isfinite(float(dpi))
        or not (1.0 <= float(dpi) <= 1200.0)
    ):
        raise ValueError(f"dpi must be a finite number in [1, 1200], got {dpi!r}")
    dpi_f = float(dpi)

    if (
        not isinstance(timeout_s, (int, float))
        or isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or not (0.1 <= float(timeout_s) <= 300.0)
    ):
        raise ValueError(f"timeout_s must be in [0.1, 300], got {timeout_s!r}")
    timeout_f = float(timeout_s)

    backend_str = _require_str_or_none(backend, "backend")
    ret_b64 = _require_bool(return_base64, "return_base64")
    inc_inspect = _require_bool(include_inspect, "include_inspect")
    inc_spec = _require_bool(include_spec, "include_spec")
    unsafe_flag = _require_bool(allow_unsafe, "allow_unsafe")
    file_write_flag = _require_bool(allow_file_write, "allow_file_write")
    data_dict = _require_dict_or_none(data, "data")

    # Validate output_path permissions and directory constraints up front before execution.
    if output_path is not None:
        if not isinstance(output_path, (str, os.PathLike)):
            raise TypeError(
                f"output_path must be a string or path, got {type(output_path).__name__}"
            )
        _validate_output_path(
            output_path,
            allowed_output_dir=allowed_output_dir,
            allow_file_write=file_write_flag,
        )

    stdout_text = ""
    stderr_text = ""

    if spec is not None:
        rendered, spec_doc, layout_doc = _render_spec_in_process(
            spec,
            output_format=fmt,
            dpi=dpi_f,
            backend=backend_str,
        )
    else:
        assert code is not None
        if not isinstance(code, str) or not code.strip():
            raise ValueError("`code` must be a non-empty Python source string.")
        if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
            raise ValueError("`code` exceeds maximum allowed size (256 KiB).")
        if not unsafe_flag:
            _validate_code_ast(code)

        worker_payload = {
            "code": code,
            "output_format": fmt,
            "dpi": dpi_f,
            "backend": backend_str,
            "allow_unsafe": unsafe_flag,
            "timeout_s": timeout_f,
            "data": data_dict,
        }
        payload_bytes = json.dumps(worker_payload).encode("utf-8")

        with tempfile.TemporaryDirectory(prefix="plotato_codemode_") as tmp_dir:
            try:
                proc = subprocess.run(
                    [sys.executable, "-m", "plotato._codemode_worker"],
                    input=payload_bytes,
                    capture_output=True,
                    cwd=tmp_dir,
                    env=_worker_env(),
                    timeout=timeout_f,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError(
                    f"plotato_exec timed out after {timeout_f:.1f}s."
                ) from exc

        raw_out = proc.stdout.decode("utf-8", errors="replace").strip()
        if not raw_out:
            raw_err = proc.stderr.decode("utf-8", errors="replace").strip()
            raise CodeModeExecError(
                f"plotato_exec worker exited with code {proc.returncode}: {raw_err[:1000]}",
                stderr=raw_err[:4096],
            )
        worker_res = json.loads(raw_out)
        if not worker_res.get("ok"):
            err_type = str(worker_res.get("error_type", "RuntimeError"))
            err_msg = str(worker_res.get("error", "Unknown error"))
            w_stdout = str(worker_res.get("stdout", ""))[:4096]
            w_stderr = str(worker_res.get("stderr", ""))[:4096]
            w_tb = str(worker_res.get("traceback", ""))[:4000]
            exc_obj: Exception
            if err_type == "PermissionError":
                exc_obj = PermissionError(err_msg)
            elif err_type == "SyntaxError":
                exc_obj = SyntaxError(err_msg)
            elif err_type == "ValueError":
                exc_obj = ValueError(err_msg)
            else:
                exc_obj = CodeModeExecError(
                    f"{err_type}: {err_msg}",
                    error_type=err_type,
                    stdout=w_stdout,
                    stderr=w_stderr,
                    traceback_text=w_tb,
                )
            for attr, val in (
                ("codemode_stdout", w_stdout),
                ("codemode_stderr", w_stderr),
                ("codemode_traceback", w_tb),
            ):
                setattr(exc_obj, attr, val)
            raise exc_obj

        spec_doc = json.loads(worker_res["spec_json"])
        layout_doc = json.loads(worker_res["layout_json"])
        stdout_text = worker_res.get("stdout", "")
        stderr_text = worker_res.get("stderr", "")
        rendered = {
            k: v
            for k, v in worker_res.items()
            if k
            in (
                "output_format",
                "mime_type",
                "size_bytes",
                "width_px",
                "height_px",
                "data_base64",
                "text",
            )
        }

    saved_path: str | None = None
    if output_path is not None:
        saved_path = _write_output_file(
            output_path,
            rendered,
            allowed_output_dir=allowed_output_dir,
            allow_file_write=file_write_flag,
        )

    render_dpi = dpi_f if fmt == "png" else None
    result: dict[str, Any] = {
        "ok": True,
        "output_format": rendered["output_format"],
        "mime_type": rendered["mime_type"],
        "size_bytes": rendered["size_bytes"],
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }
    if "width_px" in rendered:
        result["width_px"] = rendered["width_px"]
    if "height_px" in rendered:
        result["height_px"] = rendered["height_px"]
    if "text" in rendered:
        result["text"] = rendered["text"]
    if "data_base64" in rendered and ret_b64:
        result["data_base64"] = rendered["data_base64"]
    if saved_path is not None:
        result["output_path"] = saved_path
    if stdout_text:
        result["stdout"] = stdout_text
    if stderr_text:
        result["stderr"] = stderr_text
    if inc_spec:
        result["spec_json"] = json.dumps(spec_doc, separators=(",", ":"))
    if inc_inspect:
        result["inspect"] = _inspect_from_docs(
            spec_doc,
            layout_doc,
            check_overlaps=True,
            render_dpi=render_dpi,
        )
    return result, _CachedFigure(
        spec_doc=spec_doc, layout_doc=layout_doc, render_dpi=render_dpi
    )


def plotato_exec(
    code: str | None = None,
    *,
    spec: str | dict[str, Any] | None = None,
    output_format: Literal["png", "svg", "pdf", "html", "typst", "json"] = "png",
    dpi: float = 150.0,
    backend: str | None = None,
    output_path: str | os.PathLike[str] | None = None,
    return_base64: bool = True,
    include_inspect: bool = True,
    include_spec: bool = False,
    timeout_s: float = 15.0,
    allow_unsafe: bool = False,
    data: dict[str, Any] | None = None,
    allowed_output_dir: str | os.PathLike[str] | None = None,
    allow_file_write: bool = True,
) -> dict[str, Any]:
    """Execute a Plotato script or declarative ``FigureSpec`` and render output.

    Parameters
    ----------
    code : str, optional
        Python plotting snippet. Pre-bound globals include ``plt`` (``plotato``),
        ``np`` (``numpy``), ``math``, and ``data`` (when passed). Mutually
        exclusive with ``spec``.
    spec : str or dict, optional
        Declarative ``FigureSpec`` JSON string or dict rendered directly via
        Rust ``Figure.from_json`` without invoking Python ``exec``. Mutually
        exclusive with ``code``.
    output_format : {"png", "svg", "pdf", "html", "typst", "json"}, default "png"
        Output artifact format.
    dpi : float, default 150.0
        Raster resolution for PNG output (must be in ``(0, 1200]``).
    backend : str, optional
        Backend override (e.g. ``"cpu"``, ``"wgpu"``, ``"typst"``). Defaults to
        ``"cpu"`` for headless PNG unless the figure uses ``text_mode="typst"``.
    output_path : str or PathLike, optional
        If provided, writes the rendered artifact to this path from the host
        process (subject to ``allowed_output_dir`` and ``allow_file_write``).
    return_base64 : bool, default True
        When False, omits ``data_base64`` for binary outputs (useful when
        writing to ``output_path``).
    include_inspect : bool, default True
        Include layout diagnostics from :func:`plotato_inspect`.
    include_spec : bool, default False
        Include the compact serialized ``spec_json`` string in the result.
    timeout_s : float, default 15.0
        Hard subprocess wall-clock timeout in seconds (``0 < timeout_s <= 300``).
    allow_unsafe : bool, default False
        Disable AST and builtin restrictions in the subprocess worker. Keep
        False unless executing trusted code.
    data : dict, optional
        JSON-serializable dictionary injected into script globals as ``data``.
    allowed_output_dir : str or PathLike, optional
        If set, restricts ``output_path`` writes to files inside this directory.
    allow_file_write : bool, default True
        When False, rejects any ``output_path`` argument.

    Returns
    -------
    dict of str to Any
        Execution result containing ``output_format``, encoded payload (``data_base64``
        or text), output dimensions, optional ``output_path``, and optional ``inspect``
        and ``spec_json`` diagnostics.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.codemode import plotato_exec
    >>> x = np.linspace(0.0, 5.0, 30)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.cos(x))
    >>> res = plotato_exec(spec=fig.to_json(), output_format="svg")
    >>> assert "<svg" in res["text"]
    """
    result, _ = _execute_plot(
        code=code,
        spec=spec,
        output_format=output_format,
        dpi=dpi,
        backend=backend,
        output_path=output_path,
        return_base64=return_base64,
        include_inspect=include_inspect,
        include_spec=include_spec,
        timeout_s=timeout_s,
        allow_unsafe=allow_unsafe,
        data=data,
        allowed_output_dir=allowed_output_dir,
        allow_file_write=allow_file_write,
    )
    return result


MCP_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "name": "plotato_schema",
        "description": (
            "Discover Plotato's live Python API signatures, topics, rc keys, "
            "colormaps, projections, or FigureSpec field inventory on demand."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": (
                        "Topic name (figure, axes, 1d, 2d, stats, dynamical, geo, 3d, "
                        "bio, chem, sci_proj, formatting, guides, colormaps, themes, "
                        "backends, animation, rc, spec) or exact symbol like Axes.plot."
                    ),
                },
                "query": {
                    "type": "string",
                    "description": "Keyword search across public Plotato symbols, rc keys, and colormaps.",
                },
                "detail": {
                    "type": "string",
                    "enum": ["compact", "full"],
                    "default": "compact",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 25,
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "plotato_exec",
        "description": (
            "Render a Plotato figure from either a sandboxed Python snippet "
            "(with plt, np, math, and optional data) or a declarative FigureSpec JSON."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Python snippet using plt (plotato) and np (numpy). Mutually exclusive with spec.",
                },
                "spec": {
                    "oneOf": [{"type": "string"}, {"type": "object"}],
                    "description": "Declarative FigureSpec JSON string or object. Mutually exclusive with code.",
                },
                "output_format": {
                    "type": "string",
                    "enum": ["png", "svg", "pdf", "html", "typst", "json"],
                    "default": "png",
                },
                "dpi": {
                    "type": "number",
                    "minimum": 1,
                    "maximum": 1200,
                    "default": 150.0,
                },
                "backend": {
                    "type": "string",
                    "description": "Optional render backend override (cpu, wgpu, wgpu-quality, typst, svg, pdf).",
                },
                "output_path": {
                    "type": "string",
                    "description": "Optional path to save the rendered artifact.",
                },
                "return_base64": {"type": "boolean", "default": True},
                "include_inspect": {"type": "boolean", "default": True},
                "include_spec": {"type": "boolean", "default": False},
                "timeout_s": {
                    "type": "number",
                    "minimum": 0.1,
                    "maximum": 300.0,
                    "default": 15.0,
                },
                "data": {
                    "type": "object",
                    "description": "Optional JSON object injected as `data` in Python code mode.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "plotato_inspect",
        "description": (
            "Inspect a FigureSpec JSON or cached figure_id from plotato_exec and "
            "return solved layout bounds, overlap/clipping warnings, and an accessible summary."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "spec": {
                    "oneOf": [{"type": "string"}, {"type": "object"}],
                    "description": "FigureSpec JSON string or object. Mutually exclusive with figure_id.",
                },
                "figure_id": {
                    "type": "string",
                    "description": "Cached figure_id returned by an earlier plotato_exec call.",
                },
                "check_overlaps": {"type": "boolean", "default": True},
                "cvd": {
                    "type": "boolean",
                    "default": False,
                    "description": (
                        "When true, runs Plotato's pure-Rust publication & CVD accessibility linter "
                        "(palette separability, rainbow colormap risk, WCAG contrast, fonts, overlaps)."
                    ),
                },
                "journal": {
                    "type": ["string", "null"],
                    "description": (
                        "Optional target journal preset name (e.g. 'nature', 'science', 'pnas', "
                        "'cell', 'ieee', 'aps', 'elsevier', 'agu') for width and font size checks."
                    ),
                },
            },
            "additionalProperties": False,
        },
    },
)


def _is_valid_mcp_request_id(val: Any) -> bool:
    return isinstance(val, str) or (isinstance(val, int) and not isinstance(val, bool))


class CodeModeServer:
    """Stateful 3-tool MCP JSON-RPC 2.0 server for Plotato Code Mode.

    Maintains a bounded LRU cache of recently rendered ``FigureSpec`` + solved
    layout pairs so agents can inspect figures by ``figure_id`` instantly
    without resending full JSON specs.

    Parameters
    ----------
    allowed_output_dir : str or os.PathLike, optional
        Optional directory confining ``output_path`` file writes from ``plotato_exec``.
    allow_file_write : bool, default True
        Allow writing rendered artifacts to disk when ``output_path`` is supplied.
    allow_unsafe : bool, default False
        Disable AST and builtin restrictions in ``plotato_exec`` subprocess execution.
    default_timeout_s : float, default 15.0
        Default hard subprocess wall-clock timeout in seconds (must lie in ``[0.1, 300.0]``).
    max_cached_figures : int, default 16
        Maximum number of rendered figures kept in the LRU cache for ``figure_id`` inspection.
    """

    def __init__(
        self,
        *,
        allowed_output_dir: str | os.PathLike[str] | None = None,
        allow_file_write: bool = True,
        allow_unsafe: bool = False,
        default_timeout_s: float = 15.0,
        max_cached_figures: int = 16,
    ) -> None:
        self.allowed_output_dir = allowed_output_dir
        self.allow_file_write = _require_bool(allow_file_write, "allow_file_write")
        self.allow_unsafe = _require_bool(allow_unsafe, "allow_unsafe")
        if (
            not isinstance(default_timeout_s, (int, float))
            or isinstance(default_timeout_s, bool)
            or not math.isfinite(float(default_timeout_s))
            or not (0.1 <= float(default_timeout_s) <= 300.0)
        ):
            raise ValueError(
                f"default_timeout_s must be in [0.1, 300], got {default_timeout_s!r}"
            )
        self.default_timeout_s = float(default_timeout_s)
        self.max_cached_figures = max(1, int(max_cached_figures))
        self.protocol_version: str | None = None
        self._figures: collections.OrderedDict[str, _CachedFigure] = (
            collections.OrderedDict()
        )
        self._next_id = 1

    def list_tools(self) -> list[dict[str, Any]]:
        """Return deep copies of the registered MCP tool definitions with live server defaults.

        Returns
        -------
        list of dict
            List of MCP tool specification dictionaries for ``plotato_schema``,
            ``plotato_exec``, and ``plotato_inspect``.
        """
        tools = [copy.deepcopy(t) for t in MCP_TOOLS]
        for tool in tools:
            if tool["name"] == "plotato_exec":
                tool["inputSchema"]["properties"]["timeout_s"]["default"] = (
                    self.default_timeout_s
                )
        return tools

    def _cache_figure(self, cached: _CachedFigure) -> str:
        fig_id = f"fig_{self._next_id}"
        self._next_id += 1
        self._figures[fig_id] = cached
        self._figures.move_to_end(fig_id)
        while len(self._figures) > self.max_cached_figures:
            self._figures.popitem(last=False)
        return fig_id

    def get_cached_spec(self, figure_id: str) -> str:
        """Retrieve the compact serialized ``FigureSpec`` JSON for a cached ``figure_id``.

        Parameters
        ----------
        figure_id : str
            Identifier returned by an earlier ``plotato_exec`` call on this server.

        Returns
        -------
        str
            Compact JSON string representing the cached ``FigureSpec`` document.
        """
        cached = self._get_cached_figure(figure_id)
        return json.dumps(cached.spec_doc, separators=(",", ":"))

    def _get_cached_figure(self, figure_id: str) -> _CachedFigure:
        if figure_id not in self._figures:
            raise KeyError(f"Unknown or evicted figure_id: {figure_id!r}")
        self._figures.move_to_end(figure_id)
        return self._figures[figure_id]

    def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Dispatch a single Plotato Code Mode tool call by name.

        Parameters
        ----------
        name : {'plotato_schema', 'plotato_exec', 'plotato_inspect'}
            Registered MCP tool name to execute.
        arguments : dict of str to Any, optional
            JSON object of keyword arguments validated against the tool's input schema.

        Returns
        -------
        dict of str to Any
            Structured JSON-serializable tool output dictionary.
        """
        args = arguments if arguments is not None else {}
        if not isinstance(args, dict):
            raise TypeError("Tool arguments must be a JSON object.")

        if name == "plotato_schema":
            allowed = {"topic", "query", "detail", "limit"}
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_schema: {sorted(extra)}"
                )
            detail = args.get("detail")
            limit = args.get("limit")
            if limit is not None and (
                isinstance(limit, bool)
                or not isinstance(limit, int)
                or not (1 <= limit <= 100)
            ):
                raise ValueError(f"limit must be an integer in [1, 100], got {limit!r}")
            return plotato_schema(
                topic=args.get("topic"),
                query=args.get("query"),
                detail="compact" if detail is None else detail,
                limit=25 if limit is None else limit,
            )

        if name == "plotato_exec":
            allowed = {
                "code",
                "spec",
                "output_format",
                "dpi",
                "backend",
                "output_path",
                "return_base64",
                "include_inspect",
                "include_spec",
                "timeout_s",
                "data",
            }
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_exec: {sorted(extra)}"
                )
            raw_inc_spec = args.get("include_spec")
            user_wants_spec = (
                False
                if raw_inc_spec is None
                else _require_bool(raw_inc_spec, "include_spec")
            )
            out_fmt = args.get("output_format")
            dpi = args.get("dpi")
            ret_b64 = args.get("return_base64")
            inc_insp = args.get("include_inspect")
            timeout_s = args.get("timeout_s")
            res, cached = _execute_plot(
                code=args.get("code"),
                spec=args.get("spec"),
                output_format="png" if out_fmt is None else out_fmt,
                dpi=150.0 if dpi is None else dpi,
                backend=args.get("backend"),
                output_path=args.get("output_path"),
                return_base64=(
                    True if ret_b64 is None else _require_bool(ret_b64, "return_base64")
                ),
                include_inspect=(
                    True
                    if inc_insp is None
                    else _require_bool(inc_insp, "include_inspect")
                ),
                include_spec=user_wants_spec,
                timeout_s=self.default_timeout_s if timeout_s is None else timeout_s,
                allow_unsafe=self.allow_unsafe,
                data=args.get("data"),
                allowed_output_dir=self.allowed_output_dir,
                allow_file_write=self.allow_file_write,
            )
            res["figure_id"] = self._cache_figure(cached)
            return res

        if name == "plotato_inspect":
            allowed = {"spec", "figure_id", "check_overlaps", "cvd", "journal"}
            extra = set(args) - allowed
            if extra:
                raise ValueError(
                    f"Unexpected arguments for plotato_inspect: {sorted(extra)}"
                )
            spec = args.get("spec")
            figure_id = _require_str_or_none(args.get("figure_id"), "figure_id")
            if (spec is None) == (figure_id is None):
                raise ValueError("Provide exactly one of `spec` or `figure_id`.")
            chk_raw = args.get("check_overlaps")
            chk = True if chk_raw is None else _require_bool(chk_raw, "check_overlaps")
            cvd_flag = _require_bool(args["cvd"], "cvd") if "cvd" in args else False
            journal_name = _require_str_or_none(args.get("journal"), "journal")
            if figure_id is not None:
                cached = self._get_cached_figure(figure_id)
                out = _inspect_from_docs(
                    cached.spec_doc,
                    cached.layout_doc,
                    check_overlaps=chk,
                    render_dpi=cached.render_dpi,
                )
                if cvd_flag or journal_name is not None:
                    fig_cached = Figure.from_json(
                        json.dumps(cached.spec_doc, separators=(",", ":"))
                    )
                    report = fig_cached.check(journal=journal_name, cvd=cvd_flag)
                    out["check"] = report.to_dict()
                    if not report.ok:
                        out["ok"] = False
                        out["status"] = "errors"
                    elif report.warning_count > 0 and out["status"] == "ok":
                        out["status"] = "warnings"
                    out["summary"] = (
                        f"{out['summary']} Publication check: score={report.score}/100 "
                        f"({report.error_count} errors, {report.warning_count} warnings, {report.info_count} info)."
                    )
                out["figure_id"] = figure_id
                return out
            assert spec is not None
            return plotato_inspect(
                spec,
                check_overlaps=chk,
                cvd=cvd_flag,
                journal=journal_name,
            )

        raise _UnknownToolError(f"Unknown tool: {name!r}")

    def handle_request(self, request: Any) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 request dict and return a response dict (or ``None`` for notifications).

        Parameters
        ----------
        request : dict or Any
            Decoded JSON-RPC 2.0 request object containing ``jsonrpc``, ``method``,
            optional ``id``, and optional ``params`` mapping.

        Returns
        -------
        dict of str to Any or None
            JSON-RPC 2.0 response dictionary (result or structured error), or ``None``
            when ``request`` is a valid notification without an ``id``.
        """
        if not isinstance(request, dict) or request.get("jsonrpc") != "2.0":
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid JSON-RPC 2.0 request."},
            }

        has_id = "id" in request
        req_id = request.get("id")
        if has_id and not _is_valid_mcp_request_id(req_id):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: id must be a string or integer.",
                },
            }

        method = request.get("method")
        if not isinstance(method, str) or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: method must be a non-empty string.",
                },
            }

        params = request.get("params")
        if "params" in request and not isinstance(params, dict):
            return {
                "jsonrpc": "2.0",
                "id": req_id if has_id else None,
                "error": {
                    "code": -32602 if has_id else -32600,
                    "message": "params must be a JSON object when provided.",
                },
            }

        # Valid notifications (no id) require no response.
        if not has_id:
            return None

        if method == "initialize":
            client_proto = (
                params.get("protocolVersion") if isinstance(params, dict) else None
            )
            proto = (
                client_proto
                if isinstance(client_proto, str)
                and client_proto in SUPPORTED_PROTOCOL_VERSIONS
                else SUPPORTED_PROTOCOL_VERSIONS[0]
            )
            self.protocol_version = proto
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": "plotato-codemode",
                        "version": plt.version(),
                    },
                    "instructions": (
                        "Use plotato_schema to look up compact Plotato signatures or FigureSpec "
                        "keys, plotato_exec to render Python or FigureSpec JSON figures, and "
                        "plotato_inspect to check layout bounds and overlaps."
                    ),
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }

        if method == "tools/call":
            if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "tools/call requires params.name string.",
                    },
                }
            tool_name = params["name"]
            tool_args = params.get("arguments")
            if tool_args is not None and not isinstance(tool_args, dict):
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32602,
                        "message": "tools/call params.arguments must be an object.",
                    },
                }
            try:
                tool_res = self.call_tool(tool_name, tool_args)
            except _UnknownToolError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": str(exc)},
                }
            except Exception as exc:  # noqa: BLE001
                err_payload: dict[str, Any] = {
                    "error": str(exc),
                    "error_type": getattr(exc, "error_type", type(exc).__name__),
                }
                cm_stdout = getattr(exc, "codemode_stdout", "")
                cm_stderr = getattr(exc, "codemode_stderr", "")
                cm_tb = getattr(exc, "codemode_traceback", "")
                if cm_stdout:
                    err_payload["stdout"] = cm_stdout
                if cm_stderr:
                    err_payload["stderr"] = cm_stderr
                if cm_tb:
                    err_payload["traceback"] = cm_tb
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(err_payload)}],
                        "isError": True,
                    },
                }

            content: list[dict[str, Any]] = []
            if (
                tool_name == "plotato_exec"
                and tool_res.get("output_format") == "png"
                and "data_base64" in tool_res
            ):
                b64 = tool_res["data_base64"]
                meta = {k: v for k, v in tool_res.items() if k != "data_base64"}
                content.append({"type": "text", "text": json.dumps(meta)})
                content.append({"type": "image", "data": b64, "mimeType": "image/png"})
            else:
                content.append({"type": "text", "text": json.dumps(tool_res)})

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"content": content, "isError": False},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method!r}"},
        }

    def handle_payload(
        self, payload: Any
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Handle a decoded JSON-RPC message or batch (per negotiated MCP version).

        Parameters
        ----------
        payload : dict, list of dict, or Any
            Decoded JSON-RPC 2.0 single request object or batch array parsed from a
            client message frame.

        Returns
        -------
        dict, list of dict, or None
            Single JSON-RPC response, list of batch responses (for protocol versions
            permitting batching), or ``None`` if only notifications were received.
        """
        if isinstance(payload, list):
            if self.protocol_version == "2025-06-18" or len(payload) == 0:
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {
                        "code": -32600,
                        "message": "Invalid Request: JSON-RPC batching is not supported for this message or protocol version.",
                    },
                }
            replies: list[dict[str, Any]] = []
            for item in payload:
                reply = self.handle_request(item)
                if reply is not None:
                    replies.append(reply)
            return replies if replies else None
        return self.handle_request(payload)


def serve_mcp(
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    *,
    server: CodeModeServer | None = None,
) -> int:
    """Run the Plotato Code Mode MCP server over newline-delimited JSON-RPC stdio.

    Parameters
    ----------
    stdin : TextIO, optional
        Input text stream supplying newline-delimited JSON-RPC messages (defaults to ``sys.stdin``).
    stdout : TextIO, optional
        Output text stream receiving newline-delimited JSON-RPC responses (defaults to ``sys.stdout``).
    server : CodeModeServer, optional
        Pre-configured :class:`CodeModeServer` instance (creates a default server when ``None``).

    Returns
    -------
    int
        Process exit status code (``0`` on clean EOF).
    """
    in_stream = stdin if stdin is not None else sys.stdin
    out_stream = stdout if stdout is not None else sys.stdout
    srv = server if server is not None else CodeModeServer()

    for line in in_stream:
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
        except json.JSONDecodeError as exc:
            resp: dict[str, Any] | list[dict[str, Any]] | None = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
        else:
            resp = srv.handle_payload(req)
        if resp is not None:
            out_stream.write(json.dumps(resp) + "\n")
            out_stream.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``python -m plotato.codemode`` and ``plotato-mcp``.

    Parameters
    ----------
    argv : list of str, optional
        Command-line argument vector overriding ``sys.argv[1:]`` when supplied.

    Returns
    -------
    int
        Process exit status code returned by :func:`serve_mcp`.
    """
    parser = argparse.ArgumentParser(
        prog="plotato-mcp",
        description="Plotato Code Mode MCP server (3 tools: schema, exec, inspect) over stdio.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Restrict output_path writes to files inside this directory.",
    )
    parser.add_argument(
        "--no-file-write",
        action="store_true",
        help="Disallow writing rendered figures to disk via output_path.",
    )
    parser.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Disable AST and builtin restrictions in plotato_exec (trusted code only).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Default subprocess timeout in seconds for plotato_exec (default: 15).",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"plotato-codemode {plt.version()}",
    )
    args = parser.parse_args(argv)
    server = CodeModeServer(
        allowed_output_dir=args.output_dir,
        allow_file_write=not args.no_file_write,
        allow_unsafe=args.allow_unsafe,
        default_timeout_s=args.timeout,
    )
    return serve_mcp(server=server)


if __name__ == "__main__":
    raise SystemExit(main())
