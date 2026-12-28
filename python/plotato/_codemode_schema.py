"""API schema introspection and search helpers for Plotato code mode."""

from __future__ import annotations

import logging

import collections
import inspect
import json
from typing import Any, Literal

import plotato as plt
from plotato.axes import Axes
from plotato.figure import Figure

from ._codemode_catalog import _BARE_TOP_LEVEL_PRIORITY, _SPECIAL_TOPICS, _TOPIC_SPECS

_LOGGER = logging.getLogger("plotato")

# ---------------------------------------------------------------------------
# Strict argument validation helpers
# ---------------------------------------------------------------------------


def _require_bool(val: object, name: str) -> bool:
    if not isinstance(val, bool):
        raise TypeError(f"{name} must be a boolean, got {type(val).__name__}")
    return val


def _require_str_or_none(val: object, name: str) -> str | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise TypeError(f"{name} must be a string or None, got {type(val).__name__}")
    return val


def _require_dict_or_none(val: object, name: str) -> dict[str, object] | None:
    if val is None:
        return None
    if not isinstance(val, dict):
        raise TypeError(f"{name} must be a dict or None, got {type(val).__name__}")
    return val


def _safe_getattr(owner: object, attr: str) -> tuple[object, str | None]:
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
) -> tuple[list[tuple[str, str, object]], list[dict[str, str]]]:
    resolved: list[tuple[str, str, object]] = []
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
            except (TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_codemode_schema._compact_signature: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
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


def _first_doc_line(obj: object) -> str:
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
) -> dict[str, object]:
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
                p_info: dict[str, object] = {
                    "name": p.name,
                    "kind": p.kind.name.lower(),
                }
                if p.annotation is not inspect.Parameter.empty:
                    p_info["type"] = str(p.annotation)
                if p.default is not inspect.Parameter.empty:
                    p_info["default"] = repr(p.default)[:120]
                params_out.append(p_info)
            entry["parameters"] = params_out
        except (TypeError, ValueError) as _exc:
            _LOGGER.debug(
                "_codemode_schema._describe_symbol: suppressed %s: %s",
                type(_exc).__name__,
                _exc,
            )
    return entry


def _build_spec_schema_doc(*, lang: str | None = None) -> dict[str, object]:
    rust_doc = _query_rust_schema(topic="spec", lang=lang)
    if rust_doc is not None:
        raw_sv = rust_doc.get("schema_version", 1)
        schema_ver = int(raw_sv) if isinstance(raw_sv, (int, float, str)) else 1
        return {
            "topic": "spec",
            "description": _SPECIAL_TOPICS["spec"],
            "kind": "field_inventory",
            "spec_version": rust_doc.get("spec_version", "1.0"),
            "schema_version": schema_ver,
            "top_level_keys": rust_doc.get("top_level_keys", []),
            "axes_keys": rust_doc.get("axes_keys", []),
            "axes_config_keys": rust_doc.get("axes_config_keys", []),
            "text_modes": rust_doc.get("text_modes", ["mathtext", "typst", "plain"]),
            "lang": rust_doc.get("lang", "json"),
            "idioms": rust_doc.get("idioms", {}),
            "notes": [
                "Backed directly by Plotato's auto-derived Rust MCP schema core.",
                "Pass a FigureSpec JSON string or dict to plotato_exec(spec=...) for direct Rust rendering without Python exec.",
                "Iterate incrementally with plotato_exec(figure_id=..., patch=[...]) using RFC 6902 JSON Patch ops.",
                "Use plotato_inspect(spec) to validate layout bounds, overlaps, canvas clipping, and CVD/WCAG QA.",
            ],
            "minimal_example": rust_doc.get("minimal_example", {}),
        }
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
            "Pass a FigureSpec JSON string or dict to plotato_exec(spec=...) for direct Rust rendering without Python exec.",
            "Round-trip any Python-built Figure with fig.to_json() and Figure.from_json(json_str).",
            "Use plotato_inspect(spec) to validate layout bounds, overlaps, and canvas clipping.",
        ],
        "minimal_example": sample_spec,
    }


def _query_rust_schema(
    *,
    topic: str | None = None,
    query: str | None = None,
    limit: int = 50,
    lang: str | None = None,
) -> dict[str, object] | None:
    try:
        from plotato._plotato import mcp_query_schema_json
    except (ImportError, AttributeError):
        return None
    raw = mcp_query_schema_json(topic=topic, query=query, limit=limit, lang=lang)
    parsed = json.loads(raw)
    return parsed if isinstance(parsed, dict) else None


_RUST_SCHEMA_TOPICS: frozenset[str] = frozenset(
    {
        "series",
        "layers",
        "controls",
        "display_list",
        "scales",
        "palettes",
        "journals",
        "datashade",
        "streaming",
        "wasm",
        "cvd",
        "lint",
    }
)


def _build_rc_schema(
    detail: Literal["compact", "full"], limit: int
) -> dict[str, object]:
    all_keys = sorted(plt.rc.keys())
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for key in all_keys:
        prefix = key.split(".", 1)[0]
        groups[prefix].append(key)
    out: dict[str, object] = {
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
) -> dict[str, object]:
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
    resolved: list[tuple[str, object]] = []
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
    out: dict[str, object] = {
        "topic": mod_name,
        "description": _SPECIAL_TOPICS[mod_name],
        "total_symbols": len(resolved),
        "returned": len(items),
        "symbols": items,
    }
    if unavailable:
        out["unavailable_symbols"] = unavailable
    return out


def _resolve_exact_symbol(name: str) -> tuple[str, object, bool] | None:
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
) -> dict[str, object]:
    needle = query.strip().lower()
    if not needle:
        return plotato_schema(detail=detail, limit=limit)

    candidates: list[tuple[int, str, object, bool]] = []
    seen: set[str] = set()

    def _add(label: str, obj: object, drop_self: bool) -> None:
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

    result: dict[str, object] = {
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
    rust_search = _query_rust_schema(query=query, limit=min(limit, 20))
    if rust_search is not None:
        rust_matches = rust_search.get("matches")
        if isinstance(rust_matches, dict):
            variants = rust_matches.get("variants") or []
            if variants:
                result["spec_variant_matches"] = variants
    return result


def plotato_schema(
    topic: str | None = None,
    *,
    query: str | None = None,
    search: str | None = None,
    lang: str | None = None,
    detail: Literal["compact", "full"] = "compact",
    limit: int = 25,
) -> dict[str, Any]:
    """Return compact, live-introspected Plotato API schemas on demand.

    Parameters
    ----------
    topic : str, optional
        Category name (e.g. ``"1d"``, ``"2d"``, ``"stats"``, ``"geo"``, ``"3d"``,
        ``"grammar"``, ``"interactive"``, ``"extensibility"``, ``"figure"``,
        ``"axes"``, ``"bio"``, ``"chem"``, ``"sci_proj"``, ``"rc"``, ``"spec"``,
        or Rust backend topics such as ``"series"``, ``"layers"``, ``"controls"``,
        ``"display_list"``, ``"lint"``) or exact symbol (e.g. ``"Axes.plot"``,
        ``"plt.subplots"``). Omit to list all available topics and quickstart info.
    query : str, optional
        Case-insensitive keyword search across live public Plotato symbols
        (``plt.__all__``, ``Figure``, ``Axes``), ``rc`` keys, colormaps, and geo projections.
    search : str, optional
        Ergonomic alias for ``query`` that live-scans ``plt.__all__``, ``Figure``,
        and ``Axes`` so newly added public APIs are immediately discoverable.
    lang : str, optional
        Optional target language (``"json"``, ``"python"``, ``"rust"``, ``"julia"``,
        ``"r"``, ``"ts"``). Non-Python languages delegate directly to Plotato's
        auto-derived Rust MCP schema core.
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
    search_str = _require_str_or_none(search, "search")
    lang_str = _require_str_or_none(lang, "lang")
    if query_str is not None and search_str is not None and query_str != search_str:
        raise ValueError("Pass either `query` or `search`, not two conflicting values.")
    effective_query = search_str if search_str is not None else query_str
    if not isinstance(detail, str) or detail not in ("compact", "full"):
        raise ValueError(f"detail must be 'compact' or 'full', got {detail!r}")
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"limit must be a positive integer, got {limit!r}")
    eff_limit = min(limit, 100)

    if lang_str is not None and lang_str.strip().lower() not in ("", "python", "py"):
        rust_doc = _query_rust_schema(
            topic=topic_str,
            query=effective_query,
            limit=eff_limit,
            lang=lang_str,
        )
        if rust_doc is not None:
            return rust_doc

    if effective_query is not None and (
        topic_str is None or topic_str.strip().lower() == "search"
    ):
        return _search_symbols(effective_query, detail=detail, limit=eff_limit)

    if topic_str is None:
        topics_summary: list[dict[str, object]] = []
        for k, (desc, entries) in _TOPIC_SPECS.items():
            resolved, _ = _resolve_topic_entries(entries)
            topics_summary.append(
                {"topic": k, "description": desc, "count": len(resolved)}
            )
        for k, desc in _SPECIAL_TOPICS.items():
            topics_summary.append({"topic": k, "description": desc})
        overview_out: dict[str, object] = {
            "package": "plotato",
            "version": plt.version(),
            "topics": topics_summary,
            "rust_topics": sorted(_RUST_SCHEMA_TOPICS),
            "supported_langs": ["json", "python", "rust", "julia", "r", "ts"],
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
                "search": 'plotato_schema(search="violin")',
                "spec_schema": 'plotato_schema(topic="spec")',
                "lang_idioms": 'plotato_schema(topic="layers", lang="rust")',
            },
        }
        if lang_str is not None:
            rust_py = _query_rust_schema(topic="overview", lang="python")
            if rust_py is not None:
                overview_out["lang"] = "python"
                overview_out["idioms"] = rust_py.get("idioms", {})
        return overview_out

    key = topic_str.strip().lower()
    if key == "spec":
        return _build_spec_schema_doc(lang=lang_str)
    if key == "rc":
        return _build_rc_schema(detail, eff_limit)
    if key in ("bio", "chem", "sci_proj"):
        return _build_submodule_schema(key, detail, eff_limit)
    if key in _RUST_SCHEMA_TOPICS:
        rust_doc = _query_rust_schema(
            topic=key,
            limit=eff_limit,
            lang=lang_str or "json",
        )
        if rust_doc is not None:
            return rust_doc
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
        out: dict[str, object] = {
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
        if lang_str is not None:
            rust_py = _query_rust_schema(topic="overview", lang="python")
            if rust_py is not None:
                out["lang"] = "python"
                out["idioms"] = rust_py.get("idioms", {})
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
        "available_topics": sorted(
            [*_TOPIC_SPECS.keys(), *_SPECIAL_TOPICS.keys(), *_RUST_SCHEMA_TOPICS]
        ),
        "suggestions": suggestions.get("matches", []),
    }
