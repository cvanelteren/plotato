"""O(1) annotation slot tracking and live ``_TextProxy`` spec synchronization."""

from __future__ import annotations

import json
import logging
from typing import Any

from ._spec_tree import find_axes_spec_with_host as _find_axes_spec_with_host

_LOGGER = logging.getLogger("plotato")


def _invalidate_annotation_count(owner: object, *, is_figure: bool = False) -> None:
    """Clear the cached O(1) annotation index counter on an ``Axes`` or ``Figure``."""
    if owner is None:
        return
    attr = "_fig_ann_count_next" if is_figure else "_ann_count_next"
    setattr(owner, attr, None)


def _peek_annotation_index(
    owner: object,
    handle: object,
    *,
    is_figure: bool,
    axes_id: int | None = None,
) -> int | None:
    """Return the next 0-based annotation slot index in O(1) without advancing the counter.

    Call :func:`_commit_annotation_index` only after the native insertion succeeds so
    rejected annotations (e.g. invalid color) never shift subsequent label indices.
    """
    attr = "_fig_ann_count_next" if is_figure else "_ann_count_next"
    cached = getattr(owner, attr, None) if owner is not None else None
    if isinstance(cached, int) and cached >= 0:
        return cached
    meta_fn = getattr(handle, "spec_meta_json", None)
    to_json_fn = getattr(handle, "to_json", None)
    if handle is None or not (callable(meta_fn) or callable(to_json_fn)):
        return None
    idx: int | None = None
    try:
        raw_json = meta_fn() if callable(meta_fn) else to_json_fn()  # type: ignore[misc]
        spec_doc = json.loads(str(raw_json))
        if is_figure:
            if isinstance(spec_doc.get("annotations"), list):
                idx = len(spec_doc["annotations"])
        elif axes_id is not None:
            ax_sp, _, _ = _find_axes_spec_with_host(spec_doc, int(axes_id))
            if ax_sp is not None and isinstance(ax_sp.get("annotations"), list):
                idx = len(ax_sp["annotations"])
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to seed annotation count from spec metadata: %s", exc)
        return None
    if idx is not None and owner is not None:
        setattr(owner, attr, idx)
    return idx


def _commit_annotation_index(
    owner: object, idx: int | None, *, is_figure: bool
) -> None:
    """Advance the cached O(1) annotation counter after native insertion succeeds."""
    if owner is None or idx is None:
        return
    attr = "_fig_ann_count_next" if is_figure else "_ann_count_next"
    setattr(owner, attr, int(idx) + 1)


def _entry_matches_fingerprint(cand: object, fp: tuple[str, float, float]) -> bool:
    return (
        isinstance(cand, dict)
        and cand.get("text") == fp[0]
        and abs(float(cand.get("x", 0.0)) - fp[1]) <= 1e-6
        and abs(float(cand.get("y", 0.0)) - fp[2]) <= 1e-6
    )


def _resolve_proxy_annotation_entry(
    ann_list: list[object], proxy: Any
) -> dict[str, Any] | None:
    """Resolve the registered annotation dict owned by ``proxy`` without rebinding across slots."""
    idx = proxy._bind_ann_idx
    if idx is None or not (0 <= idx < len(ann_list)):
        return None
    cand = ann_list[idx]
    if not isinstance(cand, dict):
        return None
    fp: tuple[str, float, float] | None = getattr(proxy, "_init_fingerprint", None)
    if fp is None:
        return cand
    if _entry_matches_fingerprint(cand, fp):
        proxy._init_fingerprint = None
        return cand
    # Blended annotations legitimately update their fractional axis coordinate during
    # layout sync; verify against the latest resolved coordinates stored on the
    # blended record (or the fixed data axis) without ever rebinding to a sibling slot.
    blended = getattr(proxy, "_bind_blended_record", None)
    if isinstance(blended, dict) and cand.get("text") == fp[0]:
        rx = blended.get("resolved_x")
        ry = blended.get("resolved_y")
        if (
            isinstance(rx, (int, float))
            and isinstance(ry, (int, float))
            and abs(float(cand.get("x", 0.0)) - float(rx)) <= 1e-6
            and abs(float(cand.get("y", 0.0)) - float(ry)) <= 1e-6
        ):
            proxy._init_fingerprint = None
            return cand
        bkind = blended.get("kind")
        if bkind == "xaxis" and abs(float(cand.get("x", 0.0)) - fp[1]) <= 1e-6:
            proxy._init_fingerprint = None
            return cand
        if bkind == "yaxis" and abs(float(cand.get("y", 0.0)) - fp[2]) <= 1e-6:
            proxy._init_fingerprint = None
            return cand
    return None


def _sync_dirty_text_proxies_in_spec(fig: object) -> bool:
    """Propagate post-hoc mutations on live ``_TextProxy`` instances into Rust ``FigureSpec``."""
    dirty_list = getattr(fig, "_dirty_text_proxies", None)
    if not dirty_list:
        return False
    fig_handle = getattr(fig, "_handle", None)
    if fig_handle is None:
        return False
    raw_fig_handle = getattr(fig_handle, "_raw", fig_handle)

    pending = [
        p
        for p in dirty_list
        if not getattr(p, "_detached", False)
        and p._is_generation_current()
        and p._dirty_fields
        and p._bind_ann_idx is not None
        and getattr(p._bind_handle, "_raw", p._bind_handle) is raw_fig_handle
    ]
    setattr(fig, "_dirty_text_proxies", [])
    if not pending:
        return False

    try:
        spec_doc = json.loads(fig_handle.to_json())
    except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        _LOGGER.debug("Failed to decode spec JSON for text proxy sync: %s", exc)
        return False

    changed = False
    for proxy in pending:
        ann_list: list[object] | None = None
        if proxy._bind_kind == "figure":
            raw_list = spec_doc.get("annotations")
            if isinstance(raw_list, list):
                ann_list = raw_list
        elif proxy._bind_kind == "axes" and proxy._bind_axes_id is not None:
            ax_spec, _, _ = _find_axes_spec_with_host(spec_doc, proxy._bind_axes_id)
            if ax_spec is not None and isinstance(ax_spec.get("annotations"), list):
                ann_list = ax_spec["annotations"]
        ann_entry: dict[str, Any] | None = None
        if ann_list is not None:
            ann_entry = _resolve_proxy_annotation_entry(ann_list, proxy)
            if ann_entry is not None and proxy._apply_to_annotation_spec(ann_entry):
                changed = True
        proxy._dirty_fields.clear()
        # Once a removal has been flushed to the spec, permanently detach the proxy
        # so later edits on the dead handle cannot touch reused slots after cla().
        if getattr(proxy, "_removed", False) and ann_entry is not None:
            proxy._detach()

    if changed:
        fig_handle.restore_from_json(json.dumps(spec_doc))
    return changed
