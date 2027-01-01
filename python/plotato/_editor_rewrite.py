"""Span-preserving Python AST/tokenize source rewrite and tweaks-sidecar planner."""

from __future__ import annotations

import ast
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._editor_ast import (
    _build_line_offsets,
    _compute_kwarg_insertion_edit,
    _find_call_with_loop_flag,
    _format_number,
    _format_value_for_field,
    _is_numeric_literal,
    _is_valid_literal_for_type,
    _node_char_span,
    _resolve_field_binding,
)
from ._editor_capture import TrackedArtist

@dataclass(frozen=True)
class EditDiagnostic:
    """Explanation of how a single artist edit was routed during save planning."""

    artist_id: str
    field: str
    mode: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        """Serialize diagnostic to JSON-safe dict."""
        return {
            "artist_id": self.artist_id,
            "field": self.field,
            "mode": self.mode,
            "reason": self.reason,
        }


@dataclass
class FileRewrite:
    """Planned span-preserving rewrite for a single Python source file."""

    file_path: Path
    original_text: str
    updated_text: str
    unified_diff: str
    applied_count: int


@dataclass
class RewritePlan:
    """Complete two-mode save plan covering Python source rewrites and tweaks sidecar."""

    source_rewrites: dict[Path, FileRewrite] = field(default_factory=dict)
    sidecar_path: Path | None = None
    sidecar_original: str = ""
    sidecar_updated: str = ""
    sidecar_diff: str = ""
    sidecar_tweaks: dict[str, dict[str, Any]] = field(default_factory=dict)
    diagnostics: list[EditDiagnostic] = field(default_factory=list)

    def to_preview_dict(self) -> dict[str, Any]:
        """Serialize preview diffs and routing diagnostics for the editor UI."""
        source_diffs = [
            {
                "path": str(rw.file_path),
                "name": rw.file_path.name,
                "diff": rw.unified_diff,
                "applied_count": rw.applied_count,
            }
            for rw in self.source_rewrites.values()
            if rw.unified_diff
        ]
        return {
            "source_diffs": source_diffs,
            "sidecar": (
                {
                    "path": str(self.sidecar_path),
                    "name": self.sidecar_path.name,
                    "diff": self.sidecar_diff,
                    "count": len(self.sidecar_tweaks),
                }
                if self.sidecar_path is not None and self.sidecar_diff
                else None
            ),
            "diagnostics": [d.to_dict() for d in self.diagnostics],
            "has_source_changes": bool(source_diffs),
            "has_sidecar_changes": bool(self.sidecar_diff),
        }


def plan_rewrites(
    tracked_artists: dict[str, TrackedArtist],
    pending_changes: dict[str, dict[str, Any]],
    *,
    default_sidecar_path: Path | None = None,
    force_sidecar: bool = False,
) -> RewritePlan:
    """Plan span-preserving Python rewrites and automatic sidecar fallbacks for ``pending_changes``.

    Parameters
    ----------
    tracked_artists : dict of str to TrackedArtist
        Tracked artist metadata keyed by ``artist_id``.
    pending_changes : dict of str to dict
        Mapping of ``artist_id -> {field: new_value}`` edits accumulated in the editor.
    default_sidecar_path : Path, optional
        Fallback ``*.tweaks.json`` path when no captured source file exists.
    force_sidecar : bool, default False
        When ``True``, route all edits to the tweaks sidecar regardless of literal eligibility.

    Returns
    -------
    RewritePlan
        Planned file rewrites, sidecar payload, unified diffs, and per-field diagnostics.
    """
    plan = RewritePlan()
    file_changes: dict[Path, list[tuple[TrackedArtist, dict[str, Any]]]] = {}
    sidecar_entries: dict[str, dict[str, Any]] = {}
    first_source_file: Path | None = None

    for artist_id, changes in pending_changes.items():
        if not changes:
            continue
        rec = tracked_artists.get(artist_id)
        if rec is None:
            sidecar_entries[artist_id] = {"kind": None, "axes_id": None, "changes": dict(changes)}
            for fk in changes:
                plan.diagnostics.append(
                    EditDiagnostic(
                        artist_id=artist_id,
                        field=fk,
                        mode="sidecar",
                        reason="Artist was not captured with callsite provenance; routed to tweaks sidecar.",
                    )
                )
            continue

        prov = rec.provenance
        src_path = Path(prov.file_path).resolve() if (prov is not None and prov.file_path) else None
        if src_path is not None and src_path.is_file() and first_source_file is None:
            first_source_file = src_path

        if force_sidecar or src_path is None or not src_path.is_file():
            reason = (
                "Explicitly saved to tweaks sidecar."
                if force_sidecar
                else "No readable source file callsite was captured; routed to tweaks sidecar."
            )
            sidecar_entries[artist_id] = {
                "kind": rec.kind,
                "axes_id": rec.axes_id,
                "changes": dict(changes),
            }
            for fk in changes:
                plan.diagnostics.append(
                    EditDiagnostic(artist_id=artist_id, field=fk, mode="sidecar", reason=reason)
                )
            continue

        file_changes.setdefault(src_path, []).append((rec, dict(changes)))

    # Process each Python source file with AST + tokenize span replacement
    for src_path, items in file_changes.items():
        original_text = src_path.read_text(encoding="utf-8")
        lines, starts = _build_line_offsets(original_text)
        try:
            tree = ast.parse(original_text, filename=str(src_path))
        except SyntaxError as exc:
            for rec, ch in items:
                sidecar_entries[rec.artist_id] = {
                    "kind": rec.kind,
                    "axes_id": rec.axes_id,
                    "changes": dict(ch),
                }
                for fk in ch:
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason=f"Source file has syntax error ({exc.msg}); routed to tweaks sidecar.",
                        )
                    )
            continue

        span_edits: list[tuple[int, int, str]] = []
        call_insertions: dict[tuple[int, int], list[tuple[str, str]]] = {}
        applied_count = 0

        for rec, ch in items:
            assert rec.provenance is not None
            call, in_loop = _find_call_with_loop_flag(
                tree,
                rec.provenance.lineno,
                rec.provenance.col_offset,
                rec.call_method,
            )
            if call is None:
                sidecar_entries[rec.artist_id] = {
                    "kind": rec.kind,
                    "axes_id": rec.axes_id,
                    "changes": dict(ch),
                }
                for fk in ch:
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason="Matching AST call not found at captured line; routed to tweaks sidecar.",
                        )
                    )
                continue

            if in_loop:
                sidecar_entries[rec.artist_id] = {
                    "kind": rec.kind,
                    "axes_id": rec.axes_id,
                    "changes": dict(ch),
                }
                for fk in ch:
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason="Call is inside a loop or comprehension; routed to tweaks sidecar to avoid mangling loop code.",
                        )
                    )
                continue

            call_span = _node_char_span(lines, starts, call)
            sidecar_bucket: dict[str, Any] = {}

            for fk, new_val in ch.items():
                # Special handling for 2-arg set_xlim(lo, hi) / set_ylim(lo, hi)
                if rec.kind in ("xlim", "ylim") and fk == rec.kind and rec.call_method != "format":
                    if len(call.args) == 2 and all(_is_numeric_literal(a) for a in call.args):
                        s0, e0 = _node_char_span(lines, starts, call.args[0])
                        s1, e1 = _node_char_span(lines, starts, call.args[1])
                        span_edits.append((s0, e0, _format_number(float(new_val[0]))))
                        span_edits.append((s1, e1, _format_number(float(new_val[1]))))
                        applied_count += 1
                        plan.diagnostics.append(
                            EditDiagnostic(
                                artist_id=rec.artist_id,
                                field=fk,
                                mode="source",
                                reason=f"Replaced numeric literals in {src_path.name}:{call.lineno}.",
                            )
                        )
                        continue
                    if len(call.args) == 2:
                        sidecar_bucket[fk] = new_val
                        plan.diagnostics.append(
                            EditDiagnostic(
                                artist_id=rec.artist_id,
                                field=fk,
                                mode="sidecar",
                                reason=f"Limit arguments in {rec.call_method}() are dynamic expressions; routed to tweaks sidecar.",
                            )
                        )
                        continue

                val_node, ins_kw, expected_type = _resolve_field_binding(
                    call, rec.kind, rec.call_method, fk
                )
                if expected_type == "unsupported":
                    sidecar_bucket[fk] = new_val
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason=f"Field '{fk}' is not directly writable on {rec.call_method}(); routed to tweaks sidecar.",
                        )
                    )
                    continue

                if val_node is not None:
                    if _is_valid_literal_for_type(val_node, expected_type):
                        ns, ne = _node_char_span(lines, starts, val_node)
                        orig_frag = original_text[ns:ne]
                        repl = _format_value_for_field(fk, new_val, orig_frag)
                        span_edits.append((ns, ne, repl))
                        applied_count += 1
                        plan.diagnostics.append(
                            EditDiagnostic(
                                artist_id=rec.artist_id,
                                field=fk,
                                mode="source",
                                reason=f"Replaced literal in {src_path.name}:{call.lineno}.",
                            )
                        )
                    else:
                        sidecar_bucket[fk] = new_val
                        plan.diagnostics.append(
                            EditDiagnostic(
                                artist_id=rec.artist_id,
                                field=fk,
                                mode="sidecar",
                                reason=f"Argument '{fk}' is a dynamic expression (not a literal constant); routed to tweaks sidecar.",
                            )
                        )
                elif ins_kw is not None:
                    formatted_val = _format_value_for_field(fk, new_val)
                    call_insertions.setdefault(call_span, []).append((ins_kw, formatted_val))
                    applied_count += 1
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="source",
                            reason=f"Inserted keyword '{ins_kw}' in {src_path.name}:{call.lineno}.",
                        )
                    )
                else:
                    sidecar_bucket[fk] = new_val
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason=f"Could not map '{fk}' to a literal argument; routed to tweaks sidecar.",
                        )
                    )

            if sidecar_bucket:
                sidecar_entries[rec.artist_id] = {
                    "kind": rec.kind,
                    "axes_id": rec.axes_id,
                    "changes": sidecar_bucket,
                }

        for (c_start, c_end), kw_list in call_insertions.items():
            # Deduplicate repeated insertions of the same kwarg on the same call (last wins)
            dedup: dict[str, str] = {}
            for k, v in kw_list:
                dedup[k] = v
            span_edits.append(
                _compute_kwarg_insertion_edit(
                    original_text, c_start, c_end, list(dedup.items())
                )
            )

        if span_edits:
            # Sort descending by (start, end) and verify no overlapping spans
            span_edits.sort(key=lambda s: (s[0], s[1]), reverse=True)
            updated_text = original_text
            last_start = len(original_text) + 1
            for s_pos, e_pos, repl in span_edits:
                if e_pos > last_start:
                    continue
                updated_text = updated_text[:s_pos] + repl + updated_text[e_pos:]
                last_start = s_pos
            # Syntax verification gate before accepting rewrite
            ast.parse(updated_text, filename=str(src_path))
            diff_text = "".join(
                difflib.unified_diff(
                    original_text.splitlines(keepends=True),
                    updated_text.splitlines(keepends=True),
                    fromfile=f"a/{src_path.name}",
                    tofile=f"b/{src_path.name}",
                    n=2,
                )
            )
            plan.source_rewrites[src_path] = FileRewrite(
                file_path=src_path,
                original_text=original_text,
                updated_text=updated_text,
                unified_diff=diff_text,
                applied_count=applied_count,
            )

    # Build sidecar diff if any edits routed to sidecar
    sidecar_target = default_sidecar_path
    if sidecar_target is None and first_source_file is not None:
        sidecar_target = first_source_file.with_suffix(".tweaks.json")
    if sidecar_entries and sidecar_target is not None:
        sidecar_target = sidecar_target.resolve()
        plan.sidecar_path = sidecar_target
        existing_text = (
            sidecar_target.read_text(encoding="utf-8") if sidecar_target.is_file() else ""
        )
        merged_tweaks: dict[str, dict[str, Any]] = {}
        if existing_text:
            try:
                parsed = json.loads(existing_text)
                if isinstance(parsed, dict) and isinstance(parsed.get("tweaks"), dict):
                    merged_tweaks = dict(parsed["tweaks"])
            except (json.JSONDecodeError, TypeError, ValueError):
                merged_tweaks = {}
        for aid, entry in sidecar_entries.items():
            prev = merged_tweaks.get(aid)
            if isinstance(prev, dict) and isinstance(prev.get("changes"), dict):
                merged_ch = dict(prev["changes"])
                merged_ch.update(entry["changes"])
                merged_tweaks[aid] = {
                    "kind": entry.get("kind") or prev.get("kind"),
                    "axes_id": (
                        entry["axes_id"]
                        if entry.get("axes_id") is not None
                        else prev.get("axes_id")
                    ),
                    "changes": merged_ch,
                }
            else:
                merged_tweaks[aid] = entry

        sidecar_payload = {
            "schema_version": 1,
            "tweaks": dict(sorted(merged_tweaks.items())),
        }
        updated_sidecar = json.dumps(sidecar_payload, indent=2, sort_keys=True) + "\n"
        plan.sidecar_original = existing_text
        plan.sidecar_updated = updated_sidecar
        plan.sidecar_tweaks = sidecar_entries
        plan.sidecar_diff = "".join(
            difflib.unified_diff(
                existing_text.splitlines(keepends=True),
                updated_sidecar.splitlines(keepends=True),
                fromfile=f"a/{sidecar_target.name}",
                tofile=f"b/{sidecar_target.name}",
                n=2,
            )
        )

    return plan
