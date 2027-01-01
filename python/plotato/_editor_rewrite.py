"""Span-preserving Python AST/tokenize source rewrite and tweaks-sidecar planner."""

from __future__ import annotations

import ast
import copy
import difflib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ._editor_ast import (
    _build_line_offsets,
    _call_has_star_kwargs,
    _char_to_ast_pos,
    _compute_kwarg_insertion_edit,
    _find_call_with_loop_flag,
    _format_number,
    _format_value_for_field,
    _is_numeric_literal,
    _is_valid_literal_for_type,
    _node_char_span,
    _resolve_field_binding,
)
from ._editor_capture import TrackedArtist, count_callsite_owners
from ._editor_storage import (
    allocate_fresh_sidecar_key,
    assert_not_symlink,
    resolve_existing_sidecar_key,
)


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
    updated_provenance: dict[str, tuple[int, int | None, int | None, int | None]] = (
        field(default_factory=dict)
    )


@dataclass
class RewritePlan:
    """Complete two-mode save plan covering Python source rewrites and tweaks sidecar."""

    source_rewrites: dict[Path, FileRewrite] = field(default_factory=dict)
    sidecar_path: Path | None = None
    sidecar_original: str = ""
    sidecar_updated: str = ""
    sidecar_diff: str = ""
    sidecar_tweaks: dict[str, dict[str, Any]] = field(default_factory=dict)
    sidecar_key_updates: dict[str, str | None] = field(default_factory=dict)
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


def _clean_binding_for_sidecar(rec: TrackedArtist | None) -> dict[str, Any] | None:
    """Extract a JSON-safe native slot binding dict for deterministic uncaptured replay."""
    if rec is None:
        return None
    allowed = (
        "slot_kind",
        "axes_id",
        "ann_idx",
        "patch_idx",
        "arrow_seq",
        "legend_id",
        "guide_idx",
        "is_figure_ann",
        "kind",
        "coord_space",
        "textcoords",
        "custom_gid",
    )
    out: dict[str, Any] = {
        k: rec.binding[k]
        for k in allowed
        if k in rec.binding and rec.binding[k] is not None
    }
    if "coord_space" not in out:
        cs = rec.props.get("coord_space") or rec.initial_props.get("coord_space")
        if isinstance(cs, str) and cs:
            out["coord_space"] = cs
    xy_val = rec.initial_props.get("xy") or rec.props.get("xy")
    if (
        rec.kind == "annotate"
        and isinstance(xy_val, (list, tuple))
        and len(xy_val) == 2
    ):
        out["xy"] = [float(xy_val[0]), float(xy_val[1])]
    return out or None


def _build_identity_fingerprint(
    rec: TrackedArtist | None,
    source_overrides: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Build a post-source-rewrite identity fingerprint so sidecar replay validates targets."""
    if rec is None:
        return None
    src = dict(rec.initial_props or rec.props)
    if source_overrides:
        src.update(source_overrides)
    fp: dict[str, Any] = {}
    if isinstance(src.get("text"), str):
        fp["text"] = src["text"]
    if isinstance(src.get("x"), (int, float)):
        fp["x"] = float(src["x"])
    if isinstance(src.get("y"), (int, float)):
        fp["y"] = float(src["y"])
    xy = src.get("xy")
    if isinstance(xy, (list, tuple)) and len(xy) == 2:
        fp["xy"] = [float(xy[0]), float(xy[1])]
    cs = src.get("coord_space") or rec.binding.get("coord_space")
    if isinstance(cs, str) and cs:
        fp["coord_space"] = cs
    is_fig_ann = bool(
        rec.binding.get("is_figure_ann", rec.axes_id is None and rec.kind == "text")
    )
    if rec.kind in ("text", "annotate"):
        fp["container"] = "figure" if is_fig_ann else "axes"
    xyt = src.get("xytext")
    if rec.kind == "annotate" and isinstance(xyt, (list, tuple)) and len(xyt) == 2:
        fp["xytext"] = [float(xyt[0]), float(xyt[1])]
    cgid = rec.binding.get("custom_gid")
    if isinstance(cgid, str) and cgid:
        fp["custom_gid"] = cgid
    return fp or None


def _shift_char_offset(pos: int, edits_asc: list[tuple[int, int, str]]) -> int:
    """Shift a character index through a sorted list of non-overlapping span edits."""
    delta = 0
    for s, e, repl in edits_asc:
        if e <= pos:
            delta += len(repl) - (e - s)
        elif s < pos:
            return s + delta + len(repl)
        else:
            break
    return pos + delta


def _read_exact_utf8(path: Path) -> str:
    """Read UTF-8 text preserving exact original CRLF/LF line endings."""
    return path.read_bytes().decode("utf-8")


def _make_sidecar_entry(
    rec: TrackedArtist | None,
    changes: dict[str, Any],
    *,
    source_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "kind": rec.kind if rec is not None else None,
        "axes_id": rec.axes_id if rec is not None else None,
        "changes": dict(changes),
    }
    binding = _clean_binding_for_sidecar(rec)
    if binding is not None:
        entry["binding"] = binding
    fp = _build_identity_fingerprint(rec, source_overrides=source_overrides)
    if fp is not None:
        entry["match"] = fp
    return entry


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

    Raises
    ------
    ValueError
        If an existing ``*.tweaks.json`` sidecar contains malformed JSON or an invalid schema.
    """
    plan = RewritePlan()
    file_changes: dict[Path, list[tuple[TrackedArtist, dict[str, Any]]]] = {}
    sidecar_entries: dict[str, dict[str, Any]] = {}
    source_written_fields: dict[str, set[str]] = {}
    source_written_values: dict[str, dict[str, Any]] = {}
    first_source_file: Path | None = None

    for artist_id, changes in pending_changes.items():
        if not changes:
            continue
        rec = tracked_artists.get(artist_id)
        if rec is None:
            sidecar_entries[artist_id] = _make_sidecar_entry(None, changes)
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
        src_path = (
            Path(prov.file_path) if (prov is not None and prov.file_path) else None
        )
        if src_path is not None and src_path.is_file() and first_source_file is None:
            first_source_file = src_path

        if force_sidecar or src_path is None or not src_path.is_file():
            reason = (
                "Explicitly saved to tweaks sidecar."
                if force_sidecar
                else "No readable source file callsite was captured; routed to tweaks sidecar."
            )
            sidecar_entries[artist_id] = _make_sidecar_entry(rec, changes)
            for fk in changes:
                plan.diagnostics.append(
                    EditDiagnostic(
                        artist_id=artist_id,
                        field=fk,
                        mode="sidecar",
                        reason=reason,
                    )
                )
            continue

        file_changes.setdefault(src_path, []).append((rec, dict(changes)))

    for src_path, items in file_changes.items():
        original_text = _read_exact_utf8(src_path)
        lines, starts = _build_line_offsets(original_text)
        try:
            tree = ast.parse(original_text, filename=str(src_path))
        except SyntaxError as exc:
            for rec, ch in items:
                sidecar_entries[rec.artist_id] = _make_sidecar_entry(rec, ch)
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

        # Map EVERY tracked artist from this file to its AST call span so shared calls
        # (including helpers containing ax.format(...) called for multiple axes) are
        # detected BEFORE mutating anything.
        all_call_owners: dict[tuple[int, int], list[str]] = {}
        format_field_owners: dict[tuple[tuple[int, int], str], list[str]] = {}
        all_artist_spans: dict[str, tuple[int, int]] = {}
        for any_rec in tracked_artists.values():
            if (
                any_rec.provenance is None
                or Path(any_rec.provenance.file_path) != src_path
            ):
                continue
            c_node, _, _ = _find_call_with_loop_flag(
                tree,
                any_rec.provenance.lineno,
                any_rec.provenance.col_offset,
                any_rec.call_method,
                end_lineno=any_rec.provenance.end_lineno,
                end_col_offset=any_rec.provenance.end_col_offset,
                kind=any_rec.kind,
                initial_props=any_rec.initial_props,
                custom_gid=any_rec.binding.get("custom_gid"),
            )
            if c_node is not None:
                c_sp = _node_char_span(lines, starts, c_node)
                all_artist_spans[any_rec.artist_id] = c_sp
                if any_rec.call_method == "format":
                    format_field_owners.setdefault((c_sp, any_rec.kind), []).append(
                        any_rec.artist_id
                    )
                else:
                    all_call_owners.setdefault(c_sp, []).append(any_rec.artist_id)

        span_edits: list[tuple[int, int, str]] = []
        call_insertions: dict[tuple[int, int], list[tuple[str, str]]] = {}
        applied_count = 0

        for rec, ch in items:
            assert rec.provenance is not None
            call, in_loop, fail_reason = _find_call_with_loop_flag(
                tree,
                rec.provenance.lineno,
                rec.provenance.col_offset,
                rec.call_method,
                end_lineno=rec.provenance.end_lineno,
                end_col_offset=rec.provenance.end_col_offset,
                kind=rec.kind,
                initial_props=rec.initial_props,
                custom_gid=rec.binding.get("custom_gid"),
            )
            if call is None:
                sidecar_entries[rec.artist_id] = _make_sidecar_entry(rec, ch)
                for fk in ch:
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason=fail_reason
                            or "Matching AST call not found; routed to tweaks sidecar.",
                        )
                    )
                continue

            call_span = _node_char_span(lines, starts, call)
            if in_loop:
                sidecar_entries[rec.artist_id] = _make_sidecar_entry(rec, ch)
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

            shared_call = (
                len(format_field_owners.get((call_span, rec.kind), ())) > 1
                if rec.call_method == "format"
                else len(all_call_owners.get(call_span, ())) > 1
            ) or count_callsite_owners(rec) > 1
            if shared_call:
                sidecar_entries[rec.artist_id] = _make_sidecar_entry(rec, ch)
                for fk in ch:
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason="Multiple artists share this callsite (helper called more than once); routed to tweaks sidecar.",
                        )
                    )
                continue

            has_star_kw = _call_has_star_kwargs(call)
            sidecar_bucket: dict[str, Any] = {}

            for fk, new_val in ch.items():
                if (
                    rec.kind == "annotate"
                    and fk == "xytext"
                    and rec.props.get("coord_space") == "custom"
                ):
                    sidecar_bucket[fk] = new_val
                    plan.diagnostics.append(
                        EditDiagnostic(
                            artist_id=rec.artist_id,
                            field=fk,
                            mode="sidecar",
                            reason="Annotation uses a non-invertible custom textcoords transform; routed to tweaks sidecar.",
                        )
                    )
                    continue

                if (
                    rec.kind in ("xlim", "ylim")
                    and fk == rec.kind
                    and rec.call_method != "format"
                ):
                    if len(call.args) == 2 and all(
                        _is_numeric_literal(a) for a in call.args
                    ):
                        s0, e0 = _node_char_span(lines, starts, call.args[0])
                        s1, e1 = _node_char_span(lines, starts, call.args[1])
                        span_edits.append((s0, e0, _format_number(float(new_val[0]))))
                        span_edits.append((s1, e1, _format_number(float(new_val[1]))))
                        applied_count += 1
                        source_written_fields.setdefault(rec.artist_id, set()).add(fk)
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
                        if expected_type == "pair" and isinstance(
                            val_node, (ast.Tuple, ast.List)
                        ):
                            # Replace pair elements individually so inline comments and multiline formatting survive!
                            s0, e0 = _node_char_span(lines, starts, val_node.elts[0])
                            s1, e1 = _node_char_span(lines, starts, val_node.elts[1])
                            span_edits.append(
                                (s0, e0, _format_number(float(new_val[0])))
                            )
                            span_edits.append(
                                (s1, e1, _format_number(float(new_val[1])))
                            )
                        else:
                            ns, ne = _node_char_span(lines, starts, val_node)
                            orig_frag = original_text[ns:ne]
                            repl = _format_value_for_field(fk, new_val, orig_frag)
                            span_edits.append((ns, ne, repl))
                        applied_count += 1
                        source_written_fields.setdefault(rec.artist_id, set()).add(fk)
                        source_written_values.setdefault(rec.artist_id, {})[fk] = (
                            new_val
                        )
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
                    if has_star_kw:
                        sidecar_bucket[fk] = new_val
                        plan.diagnostics.append(
                            EditDiagnostic(
                                artist_id=rec.artist_id,
                                field=fk,
                                mode="sidecar",
                                reason=f"Call uses **kwargs unpacking; inserting '{ins_kw}' could collide at runtime, routed to tweaks sidecar.",
                            )
                        )
                    else:
                        formatted_val = _format_value_for_field(fk, new_val)
                        call_insertions.setdefault(call_span, []).append(
                            (ins_kw, formatted_val)
                        )
                        applied_count += 1
                        source_written_fields.setdefault(rec.artist_id, set()).add(fk)
                        source_written_values.setdefault(rec.artist_id, {})[fk] = (
                            new_val
                        )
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
                sidecar_entries[rec.artist_id] = _make_sidecar_entry(
                    rec,
                    sidecar_bucket,
                    source_overrides=source_written_values.get(rec.artist_id),
                )

        for (c_start, c_end), kw_list in call_insertions.items():
            dedup: dict[str, str] = {}
            for k, v in kw_list:
                dedup[k] = v
            span_edits.append(
                _compute_kwarg_insertion_edit(
                    original_text, c_start, c_end, list(dedup.items())
                )
            )

        if span_edits:
            edits_asc = sorted(span_edits, key=lambda s: (s[0], s[1]))
            for idx_e in range(1, len(edits_asc)):
                if edits_asc[idx_e][0] < edits_asc[idx_e - 1][1]:
                    raise ValueError(
                        f"Overlapping source span edits detected in {src_path.name}"
                    )
            updated_text = original_text
            for s_pos, e_pos, repl in reversed(edits_asc):
                updated_text = updated_text[:s_pos] + repl + updated_text[e_pos:]
            ast.parse(updated_text, filename=str(src_path))
            new_lines, new_starts = _build_line_offsets(updated_text)
            updated_prov: dict[str, tuple[int, int | None, int | None, int | None]] = {}
            for aid, (cs, ce) in all_artist_spans.items():
                ns = _shift_char_offset(cs, edits_asc)
                ne = _shift_char_offset(ce, edits_asc)
                nl, nc = _char_to_ast_pos(new_lines, new_starts, ns)
                nel, nec = _char_to_ast_pos(new_lines, new_starts, ne)
                orig_rec = tracked_artists.get(aid)
                had_col = (
                    orig_rec is not None
                    and orig_rec.provenance is not None
                    and orig_rec.provenance.col_offset is not None
                )
                updated_prov[aid] = (
                    nl,
                    nc if had_col else None,
                    nel if had_col else None,
                    nec if had_col else None,
                )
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
                updated_provenance=updated_prov,
            )

    # Reconcile sidecar: load existing tweaks strictly (reject malformed JSON), prune
    # fields superseded by source rewrites, and merge any newly routed sidecar tweaks.
    sidecar_target = default_sidecar_path
    if sidecar_target is None and first_source_file is not None:
        sidecar_target = first_source_file.with_suffix(".tweaks.json")

    if sidecar_target is not None:
        assert_not_symlink(sidecar_target)
        existing_text = ""
        merged_tweaks: dict[str, dict[str, Any]] = {}
        sidecar_existed = sidecar_target.is_file()
        if sidecar_existed:
            existing_text = _read_exact_utf8(sidecar_target)
            try:
                parsed = json.loads(existing_text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Existing tweaks sidecar {sidecar_target.name} contains malformed JSON: {exc}"
                ) from exc
            if not isinstance(parsed, dict) or not isinstance(
                parsed.get("tweaks"), dict
            ):
                raise ValueError(
                    f"Existing tweaks sidecar {sidecar_target.name} has invalid schema (expected top-level 'tweaks' object)."
                )
            merged_tweaks = {
                str(k): dict(v)
                for k, v in parsed["tweaks"].items()
                if isinstance(v, dict)
            }

        original_tweaks = copy.deepcopy(merged_tweaks)
        all_aids = list(
            dict.fromkeys([*source_written_fields.keys(), *sidecar_entries.keys()])
        )
        # Resolve every artist's existing sidecar ownership once against the
        # immutable pre-save sidecar snapshot before mutating any entry or fingerprint.
        resolved_keys: dict[str, str | None] = {}
        claimed_existing: set[str] = set()
        for aid in all_aids:
            rec_for_aid = tracked_artists.get(aid)
            found_key = resolve_existing_sidecar_key(
                aid,
                rec_for_aid,
                _build_identity_fingerprint(rec_for_aid),
                original_tweaks,
            )
            if found_key is not None and found_key in claimed_existing:
                found_key = None
            if found_key is not None:
                claimed_existing.add(found_key)
            resolved_keys[aid] = found_key

        sidecar_dirty = False
        for aid in all_aids:
            rec_for_aid = tracked_artists.get(aid)
            target_key = resolved_keys.get(aid)
            prev = merged_tweaks.get(target_key) if target_key is not None else None
            written_keys = source_written_fields.get(aid, set())
            src_vals = source_written_values.get(aid)
            entry = sidecar_entries.get(aid)

            prev_changes = (
                dict(prev["changes"])
                if isinstance(prev, dict) and isinstance(prev.get("changes"), dict)
                else {}
            )
            merged_ch = {k: v for k, v in prev_changes.items() if k not in written_keys}
            if entry is not None and isinstance(entry.get("changes"), dict):
                merged_ch.update(entry["changes"])

            updated_match: dict[str, Any] | None = None
            if entry is not None and isinstance(entry.get("match"), dict):
                updated_match = entry["match"]
            elif rec_for_aid is not None and src_vals:
                updated_match = _build_identity_fingerprint(
                    rec_for_aid, source_overrides=src_vals
                )
            elif isinstance(prev, dict) and isinstance(prev.get("match"), dict):
                updated_match = prev["match"]

            if merged_ch:
                if target_key is None:
                    target_key = allocate_fresh_sidecar_key(aid, merged_tweaks)
                next_ent: dict[str, Any] = {
                    "kind": (entry.get("kind") if entry else None)
                    or (prev.get("kind") if isinstance(prev, dict) else None),
                    "axes_id": (
                        entry["axes_id"]
                        if entry is not None and entry.get("axes_id") is not None
                        else (prev.get("axes_id") if isinstance(prev, dict) else None)
                    ),
                    "changes": merged_ch,
                }
                binding_val = (entry.get("binding") if entry else None) or (
                    prev.get("binding") if isinstance(prev, dict) else None
                )
                if binding_val is not None:
                    next_ent["binding"] = binding_val
                if updated_match is not None:
                    next_ent["match"] = updated_match
                if prev != next_ent or entry is not None:
                    sidecar_dirty = True
                merged_tweaks[target_key] = next_ent
                plan.sidecar_key_updates[aid] = target_key
            else:
                if target_key is not None and target_key in merged_tweaks:
                    merged_tweaks.pop(target_key, None)
                    sidecar_dirty = True
                if target_key is not None or (
                    rec_for_aid is not None and "sidecar_key" in rec_for_aid.binding
                ):
                    plan.sidecar_key_updates[aid] = None

        if sidecar_dirty:
            plan.sidecar_path = sidecar_target
            eol = "\r\n" if "\r\n" in existing_text else "\n"
            sidecar_payload = {
                "schema_version": 1,
                "tweaks": dict(sorted(merged_tweaks.items())),
            }
            updated_sidecar = (
                json.dumps(sidecar_payload, indent=2, sort_keys=True).replace("\n", eol)
                + eol
            )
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
