"""AST span helpers, literal validators, call disambiguation, and tokenize kwarg insertion."""

from __future__ import annotations

import ast
import io
import logging
import math
import tokenize
from typing import Any

_LOGGER = logging.getLogger("plotato")

_LOOP_NODES = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


def _build_line_offsets(source: str) -> tuple[list[str], list[int]]:
    """Return ``(lines_with_ends, line_start_char_offsets)`` for ``source``."""
    lines = source.splitlines(keepends=True)
    starts: list[int] = []
    pos = 0
    for ln in lines:
        starts.append(pos)
        pos += len(ln)
    return (lines, starts)


def _ast_pos_to_char(
    lines: list[str], starts: list[int], lineno: int, col_bytes: int
) -> int:
    """Convert 1-indexed AST ``(lineno, utf8_byte_col)`` to Python string char index."""
    idx = max(0, min(len(lines) - 1, int(lineno) - 1))
    line_bytes = lines[idx].encode("utf-8")
    char_col = len(line_bytes[: max(0, int(col_bytes))].decode("utf-8"))
    return starts[idx] + char_col


def _char_to_ast_pos(
    lines: list[str], starts: list[int], char_pos: int
) -> tuple[int, int]:
    """Convert a Python string char index back to 1-indexed AST ``(lineno, utf8_byte_col)``."""
    if not lines:
        return (1, 0)
    clamped = max(0, char_pos)
    lo, hi = 0, len(starts) - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if starts[mid] <= clamped:
            lo = mid
        else:
            hi = mid - 1
    col_chars = clamped - starts[lo]
    col_bytes = len(lines[lo][:col_chars].encode("utf-8"))
    return (lo + 1, col_bytes)


def _node_char_span(
    lines: list[str], starts: list[int], node: ast.AST
) -> tuple[int, int]:
    """Return ``(start_char, end_char)`` for an AST node."""
    start = _ast_pos_to_char(
        lines, starts, getattr(node, "lineno"), getattr(node, "col_offset")
    )
    end = _ast_pos_to_char(
        lines, starts, getattr(node, "end_lineno"), getattr(node, "end_col_offset")
    )
    return (start, end)


def _is_numeric_literal(node: ast.AST) -> bool:
    if isinstance(node, ast.Constant):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        return _is_numeric_literal(node.operand)
    return False


def _eval_numeric_literal(node: ast.AST) -> float | None:
    if not _is_numeric_literal(node):
        return None
    try:
        return float(ast.literal_eval(node))
    except (ValueError, TypeError):
        return None


def _is_string_literal(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _is_numeric_pair_literal(node: ast.AST) -> bool:
    return (
        isinstance(node, (ast.Tuple, ast.List))
        and len(node.elts) == 2
        and all(_is_numeric_literal(e) for e in node.elts)
    )


def _call_has_star_kwargs(call: ast.Call) -> bool:
    return any(kw.arg is None for kw in call.keywords)


def _format_number(val: float) -> str:
    """Format a finite float as an exact round-trip Python numeric literal."""
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"Cannot format non-finite number: {val!r}")
    if fval == 0.0:
        return "0.0"
    return repr(fval)


def _format_string_like(new_text: str, original_span: str | None = None) -> str:
    """Format a Python string literal preserving quote style when possible."""
    quote = '"'
    is_raw = False
    if original_span:
        stripped = original_span.strip()
        prefix = ""
        idx = 0
        while idx < len(stripped) and stripped[idx] in "rRbBuUfF":
            prefix += stripped[idx]
            idx += 1
        if idx < len(stripped) and stripped[idx] in ("'", '"'):
            quote = stripped[idx]
        if "r" in prefix.lower() and "\\" in new_text and not new_text.endswith("\\"):
            is_raw = True
    if is_raw and quote not in new_text and "\n" not in new_text:
        cand = f"r{quote}{new_text}{quote}"
        try:
            if ast.literal_eval(cand) == new_text:
                return cand
        except (SyntaxError, ValueError) as exc:
            _LOGGER.debug(
                "Raw string literal fallback failed for %r: %s", new_text, exc
            )
    escaped = (
        new_text.replace("\\", "\\\\")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    if quote == "'":
        escaped = escaped.replace("'", "\\'")
        return f"'{escaped}'"
    escaped = escaped.replace('"', '\\"')
    return f'"{escaped}"'


def _format_pair_like(vals: list[float], original_span: str | None = None) -> str:
    a, b = _format_number(vals[0]), _format_number(vals[1])
    if original_span and original_span.strip().startswith("["):
        return f"[{a}, {b}]"
    return f"({a}, {b})"


def _format_value_for_field(
    field_name: str, val: Any, original_span: str | None = None
) -> str:
    if field_name in ("x", "y", "fontsize"):
        return _format_number(float(val))
    if field_name in ("xy", "xytext", "xlim", "ylim"):
        return _format_pair_like([float(val[0]), float(val[1])], original_span)
    return _format_string_like(str(val), original_span)


def _call_method_name(call: ast.Call) -> str | None:
    if isinstance(call.func, ast.Attribute):
        return call.func.attr
    if isinstance(call.func, ast.Name):
        return call.func.id
    return None


def _call_match_state(
    call: ast.Call,
    kind: str,
    call_method: str,
    initial_props: dict[str, Any] | None,
    custom_gid: str | None,
) -> str:
    """Classify a candidate call as ``"disproved"``, ``"matched"``, or ``"unknown"``.

    Dynamic (non-literal) arguments are treated as ``"unknown"``, never as
    disproved, so a dynamic branch on the same line as a literal branch is
    never silently eliminated.
    """
    matched_count = 0
    if custom_gid is not None:
        gid_kw = _find_kwarg(call, ("gid",))
        if gid_kw is None:
            if not _call_has_star_kwargs(call):
                return "disproved"
        elif _is_string_literal(gid_kw.value):
            if str(getattr(gid_kw.value, "value")) != custom_gid:
                return "disproved"
            matched_count += 1
    else:
        gid_kw = _find_kwarg(call, ("gid",))
        if gid_kw is not None and _is_string_literal(gid_kw.value):
            return "disproved"

    if not initial_props:
        return "matched" if matched_count > 0 else "unknown"

    if "text" in initial_props and isinstance(initial_props["text"], str):
        node, _, etype = _resolve_field_binding(call, kind, call_method, "text")
        if node is not None and etype == "string" and _is_string_literal(node):
            if str(getattr(node, "value")) != initial_props["text"]:
                return "disproved"
            matched_count += 1

    for num_field in ("x", "y"):
        if num_field in initial_props and isinstance(
            initial_props[num_field], (int, float)
        ):
            node, _, etype = _resolve_field_binding(call, kind, call_method, num_field)
            if node is not None and etype == "number":
                lit = _eval_numeric_literal(node)
                if lit is not None:
                    if abs(lit - float(initial_props[num_field])) > 1e-6:
                        return "disproved"
                    matched_count += 1

    for pair_field in ("xytext", "xlim", "ylim"):
        pair_val = initial_props.get(pair_field)
        if isinstance(pair_val, (list, tuple)) and len(pair_val) == 2:
            node, _, etype = _resolve_field_binding(call, kind, call_method, pair_field)
            if (
                node is not None
                and etype == "pair"
                and isinstance(node, (ast.Tuple, ast.List))
                and len(node.elts) == 2
            ):
                lit0 = _eval_numeric_literal(node.elts[0])
                lit1 = _eval_numeric_literal(node.elts[1])
                if lit0 is not None and abs(lit0 - float(pair_val[0])) > 1e-6:
                    return "disproved"
                if lit1 is not None and abs(lit1 - float(pair_val[1])) > 1e-6:
                    return "disproved"
                if lit0 is not None and lit1 is not None:
                    matched_count += 1

    if "loc" in initial_props and isinstance(initial_props["loc"], str):
        node, _, etype = _resolve_field_binding(call, kind, call_method, "loc")
        if node is not None and etype == "string" and _is_string_literal(node):
            if (
                str(getattr(node, "value")).strip().lower()
                != initial_props["loc"].strip().lower()
            ):
                return "disproved"
            matched_count += 1

    return "matched" if matched_count > 0 else "unknown"


def _find_call_with_loop_flag(
    tree: ast.AST,
    lineno: int,
    col_offset: int | None,
    expected_method: str,
    *,
    end_lineno: int | None = None,
    end_col_offset: int | None = None,
    kind: str = "",
    initial_props: dict[str, Any] | None = None,
    custom_gid: str | None = None,
) -> tuple[ast.Call | None, bool, str | None]:
    """Locate the unique AST ``Call`` at provenance without guessing across shared-line calls.

    Returns ``(call_or_none, in_loop, failure_reason)``.
    """
    candidates: list[tuple[ast.Call, bool]] = []

    def _visit(node: ast.AST, in_loop: bool) -> None:
        now_in_loop = in_loop or isinstance(node, _LOOP_NODES)
        if isinstance(node, ast.Call):
            n_start = getattr(node, "lineno", -1)
            n_end = getattr(node, "end_lineno", n_start)
            m_name = _call_method_name(node)
            name_ok = (m_name == expected_method) or (
                expected_method == "set_title" and m_name == "format"
            )
            if n_start <= lineno <= n_end and name_ok:
                candidates.append((node, now_in_loop))
        for child in ast.iter_child_nodes(node):
            _visit(child, now_in_loop)

    _visit(tree, False)
    if not candidates:
        return (
            None,
            False,
            "Matching AST call not found at captured line; routed to tweaks sidecar.",
        )

    if col_offset is not None:
        # 1. Exact start-position match (or exact func attribute col match)
        exact = [
            (c, lp)
            for c, lp in candidates
            if getattr(c, "lineno", -1) == lineno
            and (
                getattr(c, "col_offset", -1) == col_offset
                or getattr(c.func, "col_offset", -1) == col_offset
            )
        ]
        if len(exact) == 1:
            return (exact[0][0], exact[0][1], None)
        if len(exact) > 1 and end_col_offset is not None:
            narrowed = [
                (c, lp)
                for c, lp in exact
                if getattr(c, "end_col_offset", -1) == end_col_offset
                and (end_lineno is None or getattr(c, "end_lineno", -1) == end_lineno)
            ]
            if len(narrowed) == 1:
                return (narrowed[0][0], narrowed[0][1], None)
        # 2. Enclosing span match strictly containing (lineno, col_offset)
        enclosing = []
        for c, lp in candidates:
            cs = (getattr(c, "lineno", 0), getattr(c, "col_offset", 0))
            ce = (getattr(c, "end_lineno", cs[0]), getattr(c, "end_col_offset", cs[1]))
            pt = (lineno, col_offset)
            if cs <= pt <= ce:
                enclosing.append((c, lp))
        if len(enclosing) == 1:
            return (enclosing[0][0], enclosing[0][1], None)
        if len(enclosing) > 1:
            # Prefer innermost enclosing call only if unique
            enclosing.sort(
                key=lambda item: (
                    getattr(item[0], "end_lineno", 0) - getattr(item[0], "lineno", 0),
                    getattr(item[0], "end_col_offset", 0)
                    - getattr(item[0], "col_offset", 0),
                )
            )
            c0 = enclosing[0][0]
            c1 = enclosing[1][0]
            if (
                getattr(c0, "lineno", 0),
                getattr(c0, "col_offset", 0),
                getattr(c0, "end_lineno", 0),
                getattr(c0, "end_col_offset", 0),
            ) != (
                getattr(c1, "lineno", 0),
                getattr(c1, "col_offset", 0),
                getattr(c1, "end_lineno", 0),
                getattr(c1, "end_col_offset", 0),
            ):
                return (enclosing[0][0], enclosing[0][1], None)
        return (
            None,
            False,
            "Captured call span did not uniquely match a single call (source may have shifted); routed to tweaks sidecar.",
        )

    # Missing column info (Python 3.10 or debug ranges disabled):
    if len(candidates) == 1:
        return (candidates[0][0], candidates[0][1], None)

    # Every competing candidate must be affirmatively disproved; dynamic/unknown
    # calls on the same line (e.g. conditional expressions) remain viable and
    # force a safe tweaks-sidecar fallback.
    viable = []
    for c, lp in candidates:
        st = _call_match_state(c, kind, expected_method, initial_props, custom_gid)
        if st != "disproved":
            viable.append((c, lp, st))
    if len(viable) == 1 and viable[0][2] == "matched":
        return (viable[0][0], viable[0][1], None)
    return (
        None,
        False,
        "Multiple calls share this line without column provenance and competing calls could not be ruled out; routed to tweaks sidecar.",
    )


def _find_kwarg(call: ast.Call, names: tuple[str, ...]) -> ast.keyword | None:
    for kw in call.keywords:
        if kw.arg in names:
            return kw
    return None


def _resolve_field_binding(
    call: ast.Call,
    kind: str,
    call_method: str,
    field_name: str,
) -> tuple[ast.AST | None, str | None, str]:
    """Return ``(existing_value_node, insert_kwarg_name, expected_type)`` for ``field_name``."""
    if call_method == "format":
        if field_name == "text" and kind in ("title", "xlabel", "ylabel"):
            kw = _find_kwarg(call, (kind,))
            return (kw.value if kw else None, kind, "string")
        if field_name in ("xlim", "ylim") and kind == field_name:
            kw = _find_kwarg(call, (field_name,))
            return (kw.value if kw else None, field_name, "pair")
        if field_name == "color" and kind == "title":
            kw = _find_kwarg(call, ("titlecolor", "title_color"))
            return (kw.value if kw else None, "titlecolor", "string")
        return (None, None, "unsupported")

    if kind == "text":
        if field_name == "x":
            kw = _find_kwarg(call, ("x",))
            if kw is not None:
                return (kw.value, "x", "number")
            if len(call.args) >= 1:
                return (call.args[0], "x", "number")
            return (None, "x", "number")
        if field_name == "y":
            kw = _find_kwarg(call, ("y",))
            if kw is not None:
                return (kw.value, "y", "number")
            if len(call.args) >= 2:
                return (call.args[1], "y", "number")
            return (None, "y", "number")
        if field_name == "text":
            kw = _find_kwarg(call, ("s",))
            if kw is not None:
                return (kw.value, "s", "string")
            if len(call.args) >= 3:
                return (call.args[2], "s", "string")
            return (None, "s", "string")
        if field_name == "fontsize":
            kw = _find_kwarg(call, ("fontsize", "font_size", "size"))
            return (kw.value if kw else None, "fontsize", "number")
        if field_name == "color":
            kw = _find_kwarg(call, ("color", "c"))
            return (kw.value if kw else None, "color", "string")
        if field_name == "ha":
            kw = _find_kwarg(call, ("ha", "horizontalalignment", "align"))
            return (kw.value if kw else None, "ha", "string")
        if field_name == "va":
            kw = _find_kwarg(call, ("va", "verticalalignment"))
            return (kw.value if kw else None, "va", "string")

    elif kind == "annotate":
        if field_name == "text":
            kw = _find_kwarg(call, ("text",))
            if kw is not None:
                return (kw.value, "text", "string")
            if len(call.args) >= 1:
                return (call.args[0], "text", "string")
            return (None, "text", "string")
        if field_name == "xy":
            kw = _find_kwarg(call, ("xy",))
            if kw is not None:
                return (kw.value, "xy", "pair")
            if len(call.args) >= 2:
                return (call.args[1], "xy", "pair")
            return (None, "xy", "pair")
        if field_name == "xytext":
            kw = _find_kwarg(call, ("xytext",))
            if kw is not None:
                return (kw.value, "xytext", "pair")
            if len(call.args) >= 3:
                return (call.args[2], "xytext", "pair")
            return (None, "xytext", "pair")
        if field_name == "fontsize":
            kw = _find_kwarg(call, ("fontsize", "font_size", "size"))
            return (kw.value if kw else None, "fontsize", "number")
        if field_name == "color":
            kw = _find_kwarg(call, ("color",))
            return (kw.value if kw else None, "color", "string")
        if field_name == "ha":
            kw = _find_kwarg(call, ("ha", "horizontalalignment", "align"))
            return (kw.value if kw else None, "ha", "string")
        if field_name == "va":
            kw = _find_kwarg(call, ("va", "verticalalignment"))
            return (kw.value if kw else None, "va", "string")

    elif kind == "title":
        if field_name == "text":
            kw = _find_kwarg(call, ("label",))
            if kw is not None:
                return (kw.value, "label", "string")
            if len(call.args) >= 1:
                return (call.args[0], "label", "string")
            return (None, "label", "string")
        if field_name == "fontsize":
            kw = _find_kwarg(call, ("fontsize", "size"))
            return (kw.value if kw else None, "fontsize", "number")
        if field_name == "color":
            kw = _find_kwarg(call, ("color",))
            return (kw.value if kw else None, "color", "string")

    elif kind in ("xlabel", "ylabel"):
        if field_name == "text":
            kw = _find_kwarg(call, (kind,))
            if kw is not None:
                return (kw.value, kind, "string")
            if len(call.args) >= 1:
                return (call.args[0], kind, "string")
            return (None, kind, "string")
        if field_name == "fontsize":
            kw = _find_kwarg(call, ("fontsize", "size"))
            return (kw.value if kw else None, "fontsize", "number")
        if field_name == "color":
            kw = _find_kwarg(call, ("color",))
            return (kw.value if kw else None, "color", "string")
        if field_name == "x" and kind == "xlabel":
            kw = _find_kwarg(call, ("x",))
            return (kw.value if kw else None, "x", "number")
        if field_name == "y" and kind == "ylabel":
            kw = _find_kwarg(call, ("y",))
            return (kw.value if kw else None, "y", "number")

    elif kind == "suptitle":
        if field_name == "text":
            kw = _find_kwarg(call, ("title",))
            if kw is not None:
                return (kw.value, "title", "string")
            if len(call.args) >= 1:
                return (call.args[0], "title", "string")
            return (None, "title", "string")
        if field_name in ("x", "y", "fontsize"):
            names = ("fontsize", "size") if field_name == "fontsize" else (field_name,)
            kw = _find_kwarg(call, names)
            return (kw.value if kw else None, field_name, "number")
        if field_name in ("color", "ha", "va"):
            names = (
                ("color", "c")
                if field_name == "color"
                else (
                    ("ha", "horizontalalignment")
                    if field_name == "ha"
                    else ("va", "verticalalignment")
                )
            )
            kw = _find_kwarg(call, names)
            return (kw.value if kw else None, field_name, "string")

    elif kind == "legend":
        if field_name == "loc":
            kw = _find_kwarg(call, ("loc",))
            if kw is not None:
                return (kw.value, "loc", "string")
            if len(call.args) == 1 and _is_string_literal(call.args[0]):
                return (call.args[0], "loc", "string")
            return (None, "loc", "string")
        if field_name == "title":
            kw = _find_kwarg(call, ("title",))
            return (kw.value if kw else None, "title", "string")
        if field_name == "fontsize":
            kw = _find_kwarg(call, ("fontsize",))
            return (kw.value if kw else None, "fontsize", "number")

    elif kind in ("xlim", "ylim") and field_name == kind:
        if len(call.args) == 1 and _is_numeric_pair_literal(call.args[0]):
            return (call.args[0], None, "pair")
        return (None, None, "pair")

    return (None, None, "unsupported")


def _compute_kwarg_insertion_edit(
    source: str,
    call_start: int,
    call_end: int,
    new_kwargs: list[tuple[str, str]],
) -> tuple[int, int, str]:
    """Use ``tokenize`` on the call span to insert kwargs cleanly before the closing ``)``."""
    call_text = source[call_start:call_end]
    eol = "\r\n" if "\r\n" in source else "\n"
    c_lines, c_starts = _build_line_offsets(call_text)
    tokens = list(tokenize.generate_tokens(io.StringIO(call_text).readline))

    depth = 0
    open_idx = -1
    close_idx = -1
    for i, tok in enumerate(tokens):
        if tok.type == tokenize.OP:
            if tok.string == "(":
                if depth == 0:
                    open_idx = i
                depth += 1
            elif tok.string == ")":
                depth -= 1
                if depth == 0:
                    close_idx = i
    if open_idx < 0 or close_idx < 0:
        raise ValueError("Unable to locate call parentheses for keyword insertion")

    ignored = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.COMMENT,
        tokenize.ENDMARKER,
        tokenize.INDENT,
        tokenize.DEDENT,
    }
    last_meaningful: tokenize.TokenInfo | None = None
    for tok in reversed(tokens[open_idx + 1 : close_idx]):
        if tok.type not in ignored:
            last_meaningful = tok
            break

    close_tok = tokens[close_idx]
    close_offset = c_starts[close_tok.start[0] - 1] + close_tok.start[1]
    kw_strs = [f"{k}={v}" for k, v in new_kwargs]

    if last_meaningful is None:
        ins_pos = call_start + close_offset
        return (ins_pos, ins_pos, ", ".join(kw_strs))

    lm_end = c_starts[last_meaningful.end[0] - 1] + last_meaningful.end[1]
    is_multiline = close_tok.start[0] > last_meaningful.end[0]
    has_trailing_comma = (
        last_meaningful.type == tokenize.OP and last_meaningful.string == ","
    )

    if is_multiline:
        arg_line = c_lines[last_meaningful.start[0] - 1]
        indent = arg_line[: len(arg_line) - len(arg_line.lstrip(" \t"))]
        if not indent:
            indent = "    "
        joined = "".join(f"{eol}{indent}{s}," for s in kw_strs)
        end_line_idx = last_meaningful.end[0] - 1
        end_line_text = c_lines[end_line_idx]
        line_no_nl = end_line_text.rstrip("\r\n")
        eol_offset = c_starts[end_line_idx] + len(line_no_nl)
        if has_trailing_comma:
            ins_pos = call_start + eol_offset
            return (ins_pos, ins_pos, joined)
        rest_of_line = call_text[lm_end:eol_offset]
        ins_pos = call_start + lm_end
        return (ins_pos, call_start + eol_offset, f",{rest_of_line}{joined}")

    prefix = " " if has_trailing_comma else ", "
    ins_pos = call_start + lm_end
    return (ins_pos, ins_pos, f"{prefix}{', '.join(kw_strs)}")


def _is_valid_literal_for_type(node: ast.AST, expected_type: str) -> bool:
    if expected_type == "number":
        return _is_numeric_literal(node)
    if expected_type == "string":
        return _is_string_literal(node)
    if expected_type == "pair":
        return _is_numeric_pair_literal(node)
    return False
