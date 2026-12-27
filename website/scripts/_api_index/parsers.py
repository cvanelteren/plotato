"""Structured docstring, signature, AST delegation, and multi-language parsers for API indexing."""

from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import inspect
import re
import textwrap
from pathlib import Path
from typing import Any

SPHINX_ROLE_RE = re.compile(r":(?:[a-zA-Z0-9_]+:)?([a-zA-Z0-9_-]+):`([^`]+)`")
RST_DOUBLE_BACKTICK_RE = re.compile(r"(?<!`)``([^`]+)``(?!`)")

_PYTHON_BUILTINS = frozenset(dir(builtins))

_NUMPY_SECTIONS: dict[str, str] = {
    "parameters": "parameters",
    "other parameters": "parameters",
    "keyword arguments": "parameters",
    "args": "parameters",
    "arguments": "parameters",
    "returns": "returns",
    "yields": "yields",
    "raises": "raises",
    "notes": "notes",
    "warnings": "notes",
    "example": "examples",
    "examples": "examples",
    "see also": "see_also",
    "attributes": "attributes",
}

_GOOGLE_SECTION_RE = re.compile(
    r"^(Args|Arguments|Parameters|Other Parameters|Keyword Args|Keyword Arguments|"
    r"Returns|Yields|Raises|Notes|Warnings|Example|Examples|See Also|Attributes)\s*:\s*$"
)

_NUMPY_PARAM_HEADER_RE = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)\s*:\s*(.*)$"
)
_NUMPY_UNTYPED_PARAM_RE = re.compile(r"^(\*{0,2}[A-Za-z_]\w*)\s*$")
_GOOGLE_PARAM_RE = re.compile(
    r"^(\*{0,2}[A-Za-z_]\w*(?:\s*,\s*\*{0,2}[A-Za-z_]\w*)*)"
    r"(?:\s*\(([^)]+)\))?\s*:\s*(.*)$"
)
_SPHINX_PARAM_RE = re.compile(
    r"^:param\s+(?:([^:]+?)\s+)?(\*{0,2}[A-Za-z_]\w*)\s*:\s*(.*)$"
)
_SPHINX_TYPE_RE = re.compile(r"^:type\s+(\*{0,2}[A-Za-z_]\w*)\s*:\s*(.*)$")
_SPHINX_RETURNS_RE = re.compile(r"^:returns?\s*:\s*(.*)$")
_SPHINX_RTYPE_RE = re.compile(r"^:rtype\s*:\s*(.*)$")
_SPHINX_RAISES_RE = re.compile(r"^:raises?\s+([^:]+?)\s*:\s*(.*)$")

_STUB_EXAMPLE_MARKERS = (
    "result = plt.",
    "/* Call plotato_",
    "/* ... */",
    "(ax, ...)",
)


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
        explicit = re.match(r"^(.*?)\s*<([^>]+)>$", body)
        if explicit:
            label = explicit.group(1).strip() or explicit.group(2).strip()
        elif body.startswith("~"):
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


def clean_summary(text: str, max_len: int = 180) -> str:
    """Produce a clean single-sentence summary without harsh mid-word truncation."""
    cleaned = clean_rst_inline(" ".join(text.split())).strip()
    if len(cleaned) <= max_len:
        return cleaned
    # Prefer stopping at the end of the first sentence if it fits reasonably
    m_sent = re.search(r"\.\s+(?=[A-Z`])", cleaned)
    if m_sent and 24 <= m_sent.start() + 1 <= max_len:
        return cleaned[: m_sent.start() + 1]
    cut = cleaned[:max_len].rsplit(" ", 1)[0].rstrip(" ,;:-")
    # Avoid leaving an unclosed backtick
    if cut.count("`") % 2 == 1:
        cut = cut.rsplit("`", 1)[0].rstrip(" ,;:-")
    return cut


def clean_doc_param_type(raw_type: str, has_default: bool = False) -> str:
    """Clean a NumPy/Google parameter type string for display in API metadata."""
    t = clean_rst_inline(raw_type.strip())
    if not t:
        return ""
    if has_default:
        t = re.sub(
            r",?\s*default(?:s\s+to|\s*[:=]|\s+)[^,]+$", "", t, flags=re.IGNORECASE
        ).strip()
    t = re.sub(r",\s*optional\s*$", "", t, flags=re.IGNORECASE).strip()
    if len(t) > 76:
        cut = t[:76].rsplit(" ", 1)[0].rstrip(" ,;")
        if cut.count("`") % 2 == 1:
            cut = cut.rsplit("`", 1)[0].rstrip(" ,;")
        return cut
    return t


def _join_prose_block(lines: list[str]) -> str:
    """Join a block of lines preserving paragraph breaks and numbered/bulleted lists."""
    out_paragraphs: list[str] = []
    cur: list[str] = []
    list_item_re = re.compile(r"^(?:\d+\.\s+|[-*]\s+)")

    def _flush() -> None:
        if cur:
            out_paragraphs.append(" ".join(cur))
            cur.clear()

    for raw in lines:
        s = raw.strip()
        if not s:
            _flush()
            continue
        if list_item_re.match(s):
            _flush()
            cur.append(s)
        else:
            cur.append(s)
    _flush()
    return "\n\n".join(out_paragraphs).strip()


def _extract_python_example_code(lines: list[str]) -> str:
    """Extract clean runnable Python code from a NumPy/Google Examples section."""
    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return ""

    # 1. Fenced code block (```python ... ```)
    joined = textwrap.dedent("\n".join(lines)).strip()
    m_fence = re.search(
        r"```(?:python|py)?\s*\n([\s\S]*?)```",
        joined,
        flags=re.IGNORECASE,
    )
    if m_fence:
        return textwrap.dedent(m_fence.group(1)).strip()

    # 2. Doctest block (>>> / ...)
    has_doctest = any(ln.lstrip().startswith(">>>") for ln in non_empty)
    if has_doctest:
        code_lines: list[str] = []
        in_block = False
        for raw in lines:
            stripped = raw.lstrip()
            if stripped.startswith(">>>"):
                in_block = True
                code_lines.append(
                    stripped[4:] if stripped.startswith(">>> ") else stripped[3:]
                )
            elif stripped.startswith("..."):
                if in_block:
                    code_lines.append(
                        stripped[4:] if stripped.startswith("... ") else stripped[3:]
                    )
            elif not stripped:
                if in_block and code_lines and code_lines[-1] != "":
                    code_lines.append("")
            else:
                # Output line or prose between doctest statements
                in_block = False
        return "\n".join(code_lines).strip()

    # 3. Indented reST code-block directive (.. code-block:: python)
    if ".. code-block::" in joined:
        after = joined.split(".. code-block::", 1)[1]
        after_lines = after.splitlines()[1:]
        return textwrap.dedent("\n".join(after_lines)).strip()

    # 4. Plain code lines
    return joined


def _unbound_python_names(code: str) -> set[str]:
    """Return top-level variable names loaded in Python code without being defined or imported."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"<syntax-error>"}

    defined: set[str] = set(_PYTHON_BUILTINS)
    loaded: set[str] = set()

    def _collect_targets(target: ast.AST) -> None:
        if isinstance(target, ast.Name):
            defined.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _collect_targets(elt)
        elif isinstance(target, ast.Starred):
            _collect_targets(target.value)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                defined.add((alias.asname or alias.name).split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    defined.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                _collect_targets(tgt)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor)):
            _collect_targets(node.target)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_targets(item.optional_vars)
        elif isinstance(node, ast.comprehension):
            _collect_targets(node.target)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif isinstance(node, ast.Lambda):
            for arg in (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            ):
                defined.add(arg.arg)
            if node.args.vararg:
                defined.add(node.args.vararg.arg)
            if node.args.kwarg:
                defined.add(node.args.kwarg.arg)
        elif (
            isinstance(node, ast.ClassDef)
            or isinstance(node, ast.ExceptHandler)
            and node.name
        ):
            defined.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _collect_targets(node.target)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            loaded.add(node.id)

    return loaded - defined


def is_self_contained_python_example(code: str) -> bool:
    """Return True when a Python example is self-contained, syntactically valid, and >= 4 lines."""
    if not code or not code.strip():
        return False
    if any(tok in code for tok in _STUB_EXAMPLE_MARKERS):
        return False
    exec_lines = [
        ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")
    ]
    if len(exec_lines) < 4:
        return False
    if "import plotato" not in code and "from plotato" not in code:
        return False
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    # Reject placeholder ellipsis calls like foo(...)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value is Ellipsis:
            return False
    return len(_unbound_python_names(code)) == 0


def is_autogen_stub_example(code: str, lang: str = "python") -> bool:
    """Return True when an example looks like an auto-generated placeholder stub."""
    if not code or not code.strip():
        return True
    if any(tok in code for tok in _STUB_EXAMPLE_MARKERS):
        return True
    exec_lines = [
        ln
        for ln in code.splitlines()
        if ln.strip() and not ln.strip().startswith(("#", "//", "/*"))
    ]
    if len(exec_lines) < 4:
        return True
    if lang == "python":
        if "import plotato" not in code and "from plotato" not in code:
            return True
        if _unbound_python_names(code):
            return True
    return False


def _parse_param_section(
    lines: list[str],
    *,
    google_style: bool,
) -> tuple[dict[str, str], dict[str, str]]:
    """Parse a NumPy or Google Parameters/Args section into (param_docs, param_types)."""
    param_docs: dict[str, str] = {}
    param_types: dict[str, str] = {}
    if not lines:
        return param_docs, param_types

    dedented = textwrap.dedent("\n".join(lines)).splitlines()
    cur_names: list[str] = []
    cur_body: list[str] = []

    def _flush() -> None:
        if not cur_names:
            return
        desc = clean_rst_inline(_join_prose_block(cur_body))
        for nm in cur_names:
            if desc:
                param_docs[nm] = desc
            else:
                param_docs.setdefault(nm, "")
        cur_names.clear()
        cur_body.clear()

    if google_style:
        for raw in dedented:
            if raw and not raw[0].isspace():
                m = _GOOGLE_PARAM_RE.match(raw.strip())
                if m:
                    _flush()
                    raw_names = [
                        n.strip().lstrip("*")
                        for n in m.group(1).split(",")
                        if n.strip()
                    ]
                    ptype = (m.group(2) or "").strip()
                    first_desc = m.group(3).strip()
                    cur_names = raw_names
                    if ptype:
                        for nm in cur_names:
                            param_types[nm] = clean_rst_inline(ptype)
                    if first_desc:
                        cur_body.append(first_desc)
                    continue
            if cur_names:
                cur_body.append(raw)
        _flush()
        return param_docs, param_types

    # NumPy style
    for idx, raw in enumerate(dedented):
        if raw and not raw[0].isspace():
            s = raw.strip()
            m_typed = _NUMPY_PARAM_HEADER_RE.match(s)
            if m_typed:
                _flush()
                raw_names = [
                    n.strip().lstrip("*")
                    for n in m_typed.group(1).split(",")
                    if n.strip()
                ]
                ptype = m_typed.group(2).strip()
                cur_names = raw_names
                if ptype:
                    for nm in cur_names:
                        param_types[nm] = clean_rst_inline(ptype)
                continue
            m_untyped = _NUMPY_UNTYPED_PARAM_RE.match(s)
            if m_untyped:
                # Confirm next non-empty line is indented (so prose isn't misread as a param)
                next_indented = False
                for nxt in dedented[idx + 1 :]:
                    if nxt.strip():
                        next_indented = nxt[0].isspace()
                        break
                if next_indented:
                    _flush()
                    cur_names = [m_untyped.group(1).lstrip("*")]
                    continue
        if cur_names:
            cur_body.append(raw)
    _flush()
    return param_docs, param_types


def _parse_raises_section(
    lines: list[str], *, google_style: bool
) -> list[dict[str, str]]:
    """Parse NumPy or Google Raises section into [{'type': ..., 'desc': ...}]."""
    if not lines:
        return []
    dedented = textwrap.dedent("\n".join(lines)).splitlines()
    items: list[dict[str, str]] = []
    cur_type = ""
    cur_body: list[str] = []

    def _flush() -> None:
        if cur_type:
            items.append(
                {
                    "type": clean_rst_inline(cur_type),
                    "desc": clean_rst_inline(_join_prose_block(cur_body)),
                }
            )

    for raw in dedented:
        if raw and not raw[0].isspace():
            s = raw.strip()
            if google_style and ":" in s:
                _flush()
                cur_type, first = s.split(":", 1)
                cur_type = cur_type.strip()
                cur_body = [first.strip()] if first.strip() else []
                continue
            _flush()
            if ":" in s:
                t, first = s.split(":", 1)
                cur_type = t.strip()
                cur_body = [first.strip()] if first.strip() else []
            else:
                cur_type = s
                cur_body = []
        elif cur_type:
            cur_body.append(raw)
    _flush()
    return [it for it in items if it["type"] or it["desc"]]


def _parse_attributes_section(
    lines: list[str], *, google_style: bool
) -> list[dict[str, str]]:
    """Parse NumPy or Google Attributes section into [{'name', 'type', 'desc'}]."""
    pdocs, ptypes = _parse_param_section(lines, google_style=google_style)
    out: list[dict[str, str]] = []
    for nm, desc in pdocs.items():
        out.append({"name": nm, "type": ptypes.get(nm, ""), "desc": desc})
    return out


def _parse_see_also_section(lines: list[str]) -> list[dict[str, str]]:
    """Parse NumPy See Also section into [{'name', 'desc'}]."""
    if not lines:
        return []
    dedented = textwrap.dedent("\n".join(lines)).splitlines()
    out: list[dict[str, str]] = []
    cur_names: list[str] = []
    cur_body: list[str] = []

    def _flush() -> None:
        if cur_names:
            desc = clean_rst_inline(_join_prose_block(cur_body))
            for nm in cur_names:
                out.append({"name": clean_rst_inline(nm), "desc": desc})
            cur_names.clear()
            cur_body.clear()

    for raw in dedented:
        if raw and not raw[0].isspace():
            s = raw.strip()
            _flush()
            if ":" in s:
                left, right = s.split(":", 1)
                cur_names = [n.strip() for n in left.split(",") if n.strip()]
                if right.strip():
                    cur_body = [right.strip()]
            else:
                cur_names = [n.strip() for n in s.split(",") if n.strip()]
        elif cur_names:
            cur_body.append(raw)
    _flush()
    return [item for item in out if item["name"]]


def parse_doc_rich(doc: str) -> dict[str, Any]:
    """Parse NumPy, Google, and Sphinx Python docstrings into structured sections."""
    empty: dict[str, Any] = {
        "summary": "",
        "full_desc": "",
        "param_docs": {},
        "param_types": {},
        "returns": "",
        "yields": "",
        "notes": "",
        "raises": [],
        "attributes": [],
        "see_also": [],
        "example": "",
    }
    if not doc:
        return empty

    lines = textwrap.dedent(doc).splitlines()
    summary = ""
    for ln in lines:
        if ln.strip():
            summary = clean_summary(ln.strip())
            break

    section_buffers: dict[str, list[tuple[bool, list[str]]]] = {}
    desc_lines: list[str] = []
    cur_sec = "desc"
    cur_google = False
    cur_buf: list[str] = []

    def _commit() -> None:
        nonlocal cur_buf
        if cur_sec == "desc":
            desc_lines.extend(cur_buf)
        else:
            section_buffers.setdefault(cur_sec, []).append((cur_google, list(cur_buf)))
        cur_buf = []

    i = 0
    n = len(lines)
    while i < n:
        raw = lines[i]
        s = raw.strip()

        # NumPy underlined header (Parameters\n----------)
        if (
            s
            and not raw[0].isspace()
            and s.lower() in _NUMPY_SECTIONS
            and i + 1 < n
            and len(lines[i + 1].strip()) >= 3
            and set(lines[i + 1].strip()) <= {"-", "=", "~"}
        ):
            _commit()
            cur_sec = _NUMPY_SECTIONS[s.lower()]
            cur_google = False
            i += 2
            continue

        # Google colon header (Args:, Returns:, Examples:, ...)
        m_goog = _GOOGLE_SECTION_RE.match(raw) if raw and not raw[0].isspace() else None
        if m_goog:
            sec_key = _NUMPY_SECTIONS.get(m_goog.group(1).lower())
            if sec_key:
                _commit()
                cur_sec = sec_key
                cur_google = True
                i += 1
                continue

        cur_buf.append(raw)
        i += 1
    _commit()

    param_docs: dict[str, str] = {}
    param_types: dict[str, str] = {}
    raises: list[dict[str, str]] = []
    attributes: list[dict[str, str]] = []
    see_also: list[dict[str, str]] = []
    returns_parts: list[str] = []
    yields_parts: list[str] = []
    notes_parts: list[str] = []
    example_code = ""

    # Parse Sphinx inline directives from desc_lines without leaking them into full_desc
    clean_desc_lines: list[str] = []
    sphinx_active: tuple[str, str] | None = None
    sphinx_rtype = ""
    for raw in desc_lines:
        s = raw.strip()
        m_sp = _SPHINX_PARAM_RE.match(s)
        if m_sp:
            ptype, pname, pdesc = (
                (m_sp.group(1) or "").strip(),
                m_sp.group(2).lstrip("*"),
                m_sp.group(3).strip(),
            )
            param_docs[pname] = clean_rst_inline(pdesc)
            if ptype:
                param_types[pname] = clean_rst_inline(ptype)
            sphinx_active = ("param", pname)
            continue
        m_st = _SPHINX_TYPE_RE.match(s)
        if m_st:
            pname = m_st.group(1).lstrip("*")
            param_types[pname] = clean_rst_inline(m_st.group(2).strip())
            sphinx_active = None
            continue
        m_sr = _SPHINX_RETURNS_RE.match(s)
        if m_sr:
            returns_parts.append(clean_rst_inline(m_sr.group(1).strip()))
            sphinx_active = ("returns", "")
            continue
        m_srt = _SPHINX_RTYPE_RE.match(s)
        if m_srt:
            sphinx_rtype = clean_rst_inline(m_srt.group(1).strip())
            sphinx_active = None
            continue
        m_se = _SPHINX_RAISES_RE.match(s)
        if m_se:
            raises.append(
                {
                    "type": clean_rst_inline(m_se.group(1).strip()),
                    "desc": clean_rst_inline(m_se.group(2).strip()),
                }
            )
            sphinx_active = ("raises", "")
            continue

        if sphinx_active is not None and raw and raw[0].isspace() and s:
            kind, key = sphinx_active
            if kind == "param":
                param_docs[key] = (
                    param_docs.get(key, "") + " " + clean_rst_inline(s)
                ).strip()
            elif kind == "returns" and returns_parts:
                returns_parts[-1] = (
                    returns_parts[-1] + " " + clean_rst_inline(s)
                ).strip()
            elif kind == "raises" and raises:
                raises[-1]["desc"] = (
                    raises[-1]["desc"] + " " + clean_rst_inline(s)
                ).strip()
            continue

        sphinx_active = None
        clean_desc_lines.append(raw)

    if sphinx_rtype:
        if returns_parts:
            returns_parts[0] = f"{sphinx_rtype}: {returns_parts[0]}"
        else:
            returns_parts.append(sphinx_rtype)

    # Parse structured NumPy / Google sections
    for is_google, buf in section_buffers.get("parameters", []):
        pdocs, ptypes = _parse_param_section(buf, google_style=is_google)
        param_docs.update(pdocs)
        param_types.update(ptypes)

    for _, buf in section_buffers.get("returns", []):
        text = clean_rst_inline(_join_prose_block(buf))
        if text:
            returns_parts.append(text)

    for _, buf in section_buffers.get("yields", []):
        text = clean_rst_inline(_join_prose_block(buf))
        if text:
            yields_parts.append(text)

    for _, buf in section_buffers.get("notes", []):
        text = clean_rst_inline(_join_prose_block(buf))
        if text:
            notes_parts.append(text)

    for is_google, buf in section_buffers.get("raises", []):
        raises.extend(_parse_raises_section(buf, google_style=is_google))

    for is_google, buf in section_buffers.get("attributes", []):
        attributes.extend(_parse_attributes_section(buf, google_style=is_google))

    for _, buf in section_buffers.get("see_also", []):
        see_also.extend(_parse_see_also_section(buf))

    for _, buf in section_buffers.get("examples", []):
        extracted = _extract_python_example_code(buf)
        if extracted:
            example_code = (
                (example_code + "\n\n" + extracted).strip()
                if example_code
                else extracted
            )

    full_desc = clean_rst_inline(_join_prose_block(clean_desc_lines))
    return {
        "summary": summary,
        "full_desc": full_desc,
        "param_docs": param_docs,
        "param_types": param_types,
        "returns": "\n\n".join(returns_parts).strip(),
        "yields": "\n\n".join(yields_parts).strip(),
        "notes": "\n\n".join(notes_parts).strip(),
        "raises": raises,
        "attributes": attributes,
        "see_also": see_also,
        "example": example_code,
    }


def _explicit_param_count(fn: Any) -> int:
    """Count explicit non-varargs parameters excluding leading self/cls/ax."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return 0
    plist = list(sig.parameters.values())
    if plist and plist[0].name in ("self", "cls", "ax", "axes", "host_ax"):
        plist = plist[1:]
    return sum(
        1
        for p in plist
        if p.kind
        not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
    )


def _resolve_ast_expr(
    expr: ast.AST,
    local_env: dict[str, Any],
    globals_env: dict[str, Any],
    owner_cls: Any | None,
) -> Any | None:
    """Resolve an AST call target expression (Name or Attribute chain) to a runtime object."""
    if isinstance(expr, ast.Name):
        if expr.id in local_env:
            return local_env[expr.id]
        return globals_env.get(expr.id)
    if isinstance(expr, ast.Attribute):
        if isinstance(expr.value, ast.Name) and expr.value.id == "self":
            if owner_cls is None or expr.attr.startswith("_") or expr.attr == "format":
                return None
            return getattr(owner_cls, expr.attr, None)
        base = _resolve_ast_expr(expr.value, local_env, globals_env, owner_cls)
        if base is not None:
            return getattr(base, expr.attr, None)
    return None


def find_delegation_target(
    name: str,
    member: Any,
    *,
    owner_cls: Any | None = None,
    fallback_modules: tuple[Any, ...] = (),
) -> tuple[Any | None, set[str]]:
    """Inspect a wrapper method's AST to find its real delegation target and hardcoded kwargs.

    Returns ``(target_callable, hardcoded_kw_names)`` or ``(None, set())`` when the
    method is not a delegation wrapper.
    """
    try:
        sig = inspect.signature(member)
    except (TypeError, ValueError):
        return None, set()

    kwarg_name: str | None = None
    has_varargs = False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            kwarg_name = p.name
        elif p.kind == inspect.Parameter.VAR_POSITIONAL:
            has_varargs = True

    if kwarg_name is None and not has_varargs:
        return None, set()

    member_explicit = _explicit_param_count(member)

    # 1. AST inspection of the wrapper body
    try:
        raw_src = inspect.getsource(member)
        tree = ast.parse(textwrap.dedent(raw_src))
    except (OSError, TypeError, SyntaxError):
        tree = None

    if tree is not None:
        fn_node = next(
            (
                n
                for n in tree.body
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            ),
            None,
        )
        if fn_node is not None:
            mod_name = getattr(member, "__module__", "") or ""
            pkg_name = mod_name.rsplit(".", 1)[0] if "." in mod_name else mod_name
            local_env: dict[str, Any] = {}
            globals_env = getattr(member, "__globals__", {}) or {}

            for node in ast.walk(fn_node):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        with contextlib.suppress(ImportError, ValueError):
                            mod = importlib.import_module(alias.name)
                            local_env[alias.asname or alias.name.split(".", 1)[0]] = mod
                elif isinstance(node, ast.ImportFrom):
                    try:
                        if node.level > 0:
                            prefix = "." * node.level + (node.module or "")
                            mod = importlib.import_module(
                                prefix, package=pkg_name or mod_name
                            )
                        elif node.module:
                            mod = importlib.import_module(node.module)
                        else:
                            mod = None
                    except (ImportError, ValueError):
                        mod = None
                    if mod is not None:
                        for alias in node.names:
                            if alias.name == "*":
                                continue
                            obj = getattr(mod, alias.name, None)
                            if obj is None and node.module is None:
                                try:
                                    sub_prefix = "." * node.level + alias.name
                                    obj = importlib.import_module(
                                        sub_prefix, package=pkg_name or mod_name
                                    )
                                except (ImportError, ValueError):
                                    obj = None
                            if obj is not None:
                                local_env[alias.asname or alias.name] = obj

            # Collect return calls that forward **kwargs (or *args)
            candidates: list[tuple[int, int, Any, set[str]]] = []
            for node in ast.walk(fn_node):
                if isinstance(node, ast.Return) and isinstance(node.value, ast.Call):
                    call = node.value
                    forwards_kw = any(
                        kw.arg is None
                        and isinstance(kw.value, ast.Name)
                        and kw.value.id == kwarg_name
                        for kw in call.keywords
                    )
                    forwards_args = has_varargs and any(
                        isinstance(a, ast.Starred) for a in call.args
                    )
                    if not (forwards_kw or forwards_args):
                        continue
                    target = _resolve_ast_expr(
                        call.func, local_env, globals_env, owner_cls
                    )
                    if target is None or target is member or not callable(target):
                        continue
                    # Unwrap bound/unbound descriptors
                    if isinstance(target, (staticmethod, classmethod)):
                        target = target.__func__
                    target_explicit = _explicit_param_count(target)
                    if target_explicit > member_explicit:
                        # Record keyword args that are passed as literal/hardcoded values
                        # (as opposed to simply forwarding the wrapper's own parameter by name)
                        wrapper_pnames = set(sig.parameters.keys())
                        hardcoded = {
                            kw.arg
                            for kw in call.keywords
                            if kw.arg is not None
                            and not (
                                isinstance(kw.value, ast.Name)
                                and kw.value.id in wrapper_pnames
                            )
                        }
                        # Also skip target positional params already bound positionally under a different wrapper name
                        with contextlib.suppress(TypeError, ValueError):
                            t_params = list(
                                inspect.signature(target).parameters.values()
                            )
                            if t_params and t_params[0].name in (
                                "self",
                                "cls",
                                "ax",
                                "axes",
                                "host_ax",
                            ):
                                t_pos_offset = 1
                            else:
                                t_pos_offset = 0
                            # Skip leading `self` argument if passed as call.args[0]
                            call_pos = [
                                a for a in call.args if not isinstance(a, ast.Starred)
                            ]
                            if (
                                call_pos
                                and isinstance(call_pos[0], ast.Name)
                                and call_pos[0].id == "self"
                            ):
                                call_pos = call_pos[1:]
                            for idx_arg, _ in enumerate(call_pos):
                                t_idx = t_pos_offset + idx_arg
                                if t_idx < len(t_params):
                                    tp = t_params[t_idx]
                                    if tp.name not in wrapper_pnames:
                                        hardcoded.add(tp.name)
                        lineno = getattr(node, "lineno", 0)
                        candidates.append((target_explicit, lineno, target, hardcoded))

            if candidates:
                candidates.sort(key=lambda item: (item[0], item[1]))
                _, _, best_target, best_hardcoded = candidates[-1]
                # Follow chained delegation one level deep if needed
                nested, nested_hc = find_delegation_target(
                    getattr(best_target, "__name__", name),
                    best_target,
                    owner_cls=owner_cls,
                    fallback_modules=(),
                )
                if nested is not None and _explicit_param_count(
                    nested
                ) > _explicit_param_count(best_target):
                    return nested, best_hardcoded | nested_hc
                return best_target, best_hardcoded

    # 2. Fallback: look up matching name in helper modules
    for mod in fallback_modules:
        fn = getattr(mod, name, None)
        if (
            callable(fn)
            and fn is not member
            and _explicit_param_count(fn) > member_explicit
        ):
            return fn, set()

    return None, set()


# ---------------------------------------------------------------------------
# Multi-language parsers (Rust, Julia, C99, R)
# ---------------------------------------------------------------------------


def _split_top_level(text: str, sep: str = ",") -> list[str]:
    """Split a string on ``sep`` ignoring nested (), [], {}, <>, and quoted strings."""
    parts: list[str] = []
    buf: list[str] = []
    depth_paren = depth_brack = depth_brace = depth_angle = 0
    in_str: str | None = None
    escaped = False
    for ch in text:
        if in_str is not None:
            buf.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
            buf.append(ch)
            continue
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren = max(0, depth_paren - 1)
        elif ch == "[":
            depth_brack += 1
        elif ch == "]":
            depth_brack = max(0, depth_brack - 1)
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace = max(0, depth_brace - 1)
        elif ch == "<":
            depth_angle += 1
        elif ch == ">":
            depth_angle = max(0, depth_angle - 1)
        elif (
            ch == sep
            and depth_paren == 0
            and depth_brack == 0
            and depth_brace == 0
            and depth_angle == 0
        ):
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def parse_rust_doc(doc_lines: list[str]) -> dict[str, Any]:
    """Parse Rust `///` doc lines preserving Markdown paragraphs, # Arguments, and # Examples."""
    if not doc_lines:
        return {
            "summary": "",
            "full_desc": "",
            "param_docs": {},
            "returns": "",
            "notes": "",
            "raises": [],
            "example": "",
        }

    sections: dict[str, list[str]] = {"desc": []}
    cur = "desc"
    in_fence = False
    for raw in doc_lines:
        s = raw.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            sections.setdefault(cur, []).append(raw)
            continue
        if not in_fence:
            m_head = re.match(
                r"^#{1,3}\s+(Arguments|Parameters|Returns|Errors|Panics|Notes|Examples?|Safety)\s*$",
                s,
                flags=re.IGNORECASE,
            )
            if m_head:
                key = m_head.group(1).lower()
                if key in ("arguments", "parameters"):
                    cur = "arguments"
                elif key in ("example", "examples"):
                    cur = "examples"
                elif key in ("errors", "panics", "safety"):
                    cur = "raises"
                elif key == "notes":
                    cur = "notes"
                else:
                    cur = key
                sections.setdefault(cur, [])
                continue
        sections.setdefault(cur, []).append(raw)

    desc_text = _join_prose_block(sections.get("desc", []))
    first_para = desc_text.split("\n\n", 1)[0] if desc_text else ""
    summary = clean_summary(first_para)

    param_docs: dict[str, str] = {}
    cur_p = ""
    for raw in sections.get("arguments", []):
        s = raw.strip()
        m_arg = re.match(r"^[-*]\s+`?([A-Za-z_]\w*)`?\s*(?::|-|--)\s*(.+)$", s)
        if m_arg:
            cur_p = m_arg.group(1)
            param_docs[cur_p] = m_arg.group(2).strip()
        elif cur_p and s:
            param_docs[cur_p] = (param_docs[cur_p] + " " + s).strip()

    example_code = ""
    ex_lines = sections.get("examples", [])
    if ex_lines:
        ex_joined = "\n".join(ex_lines)
        m_code = re.search(r"```[^\n]*\n([\s\S]*?)```", ex_joined)
        if m_code:
            cleaned_code = []
            for ln in m_code.group(1).splitlines():
                # Strip Rustdoc hidden lines starting with "# " or standalone "#"
                if ln == "#" or ln.startswith("# "):
                    continue
                cleaned_code.append(ln)
            example_code = textwrap.dedent("\n".join(cleaned_code)).strip()

    raises: list[dict[str, str]] = []
    if sections.get("raises"):
        raises_text = _join_prose_block(sections["raises"])
        if raises_text:
            raises.append({"type": "Error", "desc": raises_text})

    return {
        "summary": summary,
        "full_desc": desc_text,
        "param_docs": param_docs,
        "returns": _join_prose_block(sections.get("returns", [])),
        "notes": _join_prose_block(sections.get("notes", [])),
        "raises": raises,
        "example": example_code,
    }


def parse_rust_fn_signature(
    sig: str, param_docs: dict[str, str]
) -> tuple[list[dict[str, str]], str]:
    """Parse Rust `pub fn name<T>(...) -> Ret` into (params, return_type)."""
    params_out: list[dict[str, str]] = []
    ret_type = ""
    # Find parameter list parentheses matching the function name
    m_open = re.search(r"pub\s+fn\s+\w+(?:<[^>]*>)?\s*\(", sig)
    if not m_open:
        return params_out, ret_type
    start = m_open.end()
    depth = 1
    end = start
    while end < len(sig) and depth > 0:
        if sig[end] == "(":
            depth += 1
        elif sig[end] == ")":
            depth -= 1
        end += 1
    arg_str = sig[start : end - 1].strip()
    rest = sig[end:].strip()
    m_ret = re.match(r"->\s*(.+?)(?:\s+where\b|$)", rest)
    if m_ret:
        ret_type = m_ret.group(1).strip()

    for part in _split_top_level(arg_str, ","):
        p = part.strip()
        if not p or p in ("self", "&self", "&mut self", "mut self"):
            continue
        if ":" in p:
            lhs, rhs = p.split(":", 1)
            pname = lhs.strip().removeprefix("mut ").strip()
            ptype = rhs.strip()
        else:
            pname = p
            ptype = ""
        params_out.append(
            {
                "name": pname,
                "type": ptype,
                "default": "",
                "desc": param_docs.get(pname, ""),
            }
        )
    return params_out, ret_type


def parse_julia_doc(raw_doc: str, sym: str) -> dict[str, Any]:
    """Parse full multi-line Julia docstrings including # Arguments, # Keywords, # Examples."""
    if not raw_doc:
        return {
            "summary": "",
            "full_desc": "",
            "param_docs": {},
            "returns": "",
            "notes": "",
            "example": "",
        }

    lines = textwrap.dedent(raw_doc).splitlines()
    # Strip leading indented signature lines (Julia convention: 4-space indented call sigs)
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    while idx < len(lines):
        ln = lines[idx]
        if (
            ln.startswith(("    ", "\t")) and (sym in ln or "->" in ln or "(" in ln)
        ) or (
            not ln.strip()
            and idx + 1 < len(lines)
            and lines[idx + 1].startswith(("    ", "\t"))
        ):
            idx += 1
        else:
            break
    body_lines = lines[idx:]

    sections: dict[str, list[str]] = {"desc": []}
    cur = "desc"
    in_fence = False
    for raw in body_lines:
        s = raw.strip()
        if s.startswith("```"):
            in_fence = not in_fence
            sections.setdefault(cur, []).append(raw)
            continue
        if not in_fence:
            m_head = re.match(
                r"^#{1,3}\s+(Arguments|Keywords|Keyword Arguments|Returns|Notes|Examples?)\s*$",
                s,
                flags=re.IGNORECASE,
            )
            if m_head:
                key = m_head.group(1).lower()
                if key in ("arguments", "keywords", "keyword arguments"):
                    cur = "arguments"
                elif key in ("example", "examples"):
                    cur = "examples"
                else:
                    cur = key
                sections.setdefault(cur, [])
                continue
        sections.setdefault(cur, []).append(raw)

    desc_text = _join_prose_block(sections.get("desc", []))
    first_para = desc_text.split("\n\n", 1)[0] if desc_text else ""
    summary = clean_summary(first_para)

    param_docs: dict[str, str] = {}
    cur_p = ""
    for raw in sections.get("arguments", []):
        s = raw.strip()
        m_arg = re.match(
            r"^[-*]\s+`?([A-Za-z_]\w*(?:!)?)(?:::`?[^`:]+`?)?`?\s*(?::|-|--)\s*(.+)$", s
        )
        if m_arg:
            cur_p = m_arg.group(1)
            param_docs[cur_p] = m_arg.group(2).strip()
        elif cur_p and s:
            param_docs[cur_p] = (param_docs[cur_p] + " " + s).strip()

    example_code = ""
    ex_lines = sections.get("examples", [])
    if ex_lines:
        ex_joined = "\n".join(ex_lines)
        m_code = re.search(r"```[^\n]*\n([\s\S]*?)```", ex_joined)
        if m_code:
            raw_ex = textwrap.dedent(m_code.group(1)).strip()
            if "julia> " in raw_ex:
                jl_lines = [
                    ln[7:]
                    for ln in raw_ex.splitlines()
                    if ln.startswith(("julia> ", "       "))
                ]
                example_code = "\n".join(jl_lines).strip()
            else:
                example_code = raw_ex

    return {
        "summary": summary,
        "full_desc": desc_text,
        "param_docs": param_docs,
        "returns": _join_prose_block(sections.get("returns", [])),
        "notes": _join_prose_block(sections.get("notes", [])),
        "example": example_code,
    }


def parse_julia_params(
    args_str: str, param_docs: dict[str, str]
) -> list[dict[str, str]]:
    """Parse Julia function signature parameters (positional and `;` keyword args)."""
    params_out: list[dict[str, str]] = []
    if not args_str.strip():
        return params_out
    # Split positional vs keyword sections on top-level ';'
    groups = _split_top_level(args_str, ";")
    for grp in groups:
        for raw_part in _split_top_level(grp, ","):
            part = raw_part.strip()
            if not part:
                continue
            default = ""
            if "=" in part:
                # Split on first top-level '='
                eq_parts = _split_top_level(part, "=")
                lhs = eq_parts[0].strip()
                default = "=".join(eq_parts[1:]).strip()
            else:
                lhs = part
            ptype = ""
            if "::" in lhs:
                pname, ptype = lhs.split("::", 1)
                pname = pname.strip()
                ptype = ptype.strip()
            else:
                pname = lhs.strip()
            clean_name = pname.rstrip(".")
            params_out.append(
                {
                    "name": pname,
                    "type": ptype,
                    "default": default,
                    "desc": param_docs.get(clean_name, ""),
                }
            )
    return params_out


def parse_c_doc(raw_doc: str) -> dict[str, Any]:
    """Parse full multi-line C99 `/** ... */` comments with @param, @return, @note, @see."""
    if not raw_doc:
        return {
            "summary": "",
            "full_desc": "",
            "param_docs": {},
            "returns": "",
            "notes": "",
            "see_also": [],
        }

    body = raw_doc.strip()
    if body.startswith("/**"):
        body = body[3:]
    elif body.startswith("/*"):
        body = body[2:]
    body = body.removesuffix("*/")

    cleaned_lines: list[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        if s.startswith("*"):
            s = s[1:].lstrip(" ")
        cleaned_lines.append(s)

    desc_lines: list[str] = []
    param_docs: dict[str, str] = {}
    returns_parts: list[str] = []
    notes_parts: list[str] = []
    see_also: list[dict[str, str]] = []
    active: tuple[str, str] | None = None

    for s in cleaned_lines:
        m_param = re.match(r"^[\\@]param(?:\[[^\]]+\])?\s+([A-Za-z_]\w*)\s+(.*)$", s)
        if m_param:
            pname = m_param.group(1)
            param_docs[pname] = m_param.group(2).strip()
            active = ("param", pname)
            continue
        m_ret = re.match(r"^[\\@]returns?\s+(.*)$", s)
        if m_ret:
            returns_parts.append(m_ret.group(1).strip())
            active = ("returns", "")
            continue
        m_note = re.match(r"^[\\@]note\s+(.*)$", s)
        if m_note:
            notes_parts.append(m_note.group(1).strip())
            active = ("notes", "")
            continue
        m_see = re.match(r"^[\\@]see\s+(.*)$", s)
        if m_see:
            see_also.append({"name": m_see.group(1).strip(), "desc": ""})
            active = None
            continue
        if not s:
            active = None
            desc_lines.append("")
            continue
        if active is not None:
            kind, key = active
            if kind == "param":
                param_docs[key] = (param_docs[key] + " " + s).strip()
            elif kind == "returns" and returns_parts:
                returns_parts[-1] = (returns_parts[-1] + " " + s).strip()
            elif kind == "notes" and notes_parts:
                notes_parts[-1] = (notes_parts[-1] + " " + s).strip()
        else:
            desc_lines.append(s)

    full_desc = _join_prose_block(desc_lines)
    first_para = full_desc.split("\n\n", 1)[0] if full_desc else ""
    return {
        "summary": clean_summary(first_para),
        "full_desc": full_desc,
        "param_docs": param_docs,
        "returns": " ".join(returns_parts).strip(),
        "notes": "\n\n".join(notes_parts).strip(),
        "see_also": see_also,
    }


def parse_c_params(args_str: str, param_docs: dict[str, str]) -> list[dict[str, str]]:
    """Parse C99 function parameter list into [{'name', 'type', 'default', 'desc'}]."""
    cleaned = re.sub(r"\s+", " ", args_str).strip()
    if not cleaned or cleaned == "void":
        return []
    out: list[dict[str, str]] = []
    for part in _split_top_level(cleaned, ","):
        p = part.strip()
        if not p or p == "void":
            continue
        if p == "...":
            out.append({"name": "...", "type": "variadic", "default": "", "desc": ""})
            continue
        # Match trailing identifier (possibly followed by array brackets)
        m = re.match(r"^(.*?)([A-Za-z_]\w*)(\s*\[[^\]]*\])?$", p)
        if m:
            ptype = (m.group(1).strip() + (m.group(3) or "")).strip()
            pname = m.group(2).strip()
        else:
            ptype = p
            pname = p
        out.append(
            {
                "name": pname,
                "type": ptype,
                "default": "",
                "desc": param_docs.get(pname, ""),
            }
        )
    return out


# ---------------------------------------------------------------------------
# R package parser (r/NAMESPACE, r/R/*.R, r/man/*.Rd)
# ---------------------------------------------------------------------------


def _extract_balanced_braces(src: str, open_idx: int) -> tuple[str, int]:
    """Extract content inside `{...}` starting at `open_idx` (where `src[open_idx] == '{'`)."""
    depth = 1
    i = open_idx + 1
    n = len(src)
    while i < n and depth > 0:
        ch = src[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return src[open_idx + 1 : i], i + 1
        i += 1
    return src[open_idx + 1 :], n


def _extract_rd_macros(src: str, macro_name: str) -> list[str]:
    """Extract all balanced-brace bodies for a given Rd macro like `\\description{...}`."""
    results: list[str] = []
    pattern = re.compile(rf"\\{re.escape(macro_name)}\s*\{{")
    pos = 0
    while True:
        m = pattern.search(src, pos)
        if not m:
            break
        body, end_idx = _extract_balanced_braces(src, m.end() - 1)
        results.append(body)
        pos = end_idx
    return results


def _clean_rd_markup(text: str) -> str:
    """Convert Rd inline formatting macros into clean Markdown."""
    if not text:
        return ""
    s = text.replace("\\%", "%")

    # Iteratively unwrap inline macros
    for macro, wrap_l, wrap_r in (
        ("code", "`", "`"),
        ("kbd", "`", "`"),
        ("samp", "`", "`"),
        ("pkg", "`", "`"),
        ("file", "`", "`"),
        ("emph", "*", "*"),
        ("strong", "**", "**"),
        ("bold", "**", "**"),
    ):
        pat = re.compile(rf"\\{macro}\{{")
        while True:
            m = pat.search(s)
            if not m:
                break
            inner, end_idx = _extract_balanced_braces(s, m.end() - 1)
            s = s[: m.start()] + f"{wrap_l}{inner}{wrap_r}" + s[end_idx:]

    # \link[pkg]{target} or \link{target}
    link_pat = re.compile(r"\\link(?:\[[^\]]*\])?\{")
    while True:
        m = link_pat.search(s)
        if not m:
            break
        inner, end_idx = _extract_balanced_braces(s, m.end() - 1)
        s = s[: m.start()] + f"`{inner}`" + s[end_idx:]

    # \dontrun{...} / \donttest{...}
    for macro in ("dontrun", "donttest", "dontshow"):
        pat = re.compile(rf"\\{macro}\{{")
        while True:
            m = pat.search(s)
            if not m:
                break
            inner, end_idx = _extract_balanced_braces(s, m.end() - 1)
            s = s[: m.start()] + inner.strip("\n") + s[end_idx:]

    return s.strip()


def parse_rd_file(path: Path) -> dict[str, Any]:
    """Parse an R `.Rd` manual page into aliases, title, description, arguments, value, examples."""
    src = path.read_text(encoding="utf-8")
    aliases = [a.strip() for a in _extract_rd_macros(src, "alias") if a.strip()]
    titles = _extract_rd_macros(src, "title")
    descs = _extract_rd_macros(src, "description")
    details = _extract_rd_macros(src, "details")
    values = _extract_rd_macros(src, "value")
    examples_raw = _extract_rd_macros(src, "examples")
    seealso_raw = _extract_rd_macros(src, "seealso")

    # Parse \arguments{ \item{arg1, arg2}{desc} ... }
    param_docs: dict[str, str] = {}
    for arg_block in _extract_rd_macros(src, "arguments"):
        item_pat = re.compile(r"\\item\s*\{")
        pos = 0
        while True:
            m = item_pat.search(arg_block, pos)
            if not m:
                break
            names_raw, after_names = _extract_balanced_braces(arg_block, m.end() - 1)
            # Find opening brace of description
            nxt = after_names
            while nxt < len(arg_block) and arg_block[nxt].isspace():
                nxt += 1
            if nxt < len(arg_block) and arg_block[nxt] == "{":
                desc_raw, end_desc = _extract_balanced_braces(arg_block, nxt)
                desc_clean = _join_prose_block(_clean_rd_markup(desc_raw).splitlines())
                for nm in names_raw.split(","):
                    clean_nm = nm.strip()
                    if clean_nm:
                        param_docs[clean_nm] = desc_clean
                pos = end_desc
            else:
                pos = after_names

    example_code = ""
    if examples_raw:
        example_code = textwrap.dedent(_clean_rd_markup(examples_raw[0])).strip()

    return {
        "aliases": aliases,
        "title": _join_prose_block(_clean_rd_markup(titles[0]).splitlines())
        if titles
        else "",
        "description": _join_prose_block(_clean_rd_markup(descs[0]).splitlines())
        if descs
        else "",
        "details": _join_prose_block(_clean_rd_markup(details[0]).splitlines())
        if details
        else "",
        "param_docs": param_docs,
        "value": _join_prose_block(_clean_rd_markup(values[0]).splitlines())
        if values
        else "",
        "example": example_code,
        "see_also": _join_prose_block(_clean_rd_markup(seealso_raw[0]).splitlines())
        if seealso_raw
        else "",
    }


def parse_r_source_file(path: Path) -> dict[str, dict[str, Any]]:
    """Parse top-level R function definitions and local roxygen blocks from an `r/R/*.R` file."""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    funcs: dict[str, dict[str, Any]] = {}
    fn_start_re = re.compile(r"^([A-Za-z_.][A-Za-z0-9_.]*)\s*<-\s*function\s*\(")

    i = 0
    n = len(lines)
    while i < n:
        m = fn_start_re.match(lines[i])
        if not m:
            i += 1
            continue
        fn_name = m.group(1)

        # Collect preceding roxygen #' lines
        rox_lines: list[str] = []
        k = i - 1
        while k >= 0 and lines[k].lstrip().startswith("#'"):
            rox_lines.insert(0, lines[k].lstrip()[2:].lstrip(" "))
            k -= 1

        # Collect balanced argument list starting at '(' of function(
        start_col = m.end() - 1
        depth = 0
        in_str: str | None = None
        escaped = False
        arg_chars: list[str] = []
        j = i
        found_end = False
        while j < n and not found_end:
            segment = lines[j][start_col:] if j == i else lines[j]
            for ch in segment:
                if in_str is not None:
                    arg_chars.append(ch)
                    if escaped:
                        escaped = False
                    elif ch == "\\":
                        escaped = True
                    elif ch == in_str:
                        in_str = None
                    continue
                if ch in ('"', "'"):
                    in_str = ch
                    arg_chars.append(ch)
                    continue
                if ch == "(":
                    depth += 1
                    if depth == 1:
                        continue
                elif ch == ")":
                    depth -= 1
                    if depth == 0:
                        found_end = True
                        break
                if depth >= 1:
                    arg_chars.append(ch)
            if not found_end:
                arg_chars.append(" ")
                j += 1

        raw_args = re.sub(r"\s+", " ", "".join(arg_chars)).strip()
        formals: list[dict[str, str]] = []
        for part in _split_top_level(raw_args, ","):
            p = part.strip()
            if not p:
                continue
            if "=" in p:
                eq_parts = _split_top_level(p, "=")
                pname = eq_parts[0].strip()
                pdef = "=".join(eq_parts[1:]).strip()
            else:
                pname = p
                pdef = ""
            formals.append({"name": pname, "type": "", "default": pdef, "desc": ""})

        # Parse local roxygen block
        rox_desc_lines: list[str] = []
        rox_params: dict[str, str] = {}
        rox_return = ""
        rox_examples: list[str] = []
        rox_rdname = ""
        cur_tag: tuple[str, str] | None = None
        for rln in rox_lines:
            s = rln.strip()
            if s.startswith("@param "):
                rest = s[7:].strip()
                if " " in rest:
                    pnames_raw, pdesc = rest.split(" ", 1)
                else:
                    pnames_raw, pdesc = rest, ""
                for pn in pnames_raw.split(","):
                    if pn.strip():
                        rox_params[pn.strip()] = pdesc.strip()
                cur_tag = ("param", pnames_raw)
            elif s.startswith("@return "):
                rox_return = s[8:].strip()
                cur_tag = ("return", "")
            elif s.startswith("@examples"):
                cur_tag = ("examples", "")
            elif s.startswith("@rdname "):
                rox_rdname = s[8:].strip()
                cur_tag = None
            elif s.startswith("@"):
                cur_tag = None
            else:
                if cur_tag is None:
                    rox_desc_lines.append(rln)
                elif cur_tag[0] == "param" and s:
                    for pn in cur_tag[1].split(","):
                        if pn.strip():
                            rox_params[pn.strip()] = (
                                rox_params.get(pn.strip(), "") + " " + s
                            ).strip()
                elif cur_tag[0] == "return" and s:
                    rox_return = (rox_return + " " + s).strip()
                elif cur_tag[0] == "examples":
                    rox_examples.append(rln)

        funcs[fn_name] = {
            "file": path.name,
            "raw_args": raw_args,
            "formals": formals,
            "rox_desc": _join_prose_block(rox_desc_lines),
            "rox_params": rox_params,
            "rox_return": rox_return,
            "rox_example": textwrap.dedent("\n".join(rox_examples)).strip(),
            "rox_rdname": rox_rdname,
        }
        i = max(i + 1, j + 1)

    return funcs
