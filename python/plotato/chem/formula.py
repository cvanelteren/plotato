"""Chemical formula and reaction formatting via the Rust ``mhchem`` engine.

Provides :func:`ce` for standalone chemical formulas/reactions and
:func:`format_chem` for expanding embedded ``\\ce{...}`` blocks in plot text.
"""

from __future__ import annotations

from .._plotato import format_chem_formula as _rust_format_chem_formula

__all__ = ["ce", "format_chem"]


def _find_matching_brace(src: str, start: int) -> int | None:
    """Return index of ``}`` matching an already-opened ``{`` at ``start - 1``."""
    n, i, depth = len(src), start, 1
    while i < n:
        ch = src[i]
        if ch == "\\":
            i += 2 if i + 1 < n else 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return None


def _try_consume_ce(src: str, start: int) -> tuple[str, int] | None:
    """Parse a balanced ``\\ce{...}`` span starting at ``start``."""
    if not src.startswith("\\ce", start):
        return None
    offset, n = start + 3, len(src)
    if offset < n and src[offset].isascii() and src[offset].isalpha():
        return None
    while offset < n and src[offset].isspace():
        offset += 1
    if offset >= n or src[offset] != "{":
        return None
    close_idx = _find_matching_brace(src, offset + 1)
    if close_idx is None:
        return None
    return src[offset + 1 : close_idx], close_idx + 1


def ce(expr: str) -> str:
    """Format a chemical formula or reaction expression into Unicode typography.

    Accepts a bare ``mhchem`` expression (e.g. ``"H2SO4"``) or a single
    ``\\ce{...}``-wrapped expression (e.g. ``r"\\ce{Fe^3+}"``).
    """
    if not isinstance(expr, str):
        raise TypeError(f"expr must be a str, got {type(expr).__name__}")
    stripped = expr.strip()
    if not stripped:
        return ""
    if stripped.startswith("\\ce"):
        consumed = _try_consume_ce(stripped, 0)
        if consumed is not None and consumed[1] == len(stripped):
            expr = consumed[0]
    return _rust_format_chem_formula(expr)


def format_chem(text: str) -> str:
    """Expand every balanced ``\\ce{...}`` block in ``text`` via the Rust ``mhchem`` engine.

    Preserves surrounding prose, ``$...$`` math delimiters, non-``\\ce`` TeX
    commands, escaped sequences, and unclosed ``\\ce{...`` blocks without raising.
    """
    if not isinstance(text, str):
        raise TypeError(f"text must be a str, got {type(text).__name__}")
    if "\\ce" not in text:
        return text

    out: list[str] = []
    n, i = len(text), 0
    while i < n:
        bs = text.find("\\", i)
        if bs == -1:
            out.append(text[i:])
            break
        if bs > i:
            out.append(text[i:bs])
            i = bs

        consumed = _try_consume_ce(text, i)
        if consumed is not None:
            inner, i = consumed
            out.append(_rust_format_chem_formula(inner))
            continue

        out.append("\\")
        i += 1
        if i < n and not (text[i].isascii() and text[i].isalpha()):
            out.append(text[i])
            i += 1

    return "".join(out)
