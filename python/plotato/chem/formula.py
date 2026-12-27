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
    r"""Format a chemical formula or reaction expression into Unicode typography.

    Uses Plotato's native Rust ``mhchem`` parser to convert stoichiometric
    subscripts, ionic charges, isotopes, hydration dots, and reaction arrows
    into clean Unicode text suitable for titles, axis labels, and annotations.

    Parameters
    ----------
    expr : str
        Chemical formula or reaction string in ``mhchem`` syntax. Accepts
        either a bare expression (such as ``"H2SO4"``, ``"Fe^3+"``, or
        ``"2 H2 + O2 -> 2 H2O"``) or a single ``\ce{...}``-wrapped expression
        (such as ``r"\ce{CuSO4 * 5 H2O}"``). Leading and trailing whitespace
        are ignored; an empty or whitespace-only string returns ``""``.

    Returns
    -------
    str
        Formatted Unicode chemical string with proper subscripts,
        superscripts, and reaction arrows.

    Raises
    ------
    TypeError
        If ``expr`` is not a ``str``.

    See Also
    --------
    format_chem : Expand embedded ``\ce{...}`` blocks inside longer prose.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import ce
    >>> temp_k = np.linspace(290.0, 360.0, 40)
    >>> rate = 1.2e7 * np.exp(-52000.0 / (8.3144626 * temp_k))
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(temp_k, rate, color="#1d4ed8")
    >>> ax.format(
    ...     xlabel="Temperature ($T$, K)",
    ...     ylabel="Rate constant ($k$, s$^{-1}$)",
    ...     title=f"Decomposition: {ce('2 H2O2 -> 2 H2O + O2')}",
    ... )
    >>> fig.save("chem_formula_ce.svg")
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
    r"""Expand every balanced ``\ce{...}`` block in ``text`` via the Rust ``mhchem`` engine.

    Scans ``text`` for balanced ``\ce{...}`` markup spans and replaces each
    span with formatted Unicode chemical typography while leaving surrounding
    prose, ``$...$`` math expressions, other TeX commands, escaped characters,
    and unclosed ``\ce{...`` fragments intact without raising.

    Parameters
    ----------
    text : str
        Arbitrary label, title, or annotation string potentially containing
        one or more ``\ce{...}`` blocks (e.g.
        ``r"Titration of \ce{CH3COOH} with \ce{NaOH} ($\mathrm{p}K_a = 4.76$)"``).

    Returns
    -------
    str
        Copy of ``text`` with every balanced ``\ce{...}`` block expanded to
        Unicode chemical typography. Returns ``text`` unchanged when no
        ``\ce`` marker is present.

    Raises
    ------
    TypeError
        If ``text`` is not a ``str``.

    See Also
    --------
    ce : Format a standalone chemical formula or reaction expression.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.chem import format_chem
    >>> ph = np.linspace(2.0, 12.0, 200)
    >>> alpha_ac = 1.0 / (1.0 + 10.0 ** (4.76 - ph))
    >>> fig, ax = plt.subplots(refwidth=3.6)
    >>> ax.plot(ph, alpha_ac, label=format_chem(r"\ce{CH3COO-}"))
    >>> ax.plot(ph, 1.0 - alpha_ac, label=format_chem(r"\ce{CH3COOH}"))
    >>> ax.format(
    ...     xlabel="Solution pH ($\\mathrm{pH}$)",
    ...     ylabel="Mole fraction ($\\alpha$)",
    ...     title=format_chem(r"Speciation: \ce{CH3COOH <=> CH3COO- + H+}"),
    ... )
    >>> fig.save("chem_format_chem.svg")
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
