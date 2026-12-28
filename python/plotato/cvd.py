"""Color Vision Deficiency (CVD) simulation and publication linting helpers.

All color-space math (exact IEC 61966-2-1 sRGB linearization, published
Machado, Oliveira & Fernandes 2009 0.1-spaced severity matrices, ITU-R BT.709
achromatopsia, WCAG 2.1 alpha-composited contrast ratio, CIEDE2000 perceptual
difference) and figure linting execute in pure Rust inside ``plotato._plotato``.
"""

from __future__ import annotations

import html
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any
from ._typing import ColorLike, ColorSequence

import numpy as np

from ._plotato import (
    canonical_cvd_name_py,
    check_palette_cvd_py,
    figure_spec_json_schema as _figure_spec_json_schema_py,
    list_journal_qa_presets_json as _list_journal_qa_presets_json_py,
    perceptual_delta_e_py,
    simulate_cvd_array_py,
    simulate_cvd_float_array_py,
    simulate_cvd_hex_py,
    simulate_cvd_rgb_f64_py,
    simulate_cvd_rgb_py,
    validate_figure_spec_json as _validate_figure_spec_json_py,
    wcag_contrast_ratio_rgba_py,
)

__all__ = [
    "CheckFinding",
    "CheckReport",
    "QaIssue",
    "QaReport",
    "check_palette",
    "figure_spec_schema",
    "journal_qa_presets",
    "perceptual_delta_e",
    "simulate_cvd",
    "validate_figure_spec",
    "wcag_contrast",
]


def _validate_severity(severity: float) -> float:
    if isinstance(severity, bool) or not isinstance(severity, (int, float)):
        raise TypeError(f"severity must be a float in [0.0, 1.0], got {severity!r}")
    val = float(severity)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise ValueError(f"severity must be finite and in [0.0, 1.0], got {severity!r}")
    return val


def _coerce_rgba_f64(
    color: ColorLike | ColorSequence,
) -> tuple[float, float, float, float]:
    """Coerce a hex/named color string or RGB/RGBA sequence into validated `(r, g, b, a)` floats in `[0, 1]`."""
    if isinstance(color, str):
        from .colors import parse_color_rgba

        rgba = parse_color_rgba(color)
        return (
            max(0.0, min(1.0, float(rgba[0]))),
            max(0.0, min(1.0, float(rgba[1]))),
            max(0.0, min(1.0, float(rgba[2]))),
            max(0.0, min(1.0, float(rgba[3]))),
        )
    if isinstance(color, (tuple, list, np.ndarray)):
        seq = list(color)
        if len(seq) not in (3, 4):
            raise ValueError(
                f"color sequence must have 3 (RGB) or 4 (RGBA) entries, got {len(seq)}"
            )
        if any(isinstance(v, bool) for v in seq):
            raise ValueError(f"invalid color channel in {color!r}")
        if any(isinstance(v, (float, np.floating)) for v in seq):
            vals: list[float] = []
            for v in seq:
                if not isinstance(v, (int, float, np.integer, np.floating)):
                    raise TypeError(f"invalid color channel {v!r} in {color!r}")
                fv = float(v)
                if not math.isfinite(fv) or fv < 0.0 or fv > 1.0:
                    raise ValueError(
                        f"float RGBA channels must be finite in [0.0, 1.0], got {color!r}"
                    )
                vals.append(fv)
            return (vals[0], vals[1], vals[2], vals[3] if len(vals) == 4 else 1.0)
        if all(isinstance(v, (int, np.integer)) for v in seq):
            vals_i: list[float] = []
            for v in seq:
                iv = int(np.asarray(v, dtype=np.int64))
                if iv < 0 or iv > 255:
                    raise ValueError(
                        f"integer RGBA channels must be in [0, 255], got {color!r}"
                    )
                vals_i.append(iv / 255.0)
            return (
                vals_i[0],
                vals_i[1],
                vals_i[2],
                vals_i[3] if len(vals_i) == 4 else 1.0,
            )
    raise ValueError(f"invalid color specification: {color!r}")


def _coerce_rgb_u8(color: ColorLike | ColorSequence) -> tuple[int, int, int]:
    """Coerce a hex/named color string or RGB/RGBA sequence into validated `(r, g, b)` uint8."""
    r, g, b, _ = _coerce_rgba_f64(color)
    return (round(r * 255.0), round(g * 255.0), round(b * 255.0))


@dataclass(frozen=True)
class CheckFinding:
    """Single publication or accessibility finding emitted by :meth:`Figure.check`.

    Parameters
    ----------
    code : str
        Stable machine-readable rule identifier (for example ``"CVD_COLLAPSE"`` or ``"FONT_TOO_SMALL"``).
    severity : {'error', 'warning', 'info'}
        Severity tier of the finding.
    category : str
        QA domain category (such as ``"accessibility"``, ``"typography"``, or ``"layout"``).
    message : str
        Human-readable explanation of the detected issue.
    axes_index : int, optional
        0-based index of the affected subplot, or ``None`` for figure-level findings.
    element : str, optional
        Specific plot element or artist identifier associated with the finding.
    metric : Any, optional
        Measured numeric or structured diagnostic metric (for example contrast ratio or font size in pt).
    suggestion : str, optional
        Actionable recommendation for resolving the finding.
    details : dict of str to Any, optional
        Additional structured diagnostic metadata dictionary.

    Examples
    --------
    >>> import plotato as plt
    >>> finding = plt.CheckFinding(
    ...     code="CONTRAST_LOW", severity="warning", category="accessibility",
    ...     message="Axis label contrast below 4.5:1", suggestion="Darken label ink.",
    ... )
    >>> assert finding.to_dict()["code"] == "CONTRAST_LOW"
    """

    code: str
    severity: str
    category: str
    message: str
    axes_index: int | None = None
    element: str | None = None
    metric: object = None
    suggestion: str | None = None
    details: dict[str, object] = field(default_factory=dict)

    @property
    def fix_hint(self) -> str | None:
        """Actionable fix hint for this issue (alias for ``suggestion``)."""
        return self.suggestion

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckFinding:
        """Deserialize a :class:`CheckFinding` from a dictionary payload.

        Parameters
        ----------
        data : Mapping of str to Any
            Dictionary containing at least ``code``, ``severity``, ``category``, and
            ``message`` plus optional diagnostic keys.

        Returns
        -------
        CheckFinding
            Reconstructed immutable finding instance.
        """
        details = dict(data.get("details") or {})
        raw_element = data.get("element")
        if raw_element is None and isinstance(details.get("element"), str):
            raw_element = details["element"]
        return cls(
            code=str(data["code"]),
            severity=str(data["severity"]),
            category=str(data["category"]),
            message=str(data["message"]),
            axes_index=(
                int(data["axes_index"]) if data.get("axes_index") is not None else None
            ),
            element=(str(raw_element) if raw_element is not None else None),
            metric=data.get("metric"),
            suggestion=(
                str(data["suggestion"]) if data.get("suggestion") is not None else None
            ),
            details=details,
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize this finding to a plain JSON-compatible dictionary.

        Returns
        -------
        dict of str to Any
            Dictionary representation of all finding fields.
        """
        return {
            "code": self.code,
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "axes_index": self.axes_index,
            "element": self.element,
            "metric": self.metric,
            "suggestion": self.suggestion,
            "details": dict(self.details),
        }

    def __getitem__(self, key: str) -> Any:
        return self.to_dict()[key]

    def __str__(self) -> str:
        prefix = f"[{self.severity.upper()}:{self.code}]"
        loc = f" (axes {self.axes_index})" if self.axes_index is not None else ""
        s = f"{prefix}{loc} {self.message}"
        if self.suggestion:
            s += f"\n  Suggestion: {self.suggestion}"
        return s


@dataclass(frozen=True)
class CheckReport:
    """Structured publication & accessibility audit report returned by :meth:`Figure.check`.

    Parameters
    ----------
    ok : bool
        ``True`` when the figure passes all active QA checks (no errors, and no warnings
        when ``strict=True``).
    score : int
        Composite publication quality score on a ``0..100`` scale.
    error_count : int
        Total number of ``"error"`` findings.
    warning_count : int
        Total number of ``"warning"`` findings.
    info_count : int
        Total number of ``"info"`` findings.
    journal : str, optional
        Name of the journal preset audited against, or ``None`` if generic checks ran.
    findings : list of CheckFinding
        Ordered list of all individual audit findings.
    summary : dict of str to Any
        Aggregate check statistics and threshold metadata dictionary.
    strict : bool, default False
        Whether warnings were treated as failing conditions during the audit.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 5.0, 40)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x), color="#0072b2")
    >>> ax.format(xlabel="Time ($t$, s)", ylabel="Amplitude ($A$)")
    >>> report = fig.check(journal="nature")
    >>> assert isinstance(report, plt.CheckReport) and 0 <= report.score <= 100
    """

    ok: bool
    score: int
    error_count: int
    warning_count: int
    info_count: int
    journal: str | None
    findings: list[CheckFinding]
    summary: dict[str, object]
    strict: bool = False

    @property
    def issues(self) -> list[CheckFinding]:
        """All detected QA issues (alias for ``findings``)."""
        return self.findings

    @property
    def errors(self) -> list[CheckFinding]:
        """Subset of ``findings`` with ``severity == 'error'``."""
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[CheckFinding]:
        """Subset of ``findings`` with ``severity == 'warning'``."""
        return [f for f in self.findings if f.severity == "warning"]

    @property
    def infos(self) -> list[CheckFinding]:
        """Subset of ``findings`` with ``severity == 'info'``."""
        return [f for f in self.findings if f.severity == "info"]

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CheckReport:
        """Deserialize a :class:`CheckReport` from a dictionary payload.

        Parameters
        ----------
        data : Mapping of str to Any
            Dictionary matching the output of :meth:`to_dict` or the Rust linter JSON.

        Returns
        -------
        CheckReport
            Reconstructed immutable report instance.
        """
        raw_findings = data.get("findings") or []
        summary = dict(data.get("summary") or {})
        strict_val = bool(data.get("strict", summary.get("strict", False)))
        return cls(
            ok=bool(data["ok"]),
            strict=strict_val,
            score=int(data["score"]),
            error_count=int(data["error_count"]),
            warning_count=int(data["warning_count"]),
            info_count=int(data["info_count"]),
            journal=(str(data["journal"]) if data.get("journal") is not None else None),
            findings=[CheckFinding.from_dict(item) for item in raw_findings],
            summary=summary,
        )

    @classmethod
    def from_json(cls, payload: str) -> CheckReport:
        """Deserialize a :class:`CheckReport` from a JSON string.

        Parameters
        ----------
        payload : str
            JSON string produced by :meth:`to_json` or Plotato's native QA checker.

        Returns
        -------
        CheckReport
            Reconstructed immutable report instance.
        """
        return cls.from_dict(json.loads(payload))

    def to_dict(self) -> dict[str, object]:
        """Serialize this report and all findings to a JSON-compatible dictionary.

        Returns
        -------
        dict of str to Any
            Dictionary representation of the audit report.
        """
        return {
            "ok": self.ok,
            "strict": self.strict,
            "score": self.score,
            "error_count": self.error_count,
            "warning_count": self.warning_count,
            "info_count": self.info_count,
            "journal": self.journal,
            "findings": [f.to_dict() for f in self.findings],
            "summary": dict(self.summary),
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        """Serialize this report to a JSON string.

        Parameters
        ----------
        indent : int or None, default 2
            Indentation level passed to :func:`json.dumps` (``None`` for compact single-line JSON).

        Returns
        -------
        str
            JSON string encoding the full audit report.
        """
        return json.dumps(self.to_dict(), indent=indent)

    def __getitem__(self, key: str) -> Any:
        if key == "issues":
            return [f.to_dict() for f in self.findings]
        return self.to_dict()[key]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key == "issues" or key in self.to_dict())

    def __str__(self) -> str:
        status = "PASS" if self.ok else "FAIL"
        j_part = f" | journal={self.journal}" if self.journal else ""
        s_part = " | strict=True" if self.strict else ""
        header = (
            f"Plotato CheckReport: {status} (score={self.score}/100{s_part}{j_part}) - "
            f"{self.error_count} error(s), {self.warning_count} warning(s), {self.info_count} info"
        )
        if not self.findings:
            return header + "\n  No issues found."
        lines = [header]
        for f in self.findings:
            lines.append(f"  - {f}")
        return "\n".join(lines)

    def _repr_html_(self) -> str:
        badge_bg = "#15803d" if self.ok else "#b91c1c"
        badge_txt = "PASS" if self.ok else "FAIL"
        j_html = (
            f" | <span>journal: <code>{html.escape(self.journal)}</code></span>"
            if self.journal
            else ""
        )
        items_html = []
        for f in self.findings:
            sev_color = {
                "error": "#b91c1c",
                "warning": "#b45309",
                "info": "#1d4ed8",
            }.get(f.severity, "#374151")
            sug = (
                f"<div style='color:#4b5563;font-size:0.9em;margin-top:2px;'>"
                f"Suggestion: {html.escape(f.suggestion)}</div>"
                if f.suggestion
                else ""
            )
            items_html.append(
                f"<li style='margin:6px 0;'>"
                f"<strong style='color:{sev_color};'>[{html.escape(f.severity.upper())}:{html.escape(f.code)}]</strong> "
                f"{html.escape(f.message)}{sug}</li>"
            )
        body = (
            "<ul style='margin:8px 0 0 18px;padding:0;'>"
            + "".join(items_html)
            + "</ul>"
            if items_html
            else "<div style='color:#15803d;margin-top:6px;'>No issues found.</div>"
        )
        return (
            "<div style='font-family:system-ui,sans-serif;border:1px solid #d1d5db;"
            "border-radius:8px;padding:10px 14px;max-width:760px;'>"
            f"<div><span style='background:{badge_bg};color:#fff;padding:2px 8px;"
            f"border-radius:4px;font-weight:600;font-size:0.85em;'>{badge_txt}</span> "
            f"<strong>Score: {self.score}/100</strong>{j_html} "
            f"<span style='color:#6b7280;'>({self.error_count} errors, "
            f"{self.warning_count} warnings, {self.info_count} info)</span></div>"
            f"{body}</div>"
        )


QaIssue = CheckFinding
QaReport = CheckReport


def figure_spec_schema() -> dict[str, object]:
    """Return the formal JSON Schema (Draft 2020-12) document for ``FigureSpec`` 1.0.

    Returns
    -------
    dict
        JSON Schema dictionary describing ``FigureSpec`` 1.0 fields and definitions.

    Examples
    --------
    >>> import plotato as plt
    >>> schema = plt.figure_spec_schema()
    >>> top_props = schema.get("properties", {})
    >>> assert "$schema" in schema and "axes" in top_props
    """
    return dict(json.loads(_figure_spec_json_schema_py()))


def validate_figure_spec(spec: str | Mapping[str, object] | Any) -> dict[str, object]:
    """Validate a ``FigureSpec`` 1.0 JSON string, dict, or ``Figure`` with round-trip checks.

    Parameters
    ----------
    spec : str, Mapping, or Figure
        Serialized ``FigureSpec`` JSON string, decoded mapping, or ``Figure`` instance.

    Returns
    -------
    dict
        Validation report with keys ``valid``, ``spec_version``, ``schema_version``,
        ``errors``, ``axes_count``, ``series_count``, and ``guide_count``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 4.0, 30)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.exp(-0.4 * x))
    >>> report = plt.validate_figure_spec(fig)
    >>> assert report["valid"] is True and report["axes_count"] == 1
    """
    from .figure import Figure

    if isinstance(spec, Figure):
        raw = spec.to_spec_json()
    elif isinstance(spec, str):
        raw = spec
    elif isinstance(spec, Mapping):
        raw = json.dumps(dict(spec))
    else:
        raise TypeError(
            f"spec must be a JSON str, mapping, or Figure, got {type(spec).__name__}"
        )
    return dict(json.loads(_validate_figure_spec_json_py(raw)))


def journal_qa_presets() -> list[dict[str, object]]:
    """Return all built-in publication journal and page/column QA dimension presets.

    Includes ``nature``, ``science``, ``pnas``, ``cell``, ``ieee``, ``aps``,
    ``lancet``, ``nejm``, ``elsevier``, ``agu``, ``a4``, ``single_col``, and
    ``double_col``.

    Returns
    -------
    list of dict
        List of preset specifications with column widths, max height, min font size,
        and recommended DPI.

    Examples
    --------
    >>> import plotato as plt
    >>> presets = plt.journal_qa_presets()
    >>> names = {p["name"] for p in presets}
    >>> assert "nature" in names and "science" in names
    """
    return list(json.loads(_list_journal_qa_presets_json_py()))


def simulate_cvd(
    color_or_image: object,
    kind: str = "deuteranopia",
    severity: float = 1.0,
    *,
    dpi: float = 150.0,
    save: str | None = None,
) -> Any:
    """Simulate Color Vision Deficiency (CVD) on a color, RGB/RGBA image array, or Figure.

    Uses exact IEC 61966-2-1 sRGB linearization and Machado, Oliveira & Fernandes (2009)
    0.1-spaced severity matrices (or ITU-R BT.709 luminance for ``"achromatopsia"``).

    Parameters
    ----------
    color_or_image : str, tuple, numpy.ndarray, or Figure
        - Hex / named / cycle color string (e.g. ``"#dc1e1e"``, ``"crimson"``) -> returns simulated hex ``str``.
        - RGB / RGBA tuple (int ``0..255`` or float ``0..1``) -> returns simulated tuple of matching type.
        - ``(H, W, 3)`` or ``(H, W, 4)`` NumPy array (``uint8`` or float ``[0, 1]``) -> returns simulated array.
        - :class:`plotato.Figure` -> returns simulated PNG ``bytes`` (and writes to ``save`` if provided).
    kind : {"protanopia", "deuteranopia", "tritanopia", "achromatopsia"}, default "deuteranopia"
        CVD type (also accepts ``"protan"``, ``"deutan"``, ``"tritan"``, ``"grayscale"``).
    severity : float, default 1.0
        Deficiency severity in ``[0.0, 1.0]`` (``0.0`` = normal vision, ``1.0`` = full dichromacy).
    dpi : float, default 150.0
        Raster resolution when ``color_or_image`` is a :class:`plotato.Figure`.
    save : str, optional
        Output PNG file path when ``color_or_image`` is a :class:`plotato.Figure`.

    Returns
    -------
    str, tuple, numpy.ndarray, or bytes
        Simulated color, image array, or PNG bytes matching the input type.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> sim_hex = plt.simulate_cvd("#dc1e1e", kind="deuteranopia")
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> fig, ax = plt.subplots()
    >>> ax.plot(x, np.sin(x), color="#dc1e1e")
    >>> png_bytes = plt.simulate_cvd(fig, kind="protanopia", severity=0.8, dpi=72.0)
    >>> assert sim_hex.startswith("#") and png_bytes[1:4] == b"PNG"
    """
    from .figure import Figure

    sev = _validate_severity(severity)
    if not isinstance(kind, str):
        raise TypeError(f"kind must be a str, got {type(kind).__name__}")
    # Validate kind eagerly before touching input arrays/figures
    canonical_cvd_name_py(kind)

    if isinstance(color_or_image, Figure):
        return color_or_image.simulate_cvd(kind=kind, severity=sev, dpi=dpi, save=save)

    if isinstance(color_or_image, str):
        return simulate_cvd_hex_py(color_or_image, kind, sev)

    if isinstance(color_or_image, np.ndarray) and color_or_image.ndim == 3:
        if color_or_image.shape[2] not in (3, 4):
            raise ValueError(
                f"image array must have shape (H, W, 3) or (H, W, 4), got {color_or_image.shape}"
            )
        if color_or_image.dtype == np.uint8:
            arr_u8 = np.ascontiguousarray(color_or_image, dtype=np.uint8)
            return simulate_cvd_array_py(arr_u8, kind, sev)
        if np.issubdtype(color_or_image.dtype, np.floating):
            arr_f = np.ascontiguousarray(color_or_image, dtype=np.float64)
            if not np.all(np.isfinite(arr_f)) or arr_f.min() < 0.0 or arr_f.max() > 1.0:
                raise ValueError(
                    "float image array values must be finite and in [0.0, 1.0]"
                )
            if sev == 0.0:
                return color_or_image.copy()
            sim_f64 = simulate_cvd_float_array_py(arr_f, kind, sev)
            out = sim_f64.astype(color_or_image.dtype, copy=False)
            if color_or_image.shape[2] == 4:
                out = out.copy()
                out[..., 3] = color_or_image[..., 3]
            return out
        raise ValueError(
            f"image array must have uint8 or floating dtype, got {color_or_image.dtype}"
        )

    if isinstance(color_or_image, (tuple, list)):
        if len(color_or_image) not in (3, 4):
            raise ValueError(
                f"color tuple must have 3 (RGB) or 4 (RGBA) entries, got {len(color_or_image)}"
            )
        is_float = any(isinstance(v, (float, np.floating)) for v in color_or_image)
        if is_float:
            r_f, g_f, b_f, a_f = _coerce_rgba_f64(color_or_image)
            if sev == 0.0:
                if len(color_or_image) == 4:
                    return (r_f, g_f, b_f, a_f)
                return (r_f, g_f, b_f)
            sr_f, sg_f, sb_f = simulate_cvd_rgb_f64_py(r_f, g_f, b_f, kind, sev)
            if len(color_or_image) == 4:
                return (sr_f, sg_f, sb_f, a_f)
            return (sr_f, sg_f, sb_f)
        # Integer RGB/RGBA tuple in [0, 255]
        _coerce_rgba_f64(color_or_image)
        r_i, g_i, b_i = (
            int(color_or_image[0]),
            int(color_or_image[1]),
            int(color_or_image[2]),
        )
        sr, sg, sb = simulate_cvd_rgb_py(r_i, g_i, b_i, kind, sev)
        if len(color_or_image) == 4:
            return (sr, sg, sb, int(color_or_image[3]))
        return (sr, sg, sb)

    raise TypeError(
        f"color_or_image must be a color str, RGB/RGBA tuple, (H,W,3|4) ndarray, or Figure; "
        f"got {type(color_or_image).__name__}"
    )


def wcag_contrast(fg: Any, bg: Any) -> float:
    """Compute the exact WCAG 2.1 contrast ratio `(L1 + 0.05) / (L2 + 0.05)` in `[1.0, 21.0]`.

    Semi-transparent foreground colors are alpha-composited over ``bg`` prior to
    computing relative luminance (and translucent ``bg`` is composited over white).

    Parameters
    ----------
    fg, bg : str or RGB/RGBA tuple
        Foreground and background colors (hex, named color, ``C0``..``C9``, or RGB/RGBA tuple).

    Returns
    -------
    float
        WCAG 2.1 contrast ratio in ``[1.0, 21.0]``.

    Examples
    --------
    >>> import plotato as plt
    >>> ratio = plt.wcag_contrast("#111111", "#ffffff")
    >>> assert ratio > 18.0
    """
    return float(
        wcag_contrast_ratio_rgba_py(_coerce_rgba_f64(fg), _coerce_rgba_f64(bg))
    )


def perceptual_delta_e(color_a: Any, color_b: Any) -> float:
    """Compute exact CIEDE2000 perceptual color difference (ΔE*00) between two colors.

    Parameters
    ----------
    color_a, color_b : str or RGB/RGBA tuple
        Colors to compare (hex, named color, or RGB tuple).

    Returns
    -------
    float
        CIEDE2000 perceptual color difference in JND units.

    Examples
    --------
    >>> import plotato as plt
    >>> de = plt.perceptual_delta_e("#0072b2", "#e69f00")
    >>> assert de > 40.0
    """
    return float(
        perceptual_delta_e_py(_coerce_rgb_u8(color_a), _coerce_rgb_u8(color_b))
    )


def check_palette(
    colors: Sequence[Any] | str,
    *,
    severity: float = 1.0,
    min_delta_e: float = 12.0,
    kinds: Sequence[str] = ("protanopia", "deuteranopia", "tritanopia"),
) -> dict[str, object]:
    """Audit a categorical color palette for pairwise CVD perceptual collapse.

    Parameters
    ----------
    colors : sequence of colors or cycle name str
        List of hex/named/RGB colors, or a built-in Plotato color cycle name
        (e.g. ``"okabe_ito"``, ``"colorblind"``, ``"tab10"``).
    severity : float, default 1.0
        CVD severity in ``[0.0, 1.0]``.
    min_delta_e : float, default 12.0
        Minimum CIEDE2000 ΔE*00 required for distinct pairs under CVD.
    kinds : sequence of str, default ("protanopia", "deuteranopia", "tritanopia")
        CVD types to test (duplicates/aliases are deduplicated by canonical type).

    Returns
    -------
    dict
        Audit summary with keys ``ok``, ``colors``, ``severity``, ``min_delta_e``,
        ``conflicts`` (per canonical CVD type), and ``total_conflicts``.

    Examples
    --------
    >>> import plotato as plt
    >>> palette = ["#0072b2", "#e69f00", "#009e73", "#111111"]
    >>> res = plt.check_palette(palette, severity=1.0, min_delta_e=12.0)
    >>> assert res["ok"] is True and res["total_conflicts"] == 0
    """
    sev = _validate_severity(severity)
    if (
        isinstance(min_delta_e, bool)
        or not isinstance(min_delta_e, (int, float))
        or not math.isfinite(float(min_delta_e))
        or float(min_delta_e) <= 0.0
    ):
        raise ValueError(f"min_delta_e must be finite and > 0.0, got {min_delta_e!r}")

    if isinstance(colors, str):
        from .colors import get_colors

        color_list = list(get_colors(colors))
    else:
        color_list = list(colors)

    rgbs = [_coerce_rgb_u8(c) for c in color_list]
    hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in rgbs]

    # Canonicalize & deduplicate requested CVD kinds preserving first-seen order
    unique_kinds: list[str] = []
    seen_kinds: set[str] = set()
    for raw_kind in kinds:
        if not isinstance(raw_kind, str):
            raise TypeError(
                f"each entry in kinds must be a str, got {type(raw_kind).__name__}"
            )
        canon = canonical_cvd_name_py(raw_kind)
        if canon not in seen_kinds:
            seen_kinds.add(canon)
            unique_kinds.append(canon)

    conflicts_by_kind: dict[str, list[dict[str, object]]] = {}
    total = 0
    for kind in unique_kinds:
        raw = check_palette_cvd_py(rgbs, kind, sev, float(min_delta_e))
        enriched: list[dict[str, object]] = []
        for item in raw:
            i = int(item["i"])
            j = int(item["j"])
            enriched.append(
                {
                    "i": i,
                    "j": j,
                    "color_a": hexes[i],
                    "color_b": hexes[j],
                    "normal_delta_e": float(item["normal_delta_e"]),
                    "simulated_delta_e": float(item["simulated_delta_e"]),
                }
            )
        conflicts_by_kind[kind] = enriched
        total += len(enriched)

    return {
        "ok": total == 0,
        "colors": hexes,
        "severity": sev,
        "min_delta_e": float(min_delta_e),
        "conflicts": conflicts_by_kind,
        "total_conflicts": total,
    }
