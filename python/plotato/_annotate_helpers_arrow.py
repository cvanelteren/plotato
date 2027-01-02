"""Styled arrow drawing entrypoint for Plotato annotations."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING
from ._typing import ColorLike, ColorSequence


if TYPE_CHECKING:
    from .axes import Axes

from ._annotate_helpers_clip import _compute_custom_arrow_geometry
from ._annotate_helpers_coords import (
    _ARROWSTYLE_HEADS,
    _DEFAULT_HEAD_LENGTH_PT,
    _DEFAULT_HEAD_WIDTH_PT,
    _DEFAULT_MUTATION_SCALE,
    _get_axes_bounds,
    _get_axes_metrics_pt,
)
from ._annotate_helpers_style import (
    _active_font_family_for_axes,
    _active_text_mode_for_axes,
    _coerce_color_str,
    _coerce_fontsize_pt,
    _has_visual_bbox,
    _is_bold_font_weight,
    _normalize_bbox_kw,
    _parse_style_spec,
)
from ._annotate_helpers_sync import _register_custom_arrow_record
from ._bridge import axes_bridge
from ._spec_tree import find_axes_spec as _find_axes_spec_entry
from .colors import parse_color_rgba, rgba_to_hex
from .data import coerce_coord_scalar

_LOGGER = logging.getLogger("plotato")


def draw_styled_arrow(
    ax: Axes,
    xy: Sequence[float],
    xytext: Sequence[float],
    arrowprops: Mapping[str, Any] | None = None,
    *,
    text: str | None = None,
    color: ColorLike | ColorSequence | None = None,
    fontsize: float | str | None = None,
    linewidth: float | None = None,
    ha: str | None = None,
    va: str | None = None,
    font_weight: str | None = None,
    linespacing: float | None = None,
    bbox_kw: Mapping[str, Any] | None = None,
    force_custom: bool = False,
) -> Any:
    """Draw a Matplotlib-compatible styled arrow (straight, curved, or bar) and optional text.

    Parameters
    ----------
    ax : Axes
        Plotato ``Axes`` instance receiving the arrow geometry and optional
        annotation label.
    xy : Sequence[float]
        Target point ``(x, y)`` in axes data coordinates.
    xytext : Sequence[float]
        Start / label point ``(x, y)`` in axes data coordinates.
    arrowprops : Mapping[str, Any], optional
        Mapping of Matplotlib arrow properties: ``connectionstyle`` (``"arc3"``,
        ``"arc3,rad=0.25"``, ``"bar"``), ``arrowstyle`` (``"->"``, ``"<-"``,
        ``"<->"``, ``"-|>"``, ``"-"``), ``color`` / ``ec`` / ``fc``, ``lw`` /
        ``linewidth``, ``ls`` / ``linestyle``, ``alpha``, ``shrinkA``,
        ``shrinkB``, ``head_length``, ``head_width``, ``mutation_scale``.
    text : str, optional
        Optional annotation text rendered at ``xytext``.
    color : str or tuple[float, ...], optional
        Text color (and fallback arrow color when ``arrowprops`` omits color
        keys).
    fontsize : float or str, optional
        Optional text font size in points (or named size like ``"small"``).
    linewidth : float, optional
        Fallback line width in points when ``arrowprops`` omits ``lw`` /
        ``linewidth``.
    ha : str, optional
        Optional horizontal alignment for ``text`` (``"left"``, ``"center"``,
        ``"right"``).
    va : str, optional
        Optional vertical alignment for ``text`` (``"bottom"``, ``"center"``,
        ``"top"``, ``"baseline"``).
    font_weight : str, optional
        Optional font weight for ``text`` (for example ``"normal"`` or ``"bold"``).
    linespacing : float, optional
        Optional line-height multiplier for multi-line ``text``.
    bbox_kw : Mapping[str, Any], optional
        Optional text-box styling dict (Matplotlib ``bbox`` keys or Plotato
        ``add_annotation`` style kwargs).

    Returns
    -------
    Any
        Annotation/arrow record handle registered on ``ax``.

    Raises
    ------
    ValueError
        If ``arrowprops["arrowstyle"]`` specifies an unsupported arrow style.
    """
    props = dict(arrowprops) if arrowprops is not None else {}

    tx_end, ty_end = coerce_coord_scalar(xy[0]), coerce_coord_scalar(xy[1])
    tx_start, ty_start = (
        coerce_coord_scalar(xytext[0]),
        coerce_coord_scalar(xytext[1]),
    )

    conn_name, conn_params = _parse_style_spec(props.get("connectionstyle"), "arc3")
    arrow_name, arrow_params = _parse_style_spec(props.get("arrowstyle"), "->")
    if arrow_name not in _ARROWSTYLE_HEADS:
        raise ValueError(f"Unsupported arrowstyle: {props.get('arrowstyle')!r}")
    head_at_start, head_at_end = _ARROWSTYLE_HEADS[arrow_name]

    rad = float(conn_params.get("rad", 0.0)) if conn_name == "arc3" else 0.0

    # Resolve colors
    explicit_text_color = _coerce_color_str(color)
    prop_color = _coerce_color_str(props.get("color"))
    raw_ec = props.get("edgecolor", props.get("ec"))
    raw_fc = props.get("facecolor", props.get("fc"))
    prop_ec = _coerce_color_str(raw_ec)
    prop_fc = _coerce_color_str(raw_fc)

    shaft_color = (
        prop_ec
        if prop_ec is not None
        else (
            prop_color
            if prop_color is not None
            else (prop_fc if prop_fc is not None else explicit_text_color)
        )
    )
    head_fc = (
        prop_fc
        if prop_fc is not None
        else (
            prop_color
            if prop_color is not None
            else (prop_ec if prop_ec is not None else explicit_text_color)
        )
    )
    head_ec = prop_ec if prop_ec is not None else shaft_color
    text_color = explicit_text_color

    # Resolve linewidth, linestyle, alpha
    raw_lw = props.get("linewidth", props.get("lw", linewidth))
    eff_lw = float(raw_lw) if raw_lw is not None else None

    raw_ls = props.get("linestyle", props.get("ls"))
    eff_ls = str(raw_ls).strip() if raw_ls is not None else None
    is_solid_ls = eff_ls is None or eff_ls.lower() in ("", "-", "solid")

    eff_alpha = max(0.0, min(1.0, float(props.get("alpha", 1.0))))
    eff_fs = _coerce_fontsize_pt(fontsize)
    norm_bbox = _normalize_bbox_kw(bbox_kw, fontsize=eff_fs)

    # Resolve shrink parameters (points, plus optional fractional 'shrink')
    shrink_a = max(0.0, float(props.get("shrinkA", props.get("shrinka", 0.0))))
    shrink_b = max(0.0, float(props.get("shrinkB", props.get("shrinkb", 0.0))))
    shrink_frac = max(0.0, min(0.45, float(props.get("shrink", 0.0))))

    # Resolve head dimensions in points
    mutation_scale_raw = props.get("mutation_scale")
    mutation_scale = (
        float(mutation_scale_raw)
        if mutation_scale_raw is not None
        else _DEFAULT_MUTATION_SCALE
    )
    scale_factor = mutation_scale / _DEFAULT_MUTATION_SCALE

    hl = _DEFAULT_HEAD_LENGTH_PT
    hw = _DEFAULT_HEAD_WIDTH_PT
    if "head_length" in arrow_params or "headlength" in arrow_params:
        v = arrow_params.get("head_length", arrow_params.get("headlength", 0.6))
        hl = v * mutation_scale if v <= 2.0 else v
    elif "head_length" in props or "headlength" in props:
        raw_hl = props.get("head_length", props.get("headlength"))
        hl = (
            float(raw_hl) if raw_hl is not None else _DEFAULT_HEAD_LENGTH_PT
        ) * scale_factor
    else:
        hl = _DEFAULT_HEAD_LENGTH_PT * scale_factor

    if "head_width" in arrow_params or "headwidth" in arrow_params:
        v = arrow_params.get("head_width", arrow_params.get("headwidth", 0.4))
        hw = v * mutation_scale if v <= 2.0 else v
    elif "head_width" in props or "headwidth" in props:
        raw_hw = props.get("head_width", props.get("headwidth"))
        hw = (
            float(raw_hw) if raw_hw is not None else _DEFAULT_HEAD_WIDTH_PT
        ) * scale_factor
    else:
        hw = _DEFAULT_HEAD_WIDTH_PT * scale_factor

    if arrow_name in ("-|>", "<|-", "<|-|>"):
        hl *= 1.15

    # Fast path: straight single-headed "->" delegates to native Rust add_arrow
    is_curved = (conn_name == "arc3" and abs(rad) > 1e-12) or conn_name != "arc3"
    has_distinct_head_colors = (
        head_fc is not None
        and head_ec is not None
        and head_fc.lower() != head_ec.lower()
    ) or (head_fc is not None and head_fc.lower() == "none")
    use_native_arrow = (
        not force_custom
        and not is_curved
        and arrow_name == "->"
        and is_solid_ls
        and shrink_a == 0.0
        and shrink_b == 0.0
        and shrink_frac == 0.0
        and not has_distinct_head_colors
    )

    text_str = str(text) if text is not None and str(text).strip() != "" else None

    if use_native_arrow:
        native_color = shaft_color
        if eff_alpha < 1.0:
            with contextlib.suppress(TypeError, ValueError):
                r, g, b, a = parse_color_rgba(
                    shaft_color if shaft_color is not None else "#000000"
                )
                native_color = rgba_to_hex(
                    (r, g, b, max(0.0, min(1.0, a * eff_alpha))),
                    include_alpha=True,
                )
        needs_separate_text = text_str is not None and (
            bool(norm_bbox)
            or ha is not None
            or va is not None
            or font_weight is not None
            or linespacing is not None
            or eff_alpha < 1.0
            or explicit_text_color is not None
        )
        if needs_separate_text and text_str is not None:
            eff_clip_ha = ha if ha is not None else "left"
            eff_clip_va = va if va is not None else "bottom"
            if _has_visual_bbox(norm_bbox):
                bbox_lw = float(norm_bbox.get("bbox_linewidth") or 0.0)
                clip_pad: float | None = float(norm_bbox.get("bbox_pad", 3.0)) + max(
                    1.5, 0.5 * bbox_lw + 1.0
                )
            else:
                clip_pad = None
            bridge = axes_bridge(ax)
            bridge.add_arrow(
                tx_end,
                ty_end,
                [tx_start, ty_start],
                text=None,
                color=native_color,
                linewidth=eff_lw,
                head_length=max(2.0, hl),
                head_width=max(1.5, hw),
                font_size=eff_fs,
                clip_text=text_str,
                clip_ha=eff_clip_ha,
                clip_va=eff_clip_va,
                clip_pad_pt=clip_pad,
                clip_rotation_deg=norm_bbox.get("rotation_deg"),
                clip_bold=_is_bold_font_weight(font_weight),
                clip_italic=bool(norm_bbox.get("italic", False)),
                clip_linespacing=linespacing,
            )
            bridge.add_annotation(
                text_str,
                tx_start,
                ty_start,
                color=text_color,
                font_size=eff_fs,
                align=eff_clip_ha,
                valign=eff_clip_va,
                font_weight=font_weight,
                linespacing=linespacing,
                in_axes_fraction=False,
                **norm_bbox,
            )
        else:
            axes_bridge(ax).add_arrow(
                tx_end,
                ty_end,
                [tx_start, ty_start],
                text=text_str,
                color=native_color,
                linewidth=eff_lw,
                head_length=max(2.0, hl),
                head_width=max(1.5, hw),
                font_size=eff_fs,
                clip_text=None,
                clip_ha=None,
                clip_va=None,
                clip_pad_pt=None,
            )
        return ax

    # Custom path: geometry in isotropic point space -> map back to data space
    (x0, x1), (y0, y1) = _get_axes_bounds(ax)
    width_pt, height_pt, _dpi = _get_axes_metrics_pt(ax)

    eff_shaft_color = shaft_color if shaft_color is not None else "#000000"
    eff_head_fc = head_fc if head_fc is not None else eff_shaft_color
    eff_head_ec = head_ec if head_ec is not None else eff_shaft_color
    head_edgewidth = (
        max(0.6, (eff_lw if eff_lw is not None else 1.2) * 0.6)
        if eff_head_fc.lower() == "none" or eff_head_fc.lower() != eff_head_ec.lower()
        else 0.0
    )

    geom_args = {
        "tx_start": tx_start,
        "ty_start": ty_start,
        "tx_end": tx_end,
        "ty_end": ty_end,
        "conn_name": conn_name,
        "conn_params": dict(conn_params),
        "rad": rad,
        "head_at_start": head_at_start,
        "head_at_end": head_at_end,
        "hl": hl,
        "hw": hw,
        "shrink_a": shrink_a,
        "shrink_b": shrink_b,
        "shrink_frac": shrink_frac,
        "text_str": text_str,
        "eff_fs": eff_fs,
        "ha": ha,
        "va": va,
        "font_weight": font_weight,
        "linespacing": linespacing,
        "norm_bbox": dict(norm_bbox),
        "font_family": _active_font_family_for_axes(ax),
        "text_mode": _active_text_mode_for_axes(ax),
    }

    shaft_data, end_head_data, start_head_data, eff_custom_align, eff_custom_va = (
        _compute_custom_arrow_geometry(
            x0=x0,
            x1=x1,
            y0=y0,
            y1=y1,
            width_pt=width_pt,
            height_pt=height_pt,
            **geom_args,
        )
    )

    shaft_series_idx: int | None = None
    end_patch_idx: int | None = None
    start_patch_idx: int | None = None

    bridge = axes_bridge(ax)
    if shaft_data is not None:
        shaft_series_idx = bridge.add_line(
            shaft_data[:, 0],
            shaft_data[:, 1],
            label=None,
            color=eff_shaft_color,
            linewidth=eff_lw,
            linestyle=eff_ls,
            alpha=eff_alpha,
        )

    patch_count_before: int | None = None
    if end_head_data is not None or start_head_data is not None:
        try:
            cur_spec = bridge.spec_meta()
            ax_entry = _find_axes_spec_entry(cur_spec, int(ax._id))
            if ax_entry is not None and isinstance(ax_entry.get("patches"), list):
                patch_count_before = len(ax_entry["patches"])
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to inspect axes patches before arrow emit: %s", exc)

    if end_head_data is not None:
        bridge.add_polygon(
            end_head_data,
            facecolor=eff_head_fc,
            edgecolor=eff_head_ec,
            edgewidth=head_edgewidth,
            alpha=eff_alpha,
        )
        if patch_count_before is not None:
            end_patch_idx = patch_count_before
            patch_count_before += 1

    if start_head_data is not None:
        bridge.add_polygon(
            start_head_data,
            facecolor=eff_head_fc,
            edgecolor=eff_head_ec,
            edgewidth=head_edgewidth,
            alpha=eff_alpha,
        )
        if patch_count_before is not None:
            start_patch_idx = patch_count_before
            patch_count_before += 1

    ann_idx: int | None = None
    if text_str is not None:
        try:
            cur_spec = bridge.spec_meta()
            ax_entry = _find_axes_spec_entry(cur_spec, int(ax._id))
            if ax_entry is not None and isinstance(ax_entry.get("annotations"), list):
                ann_idx = len(ax_entry["annotations"])
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug(
                "Failed to inspect axes annotations before arrow emit: %s", exc
            )
        bridge.add_annotation(
            text_str,
            tx_start,
            ty_start,
            color=text_color,
            font_size=eff_fs,
            align=eff_custom_align,
            valign=eff_custom_va,
            font_weight=font_weight,
            linespacing=linespacing,
            in_axes_fraction=False,
            **norm_bbox,
        )

    if hasattr(ax, "_custom_arrows") and (
        shaft_series_idx is not None
        or end_patch_idx is not None
        or start_patch_idx is not None
        or ann_idx is not None
    ):
        _register_custom_arrow_record(
            ax,
            {
                "layout_key": (
                    round(width_pt, 4),
                    round(height_pt, 4),
                    round(x0, 9),
                    round(x1, 9),
                    round(y0, 9),
                    round(y1, 9),
                    geom_args["font_family"],
                    geom_args["text_mode"],
                ),
                "series_idx": shaft_series_idx,
                "end_patch_idx": end_patch_idx,
                "start_patch_idx": start_patch_idx,
                "ann_idx": ann_idx,
                "geom_args": geom_args,
            },
        )

    return ax
