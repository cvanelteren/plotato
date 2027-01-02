"""Post-construction styling, spacing, projection, and title wiring for ``subplots``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, TYPE_CHECKING, cast
from ._typing import LabelLike

import numpy as np

from ._figure_grid_apply_proj import _apply_axes_projection
from ._figure_grid_axes import AxesGrid, Proj
from ._figure_grid_proj import (
    _extract_astropy_wcs_params,
    _extract_cartopy_crs_params,
)
from ._figure_helpers import (
    _coerce_label_list,
    _coerce_spacing_pt,
    _coerce_unit_in,
    _normalize_figure_facecolor,
)
from ._plotato import FigureHandle
from .axes import Axes
from .colors import Cycle, resolve_cycle_spec
from .rc import rc

if TYPE_CHECKING:
    from .figure import Figure


def _configure_subplots_figure(
    fig: Figure,
    handle: FigureHandle,
    ctx: dict[str, Any],
    *,
    squeeze: bool,
    size_in: tuple[object, object] | None,
    figsize: tuple[object, object] | None,
    figwidth: float | str | None,
    figheight: float | str | None,
    dpi: float | None,
    theme: str | None,
    text_mode: str | None,
    typst_preamble: str | None,
    outerpad: float | str | None,
    panelpad: float | str | None,
    pad: float | str | None,
    wequal: bool | None,
    hequal: bool | None,
    tight: bool | None,
    includepanels: bool | None,
    order: str | None,
    space: float | str | Sequence[float | str] | None,
    rightlabels: LabelLike | None,
    bottomlabels: LabelLike | None,
    proj: Any,
    projection: Any,
    proj_kw: dict[Any, Any] | Sequence[dict[str, Any] | None] | None,
    subplot_kw: dict[str, Any] | None,
    elev: float | None,
    azim: float | None,
    distance: float | None,
    fov: float | None,
    orthographic: bool | None,
    kwargs: dict[str, Any],
) -> tuple[Figure, Axes | AxesGrid]:
    """Wire journal presets, theme overrides, grid spacing, projections, and formatting."""
    norm_facecolor = ctx["norm_facecolor"]
    suptitle = ctx["suptitle"]
    toplabels = ctx["toplabels"]
    leftlabels = ctx["leftlabels"]
    innerpad = ctx["innerpad"]
    align = ctx["align"]
    wspace = ctx["wspace"]
    hspace = ctx["hspace"]
    left = ctx["left"]
    right = ctx["right"]
    top = ctx["top"]
    bottom = ctx["bottom"]
    eff_dpi = ctx["eff_dpi"]
    eff_theme = ctx["eff_theme"]
    sx_lvl = ctx["sx_lvl"]
    sy_lvl = ctx["sy_lvl"]
    spx = ctx["spx"]
    spy = ctx["spy"]
    eff_abc = ctx["eff_abc"]
    eff_abcloc = ctx["eff_abcloc"]
    mosaic_ids = ctx["mosaic_ids"]
    ref_num_val = ctx["ref_num_val"]
    rw_explicit = ctx["rw_explicit"]
    rh_in = ctx["rh_in"]
    ra_val = ctx["ra_val"]
    target_ref_aspect = ctx["target_ref_aspect"]
    rust_journal_preset = ctx["rust_journal_preset"]
    final_size_in = ctx["final_size_in"]

    if rust_journal_preset is not None:
        j_name, j_cols, j_aspect = rust_journal_preset
        handle.apply_journal_preset(j_name, columns=j_cols, aspect=j_aspect)
        if final_size_in is not None and (
            size_in is not None
            or figsize is not None
            or figwidth is not None
            or figheight is not None
        ):
            handle.set_size_in(final_size_in[0], final_size_in[1])
        if dpi is not None:
            handle.set_dpi(eff_dpi)
        if theme is not None:
            handle.set_theme(eff_theme)

    # Resolve text_mode precedence: explicit kwarg > rc["text.usetypst"] > rc["text.mode"]
    rc_has_explicit = bool(rc._explicit)
    if text_mode is not None:
        fig.set_text_mode(text_mode)
    elif bool(dict.get(rc, "text.usetypst", False)):
        handle.set_text_mode("typst")
    else:
        rc_tm_raw = dict.get(rc, "text.mode", "mathtext")
        if rc_tm_raw != "mathtext":
            rc_tm = str(rc_tm_raw).strip().lower()
            if rc_tm != "mathtext":
                handle.set_text_mode(rc_tm)

    if typst_preamble is not None:
        fig.set_typst_preamble(typst_preamble)
    else:
        rc_pre = dict.get(rc, "text.typst.preamble", "")
        if isinstance(rc_pre, str) and rc_pre and rc_pre.strip():
            handle.set_typst_preamble(rc_pre)

    fig._refnum = ref_num_val
    fig._dpi = float(eff_dpi)
    fig._refaspect_target = float(target_ref_aspect)
    fig._refaspect_explicit = ra_val is not None
    if rh_in is not None and rh_in > 0.0:
        fig._refheight_target = float(rh_in)
    if (
        rw_explicit is not None
        and size_in is None
        and figsize is None
        and figwidth is None
    ):
        rw_in_val = _coerce_unit_in(rw_explicit)
        if rw_in_val is not None and rw_in_val > 0.0:
            fig._refwidth_target = float(rw_in_val)
    fig._layout_options = {
        "outerpad": outerpad,
        "innerpad": innerpad,
        "panelpad": panelpad,
        "pad": pad,
        "wequal": wequal,
        "hequal": hequal,
        "tight": tight,
        "align": bool(align) if align is not None else None,
        "includepanels": bool(includepanels) if includepanels is not None else None,
        "order": order,
    }

    # Wire explicit `rc` overrides, 5-level share levels, grid spacing, and super-labels.
    ov = rc.to_theme_override() if rc_has_explicit else {}
    custom_cycle_colors: list[str] | None = None
    if ov and "cycle" in ov and not isinstance(ov["cycle"], str):
        raw_cyc = ov.pop("cycle")
        try:
            custom_cycle_colors = Cycle(raw_cyc).to_plotato_cycle()
        except (KeyError, TypeError, ValueError):
            if isinstance(raw_cyc, (list, tuple)):
                custom_cycle_colors = [str(c) for c in raw_cyc]
    if ov:
        if "figure_facecolor" in ov and ov["figure_facecolor"] is not None:
            ov["figure_facecolor"] = _normalize_figure_facecolor(ov["figure_facecolor"])
        handle.set_theme_override(ov)
    if norm_facecolor is not None:
        fig.set_facecolor(norm_facecolor)
    if custom_cycle_colors:
        for _ax in fig._axes:
            _ax.set_prop_cycle(custom_cycle_colors)
    eff_sx_lvl = None if (sx_lvl == 0 and spx) else sx_lvl
    eff_sy_lvl = None if (sy_lvl == 0 and spy) else sy_lvl
    if eff_sx_lvl is not None or eff_sy_lvl is not None:
        handle.set_share_levels(eff_sx_lvl, eff_sy_lvl)

    eff_tight = (
        bool(dict.__getitem__(rc, "subplots.tight")) if tight is None else bool(tight)
    )
    fig._tight_effective = eff_tight
    rc_exp = rc._explicit
    eff_innerpad = (
        innerpad
        if innerpad is not None
        else (
            dict.__getitem__(rc, "subplots.innerpad")
            if rc_has_explicit and "subplots.innerpad" in rc_exp
            else None
        )
    )
    eff_outerpad = (
        outerpad
        if outerpad is not None
        else (
            dict.__getitem__(rc, "subplots.outerpad")
            if rc_has_explicit and "subplots.outerpad" in rc_exp
            else None
        )
    )
    explicit_wspace = (
        wspace
        if wspace is not None
        else (
            space
            if space is not None
            else (
                dict.__getitem__(rc, "subplots.wspace")
                if rc_has_explicit and "subplots.wspace" in rc_exp
                else None
            )
        )
    )
    explicit_hspace = (
        hspace
        if hspace is not None
        else (
            space
            if space is not None
            else (
                dict.__getitem__(rc, "subplots.hspace")
                if rc_has_explicit and "subplots.hspace" in rc_exp
                else None
            )
        )
    )
    op_pt = _coerce_spacing_pt(eff_outerpad) if eff_outerpad is not None else None
    ip_pt = _coerce_spacing_pt(eff_innerpad) if eff_innerpad is not None else None
    fig._innerpad_pt = ip_pt

    if explicit_wspace is not None:
        ws_pt = _coerce_spacing_pt(explicit_wspace)
        fig._wspace_explicit = True
        fig._wspace_derived = False
    elif ip_pt is not None and not eff_tight:
        ws_pt = ip_pt
        fig._wspace_explicit = False
        fig._wspace_derived = True
    else:
        ws_pt = None
        fig._wspace_explicit = False
        fig._wspace_derived = False

    if explicit_hspace is not None:
        hs_pt = _coerce_spacing_pt(explicit_hspace)
        fig._hspace_explicit = True
        fig._hspace_derived = False
    elif ip_pt is not None and not eff_tight:
        hs_pt = ip_pt
        fig._hspace_explicit = False
        fig._hspace_derived = True
    else:
        hs_pt = None
        fig._hspace_explicit = False
        fig._hspace_derived = False
    pp_pt = _coerce_spacing_pt(panelpad) if panelpad is not None else None
    l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
    r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
    t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
    b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
    eff_align_labels = bool(align) if align is not None else None
    if (
        ws_pt is not None
        or hs_pt is not None
        or l_pt is not None
        or r_pt is not None
        or t_pt is not None
        or b_pt is not None
        or op_pt is not None
        or ip_pt is not None
        or pp_pt is not None
        or eff_align_labels is not None
    ):
        handle.set_grid_spacing(
            wspace_pt=ws_pt,
            hspace_pt=hs_pt,
            left_pad_pt=l_pt,
            right_pad_pt=r_pt,
            top_pad_pt=t_pt,
            bottom_pad_pt=b_pt,
            align_labels=eff_align_labels,
            outer_pad_pt=op_pt,
            inner_pad_pt=ip_pt,
            panel_pad_pt=pp_pt,
        )

    if (
        leftlabels is not None
        or rightlabels is not None
        or toplabels is not None
        or bottomlabels is not None
    ):
        handle.set_grid_super_labels(
            left=_coerce_label_list(leftlabels),
            right=_coerce_label_list(rightlabels),
            top=_coerce_label_list(toplabels),
            bottom=_coerce_label_list(bottomlabels),
        )

    # Apply explicit rc defaults (`grid`, `cycle`, `facecolor`) before projection overrides.
    if rc_has_explicit:
        rc_fmt = {}
        if "grid" in rc_exp:
            rc_fmt["grid"] = bool(dict.__getitem__(rc, "grid"))
        if "cycle" in rc_exp:
            rc_fmt["cycle"] = resolve_cycle_spec(dict.__getitem__(rc, "cycle"))
        if "facecolor" in rc_exp:
            rc_fmt["facecolor"] = str(dict.__getitem__(rc, "facecolor"))
        if rc_fmt:
            for ax in fig._axes:
                ax.format(**rc_fmt)

    eff_proj = proj if proj is not None else projection
    if eff_proj is None and subplot_kw is not None:
        eff_proj = subplot_kw.get("proj", subplot_kw.get("projection"))
    eff_proj_kw = proj_kw
    if eff_proj_kw is None and subplot_kw is not None:
        extra_kw = {
            k: v for k, v in subplot_kw.items() if k not in ("projection", "proj")
        }
        if extra_kw:
            eff_proj_kw = extra_kw

    if eff_proj is not None:
        subplot_nums = (
            mosaic_ids if mosaic_ids is not None else list(range(1, len(fig._axes) + 1))
        )

        def _kw_for(idx: int, num: int) -> dict[str, Any] | None:
            if eff_proj_kw is None:
                return None
            if isinstance(eff_proj_kw, dict):
                proj_kw_map = eff_proj_kw
                if proj_kw_map and all(
                    isinstance(k, (int, np.integer)) for k in proj_kw_map.keys()
                ):
                    return cast("Mapping[Any, Any]", proj_kw_map).get(num)
                return proj_kw_map
            if isinstance(eff_proj_kw, Sequence) and not isinstance(
                eff_proj_kw, (str, bytes)
            ):
                return eff_proj_kw[idx]
            return None

        if (
            isinstance(eff_proj, (str, Proj))
            or _extract_astropy_wcs_params(eff_proj) is not None
            or _extract_cartopy_crs_params(eff_proj) is not None
        ):
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                _apply_axes_projection(
                    ax,
                    handle,
                    eff_proj,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )
        elif isinstance(eff_proj, dict):
            valid_nums = set(subplot_nums)
            for k in eff_proj.keys():
                if not isinstance(k, (int, np.integer)) or int(k) not in valid_nums:
                    raise ValueError(
                        f"proj dict key {k!r} is invalid; expected 1-based subplot ID in {sorted(valid_nums)}"
                    )
            for idx, (ax, num) in enumerate(zip(fig._axes, subplot_nums)):
                p_item = eff_proj.get(num)
                if p_item is not None:
                    _apply_axes_projection(
                        ax,
                        handle,
                        p_item,
                        _kw_for(idx, num),
                        elev,
                        azim,
                        distance,
                        fov,
                        orthographic,
                    )
        else:
            raw_proj = list(eff_proj)
            if any(
                isinstance(item, (Sequence, np.ndarray))
                and not isinstance(item, (str, bytes, dict))
                for item in raw_proj
            ):
                proj_list: list[Any] = []
                for item in raw_proj:
                    if isinstance(item, (Sequence, np.ndarray)) and not isinstance(
                        item, (str, bytes, dict)
                    ):
                        proj_list.extend(list(item))
                    else:
                        proj_list.append(item)
            else:
                proj_list = raw_proj
            if len(proj_list) != len(fig._axes):
                raise ValueError(
                    f"projection sequence length ({len(proj_list)}) != axes count ({len(fig._axes)})"
                )
            if isinstance(eff_proj_kw, (Sequence, np.ndarray)) and not isinstance(
                eff_proj_kw, (str, bytes, dict)
            ):
                raw_kw = list(eff_proj_kw)
                if any(
                    isinstance(item, (Sequence, np.ndarray))
                    and not isinstance(item, (str, bytes, dict))
                    for item in raw_kw
                ):
                    flat_kw: list[Any] = []
                    for item in raw_kw:
                        if isinstance(item, (Sequence, np.ndarray)) and not isinstance(
                            item, (str, bytes, dict)
                        ):
                            flat_kw.extend(list(item))
                        else:
                            flat_kw.append(item)
                    eff_proj_kw = flat_kw
                if len(eff_proj_kw) != len(fig._axes):
                    raise ValueError(
                        f"proj_kw sequence length ({len(eff_proj_kw)}) != axes count ({len(fig._axes)})"
                    )
            for idx, (ax, num, p_item) in enumerate(
                zip(fig._axes, subplot_nums, proj_list)
            ):
                _apply_axes_projection(
                    ax,
                    handle,
                    p_item,
                    _kw_for(idx, num),
                    elev,
                    azim,
                    distance,
                    fov,
                    orthographic,
                )

    if suptitle is not None:
        handle.set_suptitle(str(suptitle))
    if (
        eff_abc is not None
        and eff_abc is not False
        and not (isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 0)
    ):
        if isinstance(eff_abc, (Sequence, np.ndarray)) and not isinstance(
            eff_abc, (str, bytes)
        ):
            handle.set_abc(None, None)
            for ax_item, lbl in zip(fig._axes, list(eff_abc)):
                lbl_str = "" if (lbl is None or lbl is False) else str(lbl)
                handle.format_axes(
                    ax_item._id,
                    abc=lbl_str,
                    abcloc=eff_abcloc,
                    abc_literal=True,
                )
        elif eff_abc is True or (
            isinstance(eff_abc, (int, np.integer)) and int(eff_abc) == 1
        ):
            handle.set_abc("a", eff_abcloc)
        else:
            handle.set_abc(str(eff_abc), eff_abcloc)

    if kwargs:
        fig.format(**kwargs)

    if squeeze and len(fig._axes) == 1:
        return fig, fig._axes[0]
    return fig, fig.subplotgrid
