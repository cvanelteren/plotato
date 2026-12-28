"""Slot-local embedded :func:`broken_axes_in_axes` constructor and validation."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any
from .._typing import ScaleLike

import numpy as np

from .._bridge import axes_bridge, figure_bridge
from .._plotato import compute_segment_ratios_py
from .._spec_tree import find_axes_spec as _find_ax_spec_by_id
from ..axes import Axes
from ..figure import AxesGrid
from ._broken_axis_grid import (
    _configure_broken_grid_with_options,
    _sync_python_axes_limits,
)
from ._broken_axis_segments import (
    _CARTESIAN_PROJECTIONS,
    _EMBEDDED_FORBIDDEN_FIGURE_KEYS,
    _HOST_ABC_KEYS,
    _MISSING,
    AxisSegment,
    SegmentInput,
    _compute_inset_rects,
    _normalize_ratios,
    _normalize_y_segments_top_to_bottom,
    _parse_gap_fraction,
    _parse_segments,
    _resolve_slash_size,
)

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


def _validate_embedded_host(host_ax: Axes) -> str:
    """Validate that ``host_ax`` is an empty, unconverted Cartesian 2D host.

    Returns the serialized ``FigureSpec`` JSON snapshot for transactional rollback.
    """
    spec_json = axes_bridge(host_ax).spec_json()
    spec_doc = json.loads(spec_json)
    ax_doc = _find_ax_spec_by_id(spec_doc, host_ax._id)

    # 1. Projection check FIRST (only Cartesian 2D hosts are supported).
    proj_spec = ax_doc.get("projection") if isinstance(ax_doc, dict) else None
    if getattr(host_ax, "_is_ternary", False):
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection 'ternary'."
        )
    if getattr(host_ax, "_is_3d", False):
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection '3d'."
        )
    if getattr(host_ax, "_wcs_frame", None) is not None:
        raise ValueError(
            "ax.broken_axis() only supports Cartesian 2D axes, got projection 'wcs'."
        )
    if proj_spec is not None:
        if isinstance(proj_spec, str):
            if proj_spec.strip().lower() not in _CARTESIAN_PROJECTIONS:
                raise ValueError(
                    f"ax.broken_axis() only supports Cartesian 2D axes, got projection {proj_spec!r}."
                )
        else:
            proj_name = (
                next(iter(proj_spec.keys()))
                if isinstance(proj_spec, Mapping) and proj_spec
                else repr(proj_spec)
            )
            raise ValueError(
                f"ax.broken_axis() only supports Cartesian 2D axes, got projection {proj_name!r}."
            )
    ax_proj = getattr(host_ax, "projection", None)
    if (
        isinstance(ax_proj, str)
        and ax_proj.strip()
        and ax_proj.strip().lower() not in _CARTESIAN_PROJECTIONS
    ):
        raise ValueError(
            f"ax.broken_axis() only supports Cartesian 2D axes, got projection {ax_proj!r}."
        )

    # 2. Already-converted check.
    if getattr(host_ax, "_broken_axis_converted", False) or getattr(
        host_ax, "_nested_container_hidden", False
    ):
        raise ValueError(
            "This axes has already been converted into a broken axis (or hidden container)."
        )

    if ax_doc is None:
        raise ValueError(
            f"Host axes id={host_ax._id} was not found in the parent figure specification."
        )

    # 3. Occupied checks (series, insets, patches, annotations, twins, panels, guides).
    if host_ax._current_series_count() > 0 or bool(ax_doc.get("series")):
        raise ValueError(
            "Cannot convert an axes that already contains plotted series into a broken axis; "
            "call ax.broken_axis() on an empty axes before plotting."
        )
    if (
        bool(ax_doc.get("insets"))
        or bool(getattr(host_ax, "_insets", None))
        or bool(getattr(host_ax, "_data_insets", None))
    ):
        raise ValueError(
            "Cannot convert an axes that already has insets attached into a broken axis."
        )
    if bool(ax_doc.get("patches")) or bool(getattr(host_ax, "patches", None)):
        raise ValueError(
            "Cannot convert an axes that already contains patches into a broken axis."
        )
    if bool(ax_doc.get("annotations")) or bool(getattr(host_ax, "texts", None)):
        raise ValueError(
            "Cannot convert an axes that already contains annotations or text into a broken axis."
        )
    if ax_doc.get("external_image") is not None:
        raise ValueError(
            "Cannot convert an axes with an external image overlay into a broken axis."
        )
    if (
        ax_doc.get("twin_x") is not None
        or ax_doc.get("twin_y") is not None
        or bool(ax_doc.get("extra_twins"))
        or bool(getattr(host_ax, "_is_twin_x", False))
        or bool(getattr(host_ax, "_is_twin_y", False))
    ):
        raise ValueError(
            "Cannot convert an axes with twin axes attached into a broken axis."
        )
    if bool(ax_doc.get("panels")) or any(
        bool(v) for v in (getattr(host_ax, "_panel_dict", None) or {}).values()
    ):
        raise ValueError(
            "Cannot convert an axes with marginal panels attached into a broken axis."
        )

    for guide in spec_doc.get("guides") or ():
        if isinstance(guide, Mapping):
            for payload in guide.values():
                if isinstance(payload, Mapping) and payload.get("target") == {
                    "Axes": host_ax._id
                }:
                    raise ValueError(
                        "Cannot convert an axes that already has a legend or colorbar attached into a broken axis."
                    )
    fig = getattr(host_ax, "_figure", None)
    if bool(getattr(host_ax, "_external", False)) or (
        fig is not None and host_ax._id in (getattr(fig, "_external_slots", None) or {})
    ):
        raise ValueError(
            "Cannot convert an axes with external Matplotlib/Seaborn content or external mode into a broken axis."
        )
    if fig is not None:
        for qkey in getattr(fig, "_guide_queue", ()):
            if (
                isinstance(qkey, tuple)
                and len(qkey) >= 2
                and isinstance(qkey[1], tuple)
                and len(qkey[1]) >= 2
                and qkey[1][0] == "axes"
                and qkey[1][1] == host_ax._id
            ):
                raise ValueError(
                    "Cannot convert an axes that already has a queued legend or colorbar attached into a broken axis."
                )
        for pkey in getattr(fig, "_pending_1d_colorbars", ()):
            if (
                isinstance(pkey, tuple)
                and len(pkey) >= 1
                and isinstance(pkey[0], tuple)
                and len(pkey[0]) >= 2
                and pkey[0][0] == "axes"
                and pkey[0][1] == host_ax._id
            ):
                raise ValueError(
                    "Cannot convert an axes that already has a pending colorbar attached into a broken axis."
                )

    return spec_json


def _prevalidate_embedded_init_fmt(
    init_fmt: Mapping[str, object],
    x_segs: Sequence[AxisSegment] | None,
    y_segs: Sequence[AxisSegment] | None,
) -> None:
    forbidden = sorted(k for k in init_fmt if k in _EMBEDDED_FORBIDDEN_FIGURE_KEYS)
    if forbidden:
        keys_str = ", ".join(repr(k) for k in forbidden)
        raise ValueError(
            f"Global figure layout option(s) {keys_str} cannot be set on an embedded "
            f"BrokenAxes; call fig.format(...) on the parent figure instead, or pass "
            f"'wspace'/'hspace' to ax.broken_axis()."
        )
    mapping_abc = sorted(
        ak
        for ak in init_fmt
        if ak in _HOST_ABC_KEYS and isinstance(init_fmt[ak], Mapping)
    )
    if mapping_abc:
        keys_str = ", ".join(repr(k) for k in mapping_abc)
        raise ValueError(
            f"Mapping-valued ABC option(s) {keys_str} cannot be set on an embedded "
            f"BrokenAxes; pass a scalar value to label this slot."
        )
    for axis, segs in (("x", x_segs), ("y", y_segs)):
        if segs is None:
            continue
        for lim_key in (f"{axis}lim", f"{axis}min", f"{axis}max", f"{axis}bounds"):
            if init_fmt.get(lim_key) is not None and not isinstance(
                init_fmt[lim_key], dict
            ):
                raise ValueError(
                    f"Cannot pass a single {lim_key!r} to BrokenAxes with broken {axis.upper()} segments; "
                    f"pass a per-axes dict or configure {axis}lims at creation."
                )


def broken_axes_in_axes(
    host_ax: Axes,
    xlims: Sequence[SegmentInput] | np.ndarray | None = None,
    ylims: Sequence[SegmentInput] | np.ndarray | None = None,
    *,
    wspace: float | str = 0.05,
    hspace: float | str = 0.05,
    d: float | None = 0.015,
    diag_size: float | None = None,
    tilt: float | None = None,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    despine: bool | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    title: str | None = None,
    grid: bool | None = None,
    xscale: ScaleLike | None = None,
    yscale: ScaleLike | None = None,
    apply_ratios: bool = True,
    **format_kw: object,
) -> BrokenAxes:
    r"""Embed a slot-local :class:`BrokenAxes` inside an empty ``host_ax``.

    Creates isolated child sub-axes strictly inside ``host_ax``'s ``[0..1, 0..1]``
    local rectangle using :meth:`Axes.inset_axes`, leaving the parent figure
    handle, sibling subplots, parent grid ``width_ratios``/``height_ratios``,
    and existing guide queues completely untouched.

    Parameters
    ----------
    host_ax : Axes
        Empty Plotato :class:`Axes` slot within a multi-panel figure into which
        the broken-axis sub-grid is embedded.
    xlims : sequence of segment specs, ndarray, or None, optional
        Ordered horizontal axis intervals (left to right), accepting
        :class:`AxisSegment` instances, ``(lo, hi[, weight])`` tuples, or
        segment dicts. At least one of ``xlims`` or ``ylims`` must be given.
    ylims : sequence of segment specs, ndarray, or None, optional
        Vertical axis intervals (ordered top-to-bottom automatically).
    wspace : float or str, default 0.05
        Fractional horizontal gap between broken X sub-panels inside ``host_ax``.
    hspace : float or str, default 0.05
        Fractional vertical gap between broken Y sub-panels inside ``host_ax``.
    d : float or None, default 0.015
        Normalized diagonal break-slash size across split spines (``0`` or
        ``None`` disables slashes).
    diag_size : float or None, optional
        Explicit alias overriding ``d`` when provided.
    tilt : float or None, optional
        Diagonal break-slash angle in degrees.
    width_ratios : sequence of float or None, optional
        Explicit relative column widths matching ``len(xlims)``.
    height_ratios : sequence of float or None, optional
        Explicit relative row heights matching ``len(ylims)``.
    despine : bool or None, optional
        Whether to hide outer top and right spines inside the host slot.
    xlabel : str or None, optional
        Shared bottom x-axis label centered across the embedded sub-panels.
    ylabel : str or None, optional
        Shared left y-axis label centered across the embedded sub-panels.
    title : str or None, optional
        Panel title attached to ``host_ax``.
    grid : bool or None, optional
        Whether to display major gridlines across the embedded sub-panels.
    xscale : str, dict, or None, optional
        Axis scale applied to embedded X panels (e.g. ``'linear'``, ``'log'``).
    yscale : str, dict, or None, optional
        Axis scale applied to embedded Y panels (e.g. ``'linear'``, ``'log'``).
    apply_ratios : bool, default True
        Whether to size embedded sub-panels proportionally to segment spans or
        weights.
    **format_kw : Any
        Additional formatting keyword arguments forwarded to
        :meth:`BrokenAxes.format` after constructing the embedded panels.

    Returns
    -------
    BrokenAxes
        Slot-local :class:`BrokenAxes` instance with ``host_ax`` set.

    Raises
    ------
    ValueError
        If ``host_ax`` already contains data, if both ``xlims`` and ``ylims``
        are ``None``, or if segment bounds are invalid.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> from plotato.sci_proj.broken_axis import broken_axes_in_axes
    >>> fig, axs = plt.subplots(1, 2, refwidth=3.2)
    >>> x_std = np.linspace(0.0, 10.0, 60)
    >>> axs[0].plot(x_std, np.sin(x_std), color="#1d4ed8")
    >>> axs[0].format(xlabel=r"Phase ($\phi$, rad)", ylabel="Signal ($S$)", title="Continuous")
    >>> x_gap = np.concatenate([np.linspace(0.0, 4.0, 40), np.linspace(20.0, 24.0, 40)])
    >>> bax = broken_axes_in_axes(
    ...     axs[1],
    ...     xlims=[(0.0, 4.0), (20.0, 24.0)],
    ...     xlabel="Time ($t$, s)",
    ...     ylabel="Response ($R$)",
    ...     title="Embedded Broken Panel",
    ... )
    >>> bax.plot(x_gap, np.exp(-0.12 * x_gap), color="#dc2626")
    >>> fig.save("broken_axes_in_axes.svg")
    """
    spec_snapshot_json = _validate_embedded_host(host_ax)

    x_segs, x_dt = _parse_segments(xlims, name="xlims")
    raw_y_segs, y_dt = _parse_segments(ylims, name="ylims")
    y_segs = _normalize_y_segments_top_to_bottom(raw_y_segs)
    if x_segs is None and y_segs is None:
        raise ValueError("broken_axis() requires at least one of 'xlims' or 'ylims'")

    slash_d = _resolve_slash_size(d, diag_size)
    if tilt is not None:
        if isinstance(tilt, bool) or not math.isfinite(float(tilt)):
            raise ValueError(f"tilt must be a finite float in degrees, got {tilt!r}")
        tilt = float(tilt)

    nrows = len(y_segs) if y_segs is not None else 1
    ncols = len(x_segs) if x_segs is not None else 1
    x_tuples = [s.to_rust_tuple() for s in x_segs] if x_segs is not None else None
    y_tuples = [s.to_rust_tuple() for s in y_segs] if y_segs is not None else None

    gap_x = _parse_gap_fraction(wspace, name="wspace", n_segs=ncols)
    gap_y = _parse_gap_fraction(hspace, name="hspace", n_segs=nrows)

    eff_x_ratios = (
        _normalize_ratios(width_ratios, ncols, name="width_ratios")
        if width_ratios is not None
        else (
            list(compute_segment_ratios_py(x_tuples))
            if (apply_ratios and x_tuples is not None)
            else [1.0 / ncols] * ncols
        )
    )
    eff_y_ratios = (
        _normalize_ratios(height_ratios, nrows, name="height_ratios")
        if height_ratios is not None
        else (
            list(compute_segment_ratios_py(y_tuples))
            if (apply_ratios and y_tuples is not None)
            else [1.0 / nrows] * nrows
        )
    )

    rects, col_widths, row_heights = _compute_inset_rects(
        eff_x_ratios, eff_y_ratios, gap_x=gap_x, gap_y=gap_y
    )

    init_fmt: dict[str, Any] = {
        k: v
        for k, v in (
            ("xlabel", xlabel),
            ("ylabel", ylabel),
            ("title", title),
            ("grid", grid),
            ("xscale", xscale),
            ("yscale", yscale),
        )
        if v is not None
    }
    if format_kw:
        init_fmt.update(format_kw)
    _prevalidate_embedded_init_fmt(init_fmt, x_segs, y_segs)

    # Snapshot Python-side state for transactional rollback if mutation or init_fmt fails.
    fig = host_ax._figure
    orig_format_meta = dict(host_ax._format_meta)
    orig_insets = list(host_ax._insets)
    orig_data_insets = list(host_ax._data_insets)
    orig_nested_hidden = getattr(host_ax, "_nested_container_hidden", _MISSING)
    orig_converted = getattr(host_ax, "_broken_axis_converted", _MISSING)
    orig_spines_vis = {k: v._visible for k, v in (host_ax._spines_proxy or {}).items()}
    assert fig is not None
    orig_guide_queue = (
        {k: dict(v) for k, v in fig._guide_queue.items()}
        if hasattr(fig, "_guide_queue")
        else None
    )
    orig_pending_cb = (
        {k: dict(v) for k, v in fig._pending_1d_colorbars.items()}
        if hasattr(fig, "_pending_1d_colorbars")
        else None
    )

    try:
        # Hide host container frame without disturbing parent figure grid or siblings.
        host_ax.format(spines="none", xticks=[], yticks=[], grid=False)
        host_ax._nested_container_hidden = True

        children: list[Axes] = []
        for r in range(nrows):
            for c in range(ncols):
                children.append(host_ax.inset_axes(rects[r][c], indicate_zoom=False))

        axs = AxesGrid(children, nrows, ncols, figure=fig)

        # Configure child sub-axes locally with apply_ratios=False so parent figure grid
        # width_ratios / height_ratios are never mutated.
        owned_slashes = _configure_broken_grid_with_options(
            figure_bridge(host_ax),
            axs,
            x_tuples,
            y_tuples,
            slash_d=slash_d,
            tilt=tilt,
            despine=despine,
            apply_ratios=False,
        )
        _sync_python_axes_limits(axs, x_segs, y_segs, x_dt=x_dt, y_dt=y_dt)

        from .broken_axis import BrokenAxes

        bax = BrokenAxes(
            fig,
            axs,
            xlims=x_segs,
            ylims=y_segs,
            diagonal_slash_size=slash_d,
            tilt=tilt,
            owned_slashes=owned_slashes,
            host_ax=host_ax,
            x_ratios=eff_x_ratios,
            y_ratios=eff_y_ratios,
            col_widths=col_widths,
            row_heights=row_heights,
        )

        if init_fmt:
            bax.format(**init_fmt)

        host_ax._broken_axis_converted = True
        return bax
    except Exception:
        figure_bridge(fig).restore_spec_json(spec_snapshot_json)
        host_ax._format_meta.clear()
        host_ax._format_meta.update(orig_format_meta)
        host_ax._insets[:] = orig_insets
        host_ax._data_insets[:] = orig_data_insets
        host_ax_any: Any = host_ax
        if orig_nested_hidden is _MISSING:
            if hasattr(host_ax, "_nested_container_hidden"):
                delattr(host_ax, "_nested_container_hidden")
        else:
            host_ax_any._nested_container_hidden = orig_nested_hidden
        if orig_converted is _MISSING:
            if hasattr(host_ax, "_broken_axis_converted"):
                delattr(host_ax, "_broken_axis_converted")
        else:
            host_ax_any._broken_axis_converted = orig_converted
        if host_ax._spines_proxy:
            for side, vis in orig_spines_vis.items():
                if side in host_ax._spines_proxy:
                    host_ax._spines_proxy[side]._visible = vis
        if orig_guide_queue is not None and hasattr(fig, "_guide_queue"):
            fig._guide_queue.clear()
            fig._guide_queue.update(orig_guide_queue)
        if orig_pending_cb is not None and hasattr(fig, "_pending_1d_colorbars"):
            fig._pending_1d_colorbars.clear()
            fig._pending_1d_colorbars.update(orig_pending_cb)
        raise
