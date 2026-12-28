"""Native patchwork figure composition (`compose`, `spacer`, `Spacer`, `|`, `/`).

Combines independent :class:`~plotato.Figure` objects non-destructively in Rust
via :meth:`~plotato._plotato.FigureHandle.compose_tree` and
:meth:`~plotato._plotato.FigureHandle.compose_grid`.
"""

from __future__ import annotations

import logging

import copy
import math
from collections.abc import Sequence
from typing import Any

from ._bridge import figure_bridge
from ._plotato import FigureHandle
from .annotate_helpers import (
    _register_blended_annotation_record,
    _register_custom_arrow_record,
)
from .axes import Axes
from .figure import Figure, _coerce_spacing_pt
from .legends import _copy_text_colors
from .patches import (
    _register_fancy_arrow_record,
    _register_transformed_patch_record,
)

_LOGGER = logging.getLogger("plotato")

__all__ = ["ComposeGroup", "Spacer", "compose", "spacer"]


class Spacer:
    """Empty spacer cell for patchwork figure composition.

    Use :func:`spacer` (or ``None``) inside :func:`compose` or with ``|`` / ``/``
    operators to reserve an empty grid cell without creating axes.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 2.0 * np.pi, 40)
    >>> fig_a, ax_a = plt.subplots(); ax_a.plot(x, np.sin(x)); ax_a.format(xlabel="Phase ($\\theta$)", ylabel="Signal ($y$)")
    >>> fig_b, ax_b = plt.subplots(); ax_b.plot(x, np.cos(x)); ax_b.format(xlabel="Phase ($\\theta$)", ylabel="Signal ($y$)")
    >>> plate = fig_a | plt.Spacer() | fig_b
    >>> assert len(plate.to_svg()) > 0
    """

    __slots__ = ()

    def __repr__(self) -> str:
        return "Spacer()"

    def __or__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, Figure):
            return _compose_pair("h", self, other)
        if isinstance(other, ComposeGroup):
            return _compose_or_group("h", self, other)
        if isinstance(other, Spacer) or other is None:
            return ComposeGroup("h", [self, other])
        return NotImplemented

    def __ror__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, Figure):
            return _compose_pair("h", other, self)
        if isinstance(other, ComposeGroup):
            return _compose_or_group("h", other, self)
        if isinstance(other, Spacer) or other is None:
            return ComposeGroup("h", [other, self])
        return NotImplemented

    def __truediv__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, Figure):
            return _compose_pair("v", self, other)
        if isinstance(other, ComposeGroup):
            return _compose_or_group("v", self, other)
        if isinstance(other, Spacer) or other is None:
            return ComposeGroup("v", [self, other])
        return NotImplemented

    def __rtruediv__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, Figure):
            return _compose_pair("v", other, self)
        if isinstance(other, ComposeGroup):
            return _compose_or_group("v", other, self)
        if isinstance(other, Spacer) or other is None:
            return ComposeGroup("v", [other, self])
        return NotImplemented


class ComposeGroup:
    """Explicit horizontal (``"h"``) or vertical (``"v"``) composition node with optional ratios.

    Parameters
    ----------
    kind : {'h', 'v', 'hstack', 'vstack', 'row', 'col', 'horizontal', 'vertical'}
        Stacking orientation for child nodes (normalized internally to ``"h"`` or ``"v"``).
    children : sequence of Figure, Spacer, ComposeGroup, or None
        Ordered child figures, empty spacers, or nested composition groups.
    ratios : sequence of float, optional
        Positive relative width or height weights matching ``len(children)``.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 4.0, 50)
    >>> fig_l, ax_l = plt.subplots(); ax_l.plot(t, np.exp(-0.5 * t)); ax_l.format(xlabel="Time ($t$)", ylabel="Decay ($A$)")
    >>> fig_r, ax_r = plt.subplots(); ax_r.plot(t, np.sin(2.0 * t)); ax_r.format(xlabel="Time ($t$)", ylabel="Wave ($y$)")
    >>> grp = plt.ComposeGroup("h", [fig_l, fig_r], ratios=[2.0, 1.0])
    >>> plate = grp.compose(abc="(a)")
    >>> assert len(plate.to_svg()) > 0
    """

    __slots__ = ("children", "kind", "ratios")

    def __init__(
        self,
        kind: str,
        children: Sequence[object],
        ratios: Sequence[float] | None = None,
    ) -> None:
        k = str(kind).strip().lower()
        if k not in (
            "h",
            "v",
            "hstack",
            "vstack",
            "row",
            "col",
            "horizontal",
            "vertical",
        ):
            raise ValueError(f"Invalid ComposeGroup kind {kind!r}; expected 'h' or 'v'")
        self.kind = "h" if k in ("h", "hstack", "row", "horizontal") else "v"
        self.children = list(children)
        coerced = _coerce_ratios(ratios, "ratios")
        if coerced is not None and len(coerced) != len(self.children):
            raise ValueError(
                f"ratios length ({len(coerced)}) does not match child count ({len(self.children)})"
            )
        self.ratios = coerced

    def __repr__(self) -> str:
        return (
            f"ComposeGroup(kind={self.kind!r}, children={len(self.children)}, "
            f"ratios={self.ratios!r})"
        )

    def compose(self, **kwargs: Any) -> Figure:
        """Materialize this composition group into a :class:`~plotato.Figure`.

        Parameters
        ----------
        **kwargs : Any
            Optional layout and annotation keyword arguments forwarded to :func:`compose`
            (such as ``abc``, ``suptitle``, ``collect_legends``, ``wspace``, ``hspace``,
            and ``figsize``).

        Returns
        -------
        Figure
            Unified composed figure containing all child panels.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 5.0, 60)
        >>> fig_1, ax_1 = plt.subplots(); ax_1.plot(t, np.sin(t)); ax_1.format(xlabel="Time ($t$)", ylabel="Amplitude ($A$)")
        >>> fig_2, ax_2 = plt.subplots(); ax_2.plot(t, np.cos(t)); ax_2.format(xlabel="Time ($t$)", ylabel="Amplitude ($A$)")
        >>> plate = plt.ComposeGroup("v", [fig_1, fig_2], ratios=[1.0, 1.5]).compose(suptitle="Harmonic pair")
        >>> assert len(plate.to_svg()) > 0
        """
        return compose(self, **kwargs)

    def _has_figure(self) -> bool:
        for ch in self.children:
            if isinstance(ch, Figure):
                return True
            if isinstance(ch, ComposeGroup) and ch._has_figure():
                return True
        return False

    def __or__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_or_group("h", self, other)
        return NotImplemented

    def __ror__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_or_group("h", other, self)
        return NotImplemented

    def __truediv__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_or_group("v", self, other)
        return NotImplemented

    def __rtruediv__(self, other: object) -> Figure | ComposeGroup:
        if isinstance(other, (Figure, Spacer, ComposeGroup)) or other is None:
            return _compose_or_group("v", other, self)
        return NotImplemented


def spacer() -> Spacer:
    """Return an empty :class:`Spacer` cell for patchwork figure composition.

    Returns
    -------
    Spacer
        Empty layout placeholder that leaves a blank cell in ``compose()`` or ``|`` / ``/`` expressions.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> x = np.linspace(0.0, 6.0, 50)
    >>> fig_a, ax_a = plt.subplots(); ax_a.plot(x, np.sin(x)); ax_a.format(xlabel="Time ($t$)", ylabel="Mode A ($y$)")
    >>> fig_b, ax_b = plt.subplots(); ax_b.plot(x, np.cos(x)); ax_b.format(xlabel="Time ($t$)", ylabel="Mode B ($y$)")
    >>> fig_c, ax_c = plt.subplots(); ax_c.plot(x, np.sin(x) * np.cos(x)); ax_c.format(xlabel="Time ($t$)", ylabel="Product ($p$)")
    >>> plate = (fig_a | plt.spacer() | fig_b) / fig_c
    >>> assert len(plate.to_svg()) > 0
    """
    return Spacer()


def _collect_fig_axes_all(fig: Figure) -> list[Axes]:
    """Collect all Python `Axes` handles currently attached to `fig` (including panels/twins/insets)."""
    from ._spec_tree import iter_live_axes

    return iter_live_axes(fig)


def _prepare_leaf(fig: Figure) -> FigureHandle:
    """Snapshot `fig` with deferred guides & arrows flushed WITHOUT mutating `fig`."""
    all_axes = _collect_fig_axes_all(fig)

    orig_guide_queue = fig._guide_queue
    orig_pending_1d = fig._pending_1d_colorbars
    orig_last_legend = fig._last_legend_entries
    orig_legend_state = [
        (
            a,
            getattr(a, "_last_legend_entries", None),
            getattr(a, "_last_legend_ref", None),
        )
        for a in all_axes
    ]
    orig_fig_ref = getattr(fig, "_last_legend_ref", None)
    orig_stale = fig.stale
    orig_fancy = [
        (a, a._fancy_arrows) for a in all_axes if getattr(a, "_fancy_arrows", None)
    ]
    orig_custom = [
        (a, a._custom_arrows) for a in all_axes if getattr(a, "_custom_arrows", None)
    ]
    orig_tp = [
        (a, a._transformed_patches)
        for a in all_axes
        if getattr(a, "_transformed_patches", None)
    ]
    orig_ba = [
        (a, a._blended_annotations)
        for a in all_axes
        if getattr(a, "_blended_annotations", None)
    ]
    orig_scatter_pins = [
        (
            a,
            getattr(a, "_scatter_pinned_xlim", None),
            getattr(a, "_scatter_pinned_ylim", None),
        )
        for a in all_axes
    ]

    with figure_bridge(fig).temporary_cloned_handle(all_axes) as tmp_handle:
        try:
            # Clone pending guide queues with detached proxy lists so flushing never
            # consumes or mutates the live source figure's queues or colorbar proxies.
            fig._guide_queue = {
                k: {
                    **slot,
                    "kw": dict(slot.get("kw", {})),
                    "entries": list(slot.get("entries", ())),
                    "auto_axes_ids": list(slot.get("auto_axes_ids", ())),
                    "proxies": [],
                    "on_flush": [],
                    "text_colors": _copy_text_colors(slot.get("text_colors")),
                }
                for k, slot in orig_guide_queue.items()
            }
            fig._pending_1d_colorbars = {
                k: {**slot, "kw": dict(slot.get("kw", {})), "proxies": []}
                for k, slot in orig_pending_1d.items()
            }

            for a, recs in orig_fancy:
                a._fancy_arrows = [{**r, "owner_handle": tmp_handle} for r in recs]
            for a, recs in orig_custom:
                a._custom_arrows = [dict(r) for r in recs]
            for a, recs in orig_tp:
                a._transformed_patches = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]
            for a, recs in orig_ba:
                a._blended_annotations = [
                    {**r, "owner_handle": tmp_handle, "layout_key": None} for r in recs
                ]

            fig._flush_guide_queue()
            return tmp_handle
        finally:
            fig._guide_queue = orig_guide_queue
            fig._pending_1d_colorbars = orig_pending_1d
            fig._last_legend_entries = orig_last_legend
            fig._last_legend_ref = orig_fig_ref
            for a, ents, ref in orig_legend_state:
                try:
                    a._last_legend_entries = ents
                    a._last_legend_ref = ref
                except (AttributeError, TypeError) as _exc:
                    _LOGGER.debug(
                        "compose._prepare_leaf: suppressed %s: %s",
                        type(_exc).__name__,
                        _exc,
                    )
            fig.stale = orig_stale
            for a, recs in orig_fancy:
                a._fancy_arrows = recs
            for a, recs in orig_custom:
                a._custom_arrows = recs
            for a, recs in orig_tp:
                a._transformed_patches = recs
            for a, recs in orig_ba:
                a._blended_annotations = recs
        for a, px, py in orig_scatter_pins:
            a._scatter_pinned_xlim = px
            a._scatter_pinned_ylim = py


def _node_to_rust_tree(node: object, source_leaves: list[Figure]) -> object:
    if node is None or isinstance(node, Spacer):
        return None
    if isinstance(node, Figure):
        source_leaves.append(node)
        return _prepare_leaf(node)
    if isinstance(node, ComposeGroup):
        return (
            node.kind,
            [_node_to_rust_tree(ch, source_leaves) for ch in node.children],
            node.ratios,
        )
    if isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        items = list(node)
        if not items:
            raise ValueError("compose layout sequences cannot be empty")
        return ("h", [_node_to_rust_tree(ch, source_leaves) for ch in items], None)
    raise TypeError(
        f"compose elements must be Figure, Spacer, None, ComposeGroup, or sequence; "
        f"got {type(node).__name__}"
    )


def _rebind_composed_transform(tf: Any, src_ax: Axes, dst_ax: Axes) -> object:
    """Remap a transform bound to ``src_ax`` / ``src_ax._figure`` onto ``dst_ax`` / ``dst_ax._figure``."""
    if tf is None or isinstance(tf, str):
        return tf
    cs = getattr(tf, "_plotato_coord_system", None)
    if isinstance(cs, str) and not getattr(tf, "_inverse", False):
        owner_ax = getattr(tf, "_ax", None)
        if owner_ax is src_ax:
            if cs == "axes":
                return dst_ax.transAxes
            if cs == "data":
                return dst_ax.transData
            if cs == "xaxis":
                return dst_ax.get_xaxis_transform()
            if cs == "yaxis":
                return dst_ax.get_yaxis_transform()
        dst_fig = getattr(dst_ax, "_figure", None)
        if cs == "figure" and dst_fig is not None:
            return dst_fig.transFigure
    return tf


def _clone_live_arrows(src_ax: Axes, dst_ax: Axes, dst_handle: FigureHandle) -> None:
    """Copy live `FancyArrowPatch`, curved-annotate, transformed-patch, and blended-annotation records onto `dst_ax` cleanly."""
    if getattr(src_ax, "_user_xlim", False):
        dst_ax._user_xlim = True
    if getattr(src_ax, "_user_ylim", False):
        dst_ax._user_ylim = True
    src_fancy = getattr(src_ax, "_fancy_arrows", None)
    if src_fancy:
        for rec in src_fancy:
            copied: dict[str, object] = {}
            for k, v in rec.items():
                if k == "owner_handle":
                    copied[k] = dst_handle
                elif k == "layout_key":
                    copied[k] = None
                elif k == "transform":
                    copied[k] = _rebind_composed_transform(v, src_ax, dst_ax)
                else:
                    copied[k] = copy.deepcopy(v)
            copied["owner_handle"] = dst_handle
            copied["layout_key"] = None
            _register_fancy_arrow_record(dst_ax, copied)

    src_custom = getattr(src_ax, "_custom_arrows", None)
    if src_custom:
        for rec in src_custom:
            copied_c = copy.deepcopy(rec)
            copied_c["layout_key"] = None
            _register_custom_arrow_record(dst_ax, copied_c)

    src_tp = getattr(src_ax, "_transformed_patches", None)
    if src_tp:
        for rec in src_tp:
            copied_tp: dict[str, object] = {}
            for k, v in rec.items():
                if k == "owner_handle":
                    copied_tp[k] = dst_handle
                elif k == "layout_key":
                    copied_tp[k] = None
                elif k == "transform":
                    copied_tp[k] = _rebind_composed_transform(v, src_ax, dst_ax)
                else:
                    copied_tp[k] = copy.deepcopy(v)
            copied_tp["owner_handle"] = dst_handle
            copied_tp["layout_key"] = None
            _register_transformed_patch_record(dst_ax, copied_tp)

    src_ba = getattr(src_ax, "_blended_annotations", None)
    if src_ba:
        for rec in src_ba:
            copied_ba = copy.deepcopy(
                {k: v for k, v in rec.items() if k != "owner_handle"}
            )
            copied_ba["owner_handle"] = dst_handle
            copied_ba["layout_key"] = None
            _register_blended_annotation_record(dst_ax, copied_ba)


def _wrap_composed_handle(
    handle: FigureHandle,
    source_leaves: Sequence[Figure] = (),
) -> Figure:
    """Construct a Python :class:`Figure` directly from a composed :class:`FigureHandle`."""
    nrows, ncols, dpi, axes_meta = handle.compose_meta()
    axes_list: list[Axes] = []
    cells: list[tuple[int, int, int, int]] = []
    panels_meta: list[list[tuple[str, int]]] = []
    for ax_id, cell, is_3d, panels in axes_meta:
        axes_list.append(
            Axes(None, handle, int(ax_id), is_3d=bool(is_3d), _sync_rc=False)
        )
        cells.append((int(cell[0]), int(cell[1]), int(cell[2]), int(cell[3])))
        panels_meta.append([(str(side), int(pid)) for side, pid in panels])

    fig = Figure(
        handle,
        nrows=int(nrows),
        ncols=int(ncols),
        axes_list=axes_list,
        cells=cells,
    )
    dst_axes_by_id: dict[int, Axes] = {}
    for ax, p_list in zip(fig._axes, panels_meta):
        ax._figure = fig
        fig._live_axes_wrappers.add(ax)
        dst_axes_by_id[int(ax._id)] = ax
        for side, pid in p_list:
            pax = Axes(fig, handle, pid, _sync_rc=False)
            pax._panel_side = side
            pax._panel_parent = ax
            ax._panel_dict.setdefault(side, []).append(pax)
            dst_axes_by_id[pid] = pax

    fig._dpi = float(dpi)
    if handle.get_text_mode() != "mathtext":
        fig._text_mode_explicit = True
    if handle.get_typst_preamble() is not None:
        fig._typst_preamble_explicit = True
    dst_axes_by_id.update(fig._reconstruct_figure_roles_from_spec())

    # Rebind live FancyArrowPatch & custom arrow records across ALL source axes
    # (top-level axes, panels, twins, and insets) using exact recursive DFS ID lockstep.
    dst_all_ids = [int(i) for i in handle.all_axes_ids()]
    src_id_pairs: list[tuple[int, int]] = []
    for leaf_idx, leaf in enumerate(source_leaves):
        for old_id in figure_bridge(leaf).all_axes_ids():
            src_id_pairs.append((leaf_idx, int(old_id)))

    if len(src_id_pairs) == len(dst_all_ids):
        leaf_id_maps: list[dict[int, int]] = [{} for _ in source_leaves]
        for (leaf_idx, old_id), new_id in zip(src_id_pairs, dst_all_ids):
            leaf_id_maps[leaf_idx][old_id] = new_id

        for leaf, id_map in zip(source_leaves, leaf_id_maps):
            for src_ax in _collect_fig_axes_all(leaf):
                if not (
                    getattr(src_ax, "_fancy_arrows", None)
                    or getattr(src_ax, "_custom_arrows", None)
                    or getattr(src_ax, "_transformed_patches", None)
                    or getattr(src_ax, "_blended_annotations", None)
                ):
                    continue
                new_id = id_map.get(int(src_ax._id))
                if new_id is None:
                    continue
                dst_ax = dst_axes_by_id.get(new_id)
                if dst_ax is None:
                    dst_ax = Axes(fig, handle, new_id)
                    dst_axes_by_id[new_id] = dst_ax
                _clone_live_arrows(src_ax, dst_ax, handle)

    return fig


def _compose_pair(kind: str, left: object, right: object) -> Figure:
    source_leaves: list[Figure] = []
    tree = (
        kind,
        [
            _node_to_rust_tree(left, source_leaves),
            _node_to_rust_tree(right, source_leaves),
        ],
        None,
    )
    handle = FigureHandle.compose_tree(tree)
    return _wrap_composed_handle(handle, source_leaves)


def _compose_or_group(kind: str, left: object, right: object) -> Figure | ComposeGroup:
    grp = ComposeGroup(kind, [left, right])
    if grp._has_figure():
        source_leaves: list[Figure] = []
        tree = _node_to_rust_tree(grp, source_leaves)
        return _wrap_composed_handle(FigureHandle.compose_tree(tree), source_leaves)
    return grp


def _coerce_ratios(ratios: Sequence[float] | None, name: str) -> list[float] | None:
    if ratios is None:
        return None
    if isinstance(ratios, (str, bytes)) or not isinstance(ratios, Sequence):
        raise TypeError(f"{name} must be a sequence of positive numbers")
    out: list[float] = []
    for idx, r in enumerate(ratios):
        val = float(r)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{name}[{idx}] must be finite and > 0, got {r!r}")
        out.append(val)
    return out


def compose(
    layout: Any,
    *,
    width_ratios: Sequence[float] | None = None,
    height_ratios: Sequence[float] | None = None,
    abc: bool | str | None = None,
    abcloc: str | None = None,
    suptitle: str | None = None,
    collect_legends: bool | str | None = None,
    wspace: float | str | Sequence[float | str] | None = None,
    hspace: float | str | Sequence[float | str] | None = None,
    figsize: Sequence[float] | None = None,
    align_labels: bool | None = None,
    align_row_titles: bool | None = None,
    share_x: object = None,
    share_y: object = None,
) -> Figure:
    """Compose multiple :class:`~plotato.Figure` objects into a unified publication plate.

    Composition is strictly non-destructive: all input figures (including pending queued
    guides and live arrows) remain intact and reusable.

    Parameters
    ----------
    layout : Figure | ComposeGroup | Sequence
        Layout specification:
        - A 2D list of rows ``[[fig_a, fig_b], [fig_c]]`` (supports jagged rows,
          :func:`spacer`, ``None``, and nested :class:`ComposeGroup` nodes),
        - A 1D list ``[fig_a, fig_b]`` (horizontal stack),
        - A single :class:`~plotato.Figure` or :class:`ComposeGroup`.
    width_ratios : sequence of float, optional
        Relative horizontal weights for columns (all values must be finite and ``> 0``).
    height_ratios : sequence of float, optional
        Relative vertical weights for rows (all values must be finite and ``> 0``).
    abc : bool or str, optional
        Automatic panel lettering style (e.g. ``True`` -> ``"a"``, ``"(a)"``, ``"A."``).
    abcloc : str, optional
        Panel label location (e.g. ``"ul"``, ``"l"``, ``"ur"``).
    suptitle : str, optional
        Super-title placed above the composed plate.
    collect_legends : bool or str, optional
        When ``True`` (defaults to ``"bottom"``) or a side string (``"b"``, ``"r"``,
        ``"t"``, ``"l"``), collects explicit legends and labeled series across child
        figures, deduplicates matching swatches, removes collected per-axes legends,
        and emits one unified figure legend.
    wspace, hspace : float or str, optional
        Horizontal/vertical spacing between subplots. Numeric values are interpreted
        in ``em`` units (matching :func:`~plotato.subplots` and
        :meth:`~plotato.Figure.format`, e.g. ``wspace=2`` -> ``2 em``); pass a unit
        string such as ``"12pt"``, ``"1.5em"``, or ``"0.2in"`` for explicit units.
    figsize : tuple of (float, float), optional
        Explicit composed figure size ``(width_in, height_in)`` in inches.
    align_labels : bool, optional
        Align axis labels across columns/rows.
    align_row_titles : bool, optional
        Align subplot titles horizontally across each row.
    share_x, share_y : bool or str, optional
        Axis sharing mode for the composed plate (defaults to unshared ``"none"`` so
        heterogeneous panels keep independent limits; child figures with internal
        shared limits preserve those bounds automatically).

    Returns
    -------
    Figure
        A new unified :class:`~plotato.Figure` ready for rendering, styling, or
        :meth:`~plotato.Figure.apply_journal`.

    Examples
    --------
    >>> import numpy as np
    >>> import plotato as plt
    >>> t = np.linspace(0.0, 10.0, 80)
    >>> fig_a, ax_a = plt.subplots(); ax_a.plot(t, np.exp(-0.2 * t) * np.cos(2.0 * t), label="Damped")
    >>> ax_a.format(xlabel="Time ($t$, s)", ylabel="Response ($y$)")
    >>> fig_b, ax_b = plt.subplots(); ax_b.plot(t, np.exp(-0.2 * t), label="Envelope")
    >>> ax_b.format(xlabel="Time ($t$, s)", ylabel="Envelope ($E$)")
    >>> plate = plt.compose([[fig_a, fig_b]], width_ratios=[1.4, 1.0], abc="(a)", collect_legends="b")
    >>> assert len(plate.to_svg()) > 0
    """
    eff_abc: str | None
    if abc is None or abc is False:
        eff_abc = None
    elif abc is True:
        eff_abc = "a"
    else:
        eff_abc = str(abc) or None

    eff_abcloc = str(abcloc) if abcloc is not None else None
    eff_suptitle = str(suptitle) if suptitle is not None else None

    eff_collect: str | None
    if collect_legends is None or collect_legends is False:
        eff_collect = None
    elif collect_legends is True:
        eff_collect = "bottom"
    else:
        eff_collect = str(collect_legends)

    ws_pt = _coerce_spacing_pt(wspace)
    hs_pt = _coerce_spacing_pt(hspace)

    eff_size: tuple[float, float] | None = None
    if figsize is not None:
        if (
            isinstance(figsize, (str, bytes))
            or not isinstance(figsize, Sequence)
            or len(figsize) != 2
        ):
            raise ValueError(
                "figsize must be a 2-element sequence (width_in, height_in)"
            )
        eff_size = (float(figsize[0]), float(figsize[1]))

    wr = _coerce_ratios(width_ratios, "width_ratios")
    hr = _coerce_ratios(height_ratios, "height_ratios")

    def _is_seq_row(item: object) -> bool:
        return isinstance(item, Sequence) and not isinstance(item, (str, bytes))

    source_leaves: list[Figure] = []

    if isinstance(layout, Figure):
        if wr is not None and len(wr) != 1:
            raise ValueError(
                f"width_ratios length ({len(wr)}) does not match single figure"
            )
        if hr is not None and len(hr) != 1:
            raise ValueError(
                f"height_ratios length ({len(hr)}) does not match single figure"
            )
        source_leaves.append(layout)
        tree = _prepare_leaf(layout)
    elif isinstance(layout, ComposeGroup):
        grp = layout
        if wr is not None:
            if grp.kind == "h":
                grp = ComposeGroup("h", grp.children, ratios=wr)
            elif len(wr) != 1:
                raise ValueError(
                    f"width_ratios length ({len(wr)}) does not match vertical ComposeGroup"
                )
        if hr is not None:
            if grp.kind == "v":
                grp = ComposeGroup("v", grp.children, ratios=hr)
            elif len(hr) != 1:
                raise ValueError(
                    f"height_ratios length ({len(hr)}) does not match horizontal ComposeGroup"
                )
        tree = _node_to_rust_tree(grp, source_leaves)
    elif isinstance(layout, Spacer) or layout is None:
        raise ValueError("cannot compose layout containing no figures")
    elif _is_seq_row(layout):
        items = list(layout)
        if not items:
            raise ValueError("cannot compose an empty layout")

        has_nested_rows = any(_is_seq_row(item) for item in items)
        if has_nested_rows:
            rows_raw: list[list[object]] = [
                list(item) if _is_seq_row(item) else [item] for item in items
            ]
            if any(len(r) == 0 for r in rows_raw):
                raise ValueError("cannot compose layout with an empty row")

            first_len = len(rows_raw[0])
            is_rect = all(len(r) == first_len for r in rows_raw)
            if wr is not None and is_rect and len(wr) != first_len:
                raise ValueError(
                    f"width_ratios length ({len(wr)}) does not match column count ({first_len})"
                )

            row_nodes: list[object] = []
            for r_idx, row in enumerate(rows_raw):
                rust_cells = [_node_to_rust_tree(cell, source_leaves) for cell in row]
                if wr is not None:
                    if len(wr) == len(rust_cells):
                        row_ratios: list[float] | None = wr
                    elif len(rust_cells) == 1:
                        row_ratios = None
                    else:
                        raise ValueError(
                            f"width_ratios length ({len(wr)}) does not match row {r_idx} "
                            f"length ({len(rust_cells)})"
                        )
                else:
                    row_ratios = None

                if len(rust_cells) == 1 and row_ratios is None:
                    row_nodes.append(rust_cells[0])
                else:
                    row_nodes.append(("h", rust_cells, row_ratios))

            if len(row_nodes) == 1 and hr is None:
                tree = row_nodes[0]
            else:
                tree = ("v", row_nodes, hr)
        else:
            # 1D horizontal row
            if hr is not None and len(hr) != 1:
                raise ValueError(
                    f"height_ratios length ({len(hr)}) does not match 1D row count (1)"
                )
            rust_cells = [_node_to_rust_tree(cell, source_leaves) for cell in items]
            tree = ("h", rust_cells, wr)
    else:
        raise TypeError(
            f"compose() layout must be a Figure, ComposeGroup, or sequence of figures; "
            f"got {type(layout).__name__}"
        )

    handle = FigureHandle.compose_tree(
        tree,
        abc=eff_abc,
        abc_loc=eff_abcloc,
        suptitle=eff_suptitle,
        collect_legends=eff_collect,
        wspace_pt=ws_pt,
        hspace_pt=hs_pt,
        size_in=eff_size,
        align_labels=align_labels,
        align_row_titles=align_row_titles,
        share_x=share_x,
        share_y=share_y,
    )
    return _wrap_composed_handle(handle, source_leaves)
