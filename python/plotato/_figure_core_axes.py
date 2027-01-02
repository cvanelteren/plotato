"""Sizing, journal presets, clearing, `add_subplot`, `add_patch`, `add_artist`, and `add_axes`."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any, TYPE_CHECKING, cast

from ._axes_media import _FigureMediaMixin
from ._typing import ArrayLike


from ._figure_grid import (
    _apply_axes_projection,
)


from .axes import (
    Axes,
)

if TYPE_CHECKING:
    pass
from ._figure_core_proxies import _LiveSyncHandle

if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


def _link_shared_axes_pair(parent: object, child: Axes, axis: str) -> None:
    """Link ``child`` and ``parent`` into a scoped bidirectional share group for ``axis``."""
    setattr(child, f"_share{axis}", parent)
    if not hasattr(parent, "_id") or parent is child:
        return
    group_attr = f"_share{axis}_group"
    p_grp = getattr(parent, group_attr, None)
    c_grp = getattr(child, group_attr, None)
    merged: list[Any] = []
    for item in (p_grp or [parent]) + (c_grp or [child]):
        if not any(existing is item for existing in merged):
            merged.append(item)
    for member in merged:
        setattr(member, group_attr, merged)
    sync_flag = f"_syncing_shared_{axis}"
    if axis == "x":
        if getattr(parent, "_user_xlim", False):
            setattr(child, sync_flag, True)
            try:
                child.set_xlim(*cast("Axes", parent).get_xlim())
            finally:
                setattr(child, sync_flag, False)
        p_meta = getattr(parent, "_format_meta", None)
        if isinstance(p_meta, dict):
            sync_kw: dict[str, Any] = {}
            if "xticks" in p_meta:
                sync_kw["xticks"] = p_meta["xticks"]
            if "xticklabels" in p_meta:
                sync_kw["xticklabels"] = p_meta["xticklabels"]
            if sync_kw:
                setattr(child, sync_flag, True)
                try:
                    child.format(**sync_kw)
                finally:
                    setattr(child, sync_flag, False)
    else:
        if getattr(parent, "_user_ylim", False):
            setattr(child, sync_flag, True)
            try:
                child.set_ylim(*cast("Axes", parent).get_ylim())
            finally:
                setattr(child, sync_flag, False)
        p_meta = getattr(parent, "_format_meta", None)
        if isinstance(p_meta, dict):
            sync_kw = {}
            if "yticks" in p_meta:
                sync_kw["yticks"] = p_meta["yticks"]
            if "yticklabels" in p_meta:
                sync_kw["yticklabels"] = p_meta["yticklabels"]
            if sync_kw:
                setattr(child, sync_flag, True)
                try:
                    child.format(**sync_kw)
                finally:
                    setattr(child, sync_flag, False)


class _FigureCoreAxesMixin(_FigureMediaMixin, _MixinBase):
    """Sizing, journal presets, clearing, `add_subplot`, `add_patch`, `add_artist`, and `add_axes`."""

    def set_size_inches(self, w: ArrayLike, h: float | None = None) -> Figure:
        """Set figure dimensions in inches.

        Parameters
        ----------
        w : float or sequence of 2 float
            Figure width in inches, or a 2-element ``(width, height)`` sequence when
            ``h`` is omitted.
        h : float, optional
            Figure height in inches when ``w`` is a scalar width.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        if h is None and isinstance(w, Sequence) and not isinstance(w, (str, bytes)):
            width_in, height_in = float(w[0]), float(w[1])
        elif (
            h is not None
            and isinstance(w, (int, float))
            and isinstance(h, (int, float))
        ):
            width_in, height_in = float(w), float(h)
        elif h is not None:
            width_in, height_in = float(str(w)), float(str(h))
        else:
            raise TypeError("set_size_inches() expects (w, h) or a 2-element sequence")
        self._handle.set_size_in(width_in, height_in)
        self._refwidth_target = None
        self._refheight_target = None
        if self._subplots_adjust_params:
            self._apply_subplots_adjust()
        return cast("Figure", self)

    def apply_journal(
        self,
        name: str,
        *,
        columns: float = 1.0,
        aspect: float | None = None,
    ) -> Figure:
        """Apply a curated publication journal layout preset to this figure in one call.

        Sets the exact physical width (from ``columns``), figure height (from
        ``aspect`` or grid ratio), print resolution (``300`` DPI), and journal
        typography/stroke theme (font family, label/tick/panel sizes, linewidths).

        Parameters
        ----------
        name : str
            Journal preset name (``"nature"``, ``"science"``, ``"pnas"``, ``"ieee"``,
            ``"aps"``, ``"cell"``, ``"lancet"``, ``"nejm"``) or alias (e.g. ``"prl"``).
        columns : float, default 1.0
            Column span (typically ``1``, ``1.5``, or ``2``).
        aspect : float, optional
            Explicit figure width-to-height ratio (``width / height``).

        Returns
        -------
        Figure
            This figure for chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 10.0, 60)
        >>> fig, ax = plt.subplots()
        >>> ax.plot(x, np.exp(-0.25 * x))
        >>> fig.apply_journal("nature", columns=2)
        >>> assert len(fig.to_svg()) > 0
        """
        _w_in, _h_in, eff_dpi = self._handle.apply_journal_preset(
            str(name),
            columns=float(columns),
            aspect=float(aspect) if aspect is not None else None,
        )
        self._dpi = float(eff_dpi)
        self._refwidth_target = None
        self._refheight_target = None
        self._notify_live_viewer()
        return cast("Figure", self)

    def clear(self) -> Figure:
        """Clear all axes contents, overlays, figure artists, guide queues, and suptitle on this figure.

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        was_implicit_canvas = bool(self._implicit_canvas_hidden)
        internal_backing_ids = {
            int(a._id)
            for a in self._axes
            if getattr(a, "_is_internal_backing_canvas", False)
        }
        for sub_ax in list(self._datashade_axes.values()):
            if self._axes_id_exists(sub_ax._id):
                sub_ax.cla(_clear_figure_insets=True)
            elif hasattr(sub_ax, "_datashade_layers"):
                sub_ax._datashade_layers.clear()
        for ax in self._axes:
            ax.cla(_clear_figure_insets=True)
        for ax in self._added_axes:
            ax._deleted = True
        if self._figure_patch_axes is not None:
            self._figure_patch_axes._deleted = True
        self._added_axes.clear()
        self._figure_patch_axes = None
        self._figure_axes_rects.clear()
        self.patches.clear()
        self.artists.clear()
        self.lines.clear()
        if hasattr(self, "texts"):
            for txt_proxy in self.texts:
                detach_fn = getattr(txt_proxy, "_detach", None)
                if callable(detach_fn):
                    detach_fn()
            self.texts.clear()
        dirty_texts = getattr(self, "_dirty_text_proxies", None)
        if isinstance(dirty_texts, list):
            for txt_proxy in dirty_texts:
                detach_fn = getattr(txt_proxy, "_detach", None)
                if callable(detach_fn):
                    detach_fn()
            dirty_texts.clear()
        self._fig_ann_count_next = 0
        self._clear_generation = int(getattr(self, "_clear_generation", 0)) + 1
        self._handle.clear_figure_annotations()
        for attr, rec_attr in (
            ("_custom_arrow_axes", "_custom_arrows"),
            ("_fancy_arrow_axes", "_fancy_arrows"),
            ("_transformed_patch_axes", "_transformed_patches"),
            ("_blended_annotation_axes", "_blended_annotations"),
            ("_live_collection_axes", "_live_line_collections"),
        ):
            tracked = getattr(self, attr, None)
            if isinstance(tracked, list):
                for a in tracked:
                    if hasattr(a, rec_attr):
                        recs = getattr(a, rec_attr)
                        if isinstance(recs, list):
                            for rec in recs:
                                if isinstance(rec, dict):
                                    rec["detached"] = True
                            recs.clear()
                tracked.clear()
        self._external_slots.clear()
        self._guide_queue.clear()
        if hasattr(self._handle, "remove_figure_legends"):
            try:
                self._handle.remove_figure_legends()
            except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
                _LOGGER.debug("Failed to remove figure legends during clf: %s", exc)
        self._last_legend_ref = None
        self._last_legend_entries = None
        self._pending_1d_colorbars.clear()
        self._datashade_axes.clear()
        self._handle.prune_datashade_colormaps(keep_colormaps=[])
        self._handle.set_suptitle(None)
        if was_implicit_canvas and self._axes:
            self._hide_implicit_canvas()
            self._is_fresh_figure = True
        for ax in self._axes:
            if int(ax._id) in internal_backing_ids:
                ax.set_axis_off()
                ax._is_internal_backing_canvas = True
                self._handle.set_axes_visibility(
                    ax._id, axis_on=False, internal_backing_canvas=True
                )
        return cast("Figure", self)

    def add_subplot(self, *args: Any, **kwargs: Any) -> Axes:
        """Retrieve or create a subplot :class:`Axes` on this figure.

        Parameters
        ----------
        *args : SubplotSpec or int
            Accepts a :class:`SubplotSpec` (from slicing a :class:`GridSpec`), a
            3-digit integer shorthand (e.g. ``221``), a 1-based flat index, or
            three integers ``(nrows, ncols, index)``.
        **kwargs : Any
            Optional ``proj`` / ``projection``, ``proj_kw``, ``extent``, figure-level
            ``abc``/``suptitle`` keys, and axes formatting keywords forwarded to
            :meth:`Axes.format`.

        Returns
        -------
        Axes
            Created or retrieved subplot axes instance.
        """
        from .gridspec import SubplotSpec

        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        map_projection = kwargs.pop("map_projection", None)
        kwargs.pop("basemap", None)
        extent = kwargs.pop("extent", None)
        sharex = kwargs.pop("sharex", None)
        sharey = kwargs.pop("sharey", None)
        if map_projection is not None and (
            proj is None or (isinstance(proj, str) and proj.strip().lower() == "geo")
        ):
            proj = map_projection

        fig_only_keys = ("abc", "abcloc", "abc_loc", "suptitle", "figtitle")
        fig_fmt_kw = {k: kwargs.pop(k) for k in fig_only_keys if k in kwargs}

        if len(args) == 1 and isinstance(args[0], SubplotSpec):
            ss = args[0]
            gs = ss.get_gridspec()

            def _get_or_span_grid_axes(root_ss: SubplotSpec) -> Axes:
                root_gs_inner = root_ss.get_gridspec()
                r0, r1, c0, c1 = root_ss.to_grid_span()
                rowspan = r1 - r0
                colspan = c1 - c0
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs_inner)
                if (
                    self._grid is not None
                    and 0 <= r0 < self._nrows
                    and r1 <= self._nrows
                    and 0 <= c0 < self._ncols
                    and c1 <= self._ncols
                ):
                    anchor = self._grid[r0, c0]
                    if rowspan > 1 or colspan > 1:
                        covered_others: list[Axes] = []
                        seen_ids: set[int] = {anchor._id}
                        for rr in range(r0, min(r1, self._nrows)):
                            for cc in range(c0, min(c1, self._ncols)):
                                cell_ax = self._grid._cell_map[rr][cc]
                                if cell_ax is not None and cell_ax._id not in seen_ids:
                                    seen_ids.add(cell_ax._id)
                                    covered_others.append(cell_ax)
                        for other_ax in covered_others:
                            self.delaxes(other_ax)
                        self._handle.set_axes_cell(anchor._id, r0, c0, rowspan, colspan)
                        if self._grid is not None:
                            for rr in range(r0, min(r1, self._nrows)):
                                for cc in range(c0, min(c1, self._ncols)):
                                    self._grid._cell_map[rr][cc] = anchor
                            if self._grid._cells is not None:
                                for i, a_item in enumerate(self._grid._axes):
                                    if a_item._id == anchor._id and i < len(
                                        self._grid._cells
                                    ):
                                        self._grid._cells[i] = (
                                            r0,
                                            c0,
                                            rowspan,
                                            colspan,
                                        )
                            self._grid._grid = []
                            self._grid._is_mosaic = True
                    return anchor
                return self._axes[0]

            parent_ss = getattr(gs, "_parent_subplotspec", None)
            if parent_ss is not None:
                topmost = ss.get_topmost_subplotspec()
                root_gs = topmost.get_gridspec()
                f_l, f_b, f_w, f_h = ss.resolve_nested_fraction()
                if not self._axes or self._is_fresh_figure:
                    self.subplots(root_gs)
                if (
                    self._grid is not None
                    and self._nrows == root_gs.nrows
                    and self._ncols == root_gs.ncols
                ):
                    host_ax = _get_or_span_grid_axes(topmost)
                    if (
                        not getattr(host_ax, "_nested_container_hidden", False)
                        and host_ax._current_series_count() == 0
                    ):
                        host_ax.format(spines="none", xticks=[], yticks=[], grid=False)
                        host_ax._nested_container_hidden = True
                    p_l, p_b, p_w, p_h = topmost.resolve_nested_fraction()
                    rel_l = (f_l - p_l) / p_w if p_w > 0.0 else 0.0
                    rel_b = (f_b - p_b) / p_h if p_h > 0.0 else 0.0
                    rel_w = f_w / p_w if p_w > 0.0 else 1.0
                    rel_h = f_h / p_h if p_h > 0.0 else 1.0
                    ax = host_ax.inset_axes(
                        [rel_l, rel_b, rel_w, rel_h], indicate_zoom=False
                    )
                else:
                    ax = self.add_axes([f_l, f_b, f_w, f_h])
                ax._subplotspec = ss
            else:
                ax = _get_or_span_grid_axes(ss)
                ax._subplotspec = ss
        else:
            if not args:
                nrows, ncols, index = 1, 1, 1
            elif len(args) == 1:
                pos = int(args[0])
                if 100 <= pos <= 999:
                    nrows = pos // 100
                    ncols = (pos // 10) % 10
                    index = pos % 10
                else:
                    nrows, ncols, index = self._nrows, self._ncols, pos
            elif len(args) == 3:
                nrows, ncols, index = int(args[0]), int(args[1]), int(args[2])
            else:
                raise TypeError(
                    f"add_subplot() expected 0, 1, or 3 positional args, got {len(args)}"
                )

            if nrows < 1 or ncols < 1 or not (1 <= index <= nrows * ncols):
                raise ValueError(
                    f"Invalid subplot specification ({nrows}, {ncols}, {index})"
                )

            if (not self._axes) or (
                self._is_fresh_figure and (nrows, ncols) != (self._nrows, self._ncols)
            ):
                self.subplots(nrows, ncols)
                ax = self._axes[index - 1]
            elif (
                nrows == self._nrows
                and ncols == self._ncols
                and index <= len(self._axes)
            ):
                self._is_fresh_figure = False
                ax = self._axes[index - 1]
            elif index == 1 and nrows == 1 and ncols == 1:
                self._is_fresh_figure = False
                ax = self._axes[0]
            else:
                r = (index - 1) // ncols
                c = (index - 1) % ncols
                bounds = [c / ncols, (nrows - 1 - r) / nrows, 1.0 / ncols, 1.0 / nrows]
                ax = self._axes[0].inset_axes(bounds, indicate_zoom=False)

        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if fig_fmt_kw:
            self.format(**fig_fmt_kw)
        if extent is not None and not isinstance(extent, str):
            try:
                if len(extent) == 4:
                    ax.format(
                        lonlim=(extent[0], extent[1]), latlim=(extent[2], extent[3])
                    )
            except (AttributeError, IndexError, TypeError, ValueError) as _exc:
                _LOGGER.debug(
                    "_figure_core_axes.add_subplot: suppressed %s: %s",
                    type(_exc).__name__,
                    _exc,
                )
        if sharex is not None and sharex is not False:
            _link_shared_axes_pair(sharex, ax, "x")
        if sharey is not None and sharey is not False:
            _link_shared_axes_pair(sharey, ax, "y")
        if kwargs:
            ax.format(**kwargs)
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def _is_untouched_implicit_canvas(self, ax: Axes) -> bool:
        """Return True when ``ax`` is an untouched implicit canvas created by ``plt.figure()``."""
        if ax._current_series_count() > 0:
            return False
        if ax.patches or ax.lines or ax.texts or ax.collections or ax._format_meta:
            return False
        return True

    def _hide_implicit_canvas(self) -> None:
        """Hide the implicit 1x1 backing axes created by ``plt.figure()`` cleanly."""
        if not self._axes:
            return
        base = self._axes[0]
        base.set_axis_off()
        base._is_internal_backing_canvas = True
        self._handle.set_axes_visibility(
            base._id, axis_on=False, internal_backing_canvas=True
        )
        self._implicit_canvas_hidden = True
        self._implicit_canvas_ax = base
        self._is_fresh_figure = False

    def _ensure_figure_overlay_axes(self) -> Axes:
        """Lazily create a transparent full-canvas [0, 1]^2 overlay axes for figure-level artists."""
        if self._figure_patch_axes is not None and self._axes_id_exists(
            self._figure_patch_axes._id
        ):
            return self._figure_patch_axes
        if not self._axes:
            self.subplots(1, 1)
            self._hide_implicit_canvas()
        elif (
            self._is_fresh_figure
            and not self._implicit_canvas_hidden
            and self._is_untouched_implicit_canvas(self._axes[0])
        ):
            self._hide_implicit_canvas()
        host = self._axes[-1]
        overlay = host.inset_axes(
            [0.0, 0.0, 1.0, 1.0],
            transform="figure",
            indicate_zoom=False,
            _is_figure_artist_overlay=True,
        )
        overlay.format(
            xlim=(0.0, 1.0),
            ylim=(0.0, 1.0),
            xmargin=0.0,
            ymargin=0.0,
        )
        overlay.set_axis_off()
        overlay._is_figure_overlay = True
        self._figure_patch_axes = overlay
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(overlay._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return overlay

    def add_patch(self, patch: object) -> object:
        """Render a Plotato or Matplotlib ``Patch`` in figure-fraction coordinates across the figure.

        Parameters
        ----------
        patch : Patch
            Plotato ``Patch`` or duck-typed ``matplotlib.patches.Patch`` object
            specified in figure-fraction ``[0, 1]^2`` coordinates (or with an
            explicit ``transform``).

        Returns
        -------
        Any
            The added patch object.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.patches import Rectangle
        >>> fig, ax = plt.subplots()
        >>> fig.add_patch(Rectangle((0.02, 0.02), 0.96, 0.96, fc="none", ec="#1f77b4", lw=1.5))
        >>> assert len(fig.patches) == 1
        """
        from .patches import draw_patch as _draw_patch

        if any(existing is patch for existing in self.patches):
            return patch
        self.patches.append(patch)
        if not any(existing is patch for existing in self.artists):
            self.artists.append(patch)
        overlay = self._ensure_figure_overlay_axes()
        _draw_patch(overlay, patch)
        return patch

    def add_artist(self, artist: Any) -> object:
        """Render a figure-level ``Patch``, ``Line2D``, or ``Text`` artist onto this figure.

        Parameters
        ----------
        artist : Any
            Plotato or Matplotlib ``Patch``, ``Line2D``, or ``Text`` artist.

        Returns
        -------
        Any
            The added artist object.

        Examples
        --------
        >>> import plotato as plt
        >>> from plotato.patches import Line2D
        >>> fig, ax = plt.subplots()
        >>> fig.add_artist(Line2D([0.05, 0.95], [0.96, 0.96], color="#333333", lw=1.2))
        >>> assert len(fig.artists) == 1
        """
        from .patches import Line2D as _Line2D
        from .patches import Patch as _Patch
        from .patches import _extract_artist_transform
        from .patches import draw_artist as _draw_artist

        cls_name = type(artist).__name__
        if (
            isinstance(artist, _Patch)
            or cls_name
            in {
                "Rectangle",
                "Circle",
                "Ellipse",
                "Polygon",
                "RegularPolygon",
                "Wedge",
                "Arc",
                "FancyBboxPatch",
                "FancyArrowPatch",
                "ConnectionPatch",
                "Patch",
            }
            or callable(getattr(artist, "get_facecolor", None))
        ):
            return self.add_patch(artist)

        if any(existing is artist for existing in self.artists):
            return artist
        self.artists.append(artist)

        if (
            isinstance(artist, _Line2D)
            or cls_name == "Line2D"
            or (
                callable(getattr(artist, "get_xdata", None))
                and callable(getattr(artist, "get_ydata", None))
            )
        ):
            if not any(existing is artist for existing in self.lines):
                self.lines.append(artist)
            overlay = self._ensure_figure_overlay_axes()
            _draw_artist(overlay, artist)
            return artist

        if callable(getattr(artist, "get_text", None)) and callable(
            getattr(artist, "get_position", None)
        ):
            if (
                self._axes
                and self._is_fresh_figure
                and not self._implicit_canvas_hidden
                and self._is_untouched_implicit_canvas(self._axes[0])
            ):
                self._hide_implicit_canvas()
            pos = artist.get_position()
            tx, ty = float(pos[0]), float(pos[1])
            get_col = getattr(artist, "get_color", None)
            get_fs = getattr(artist, "get_fontsize", None)
            get_ha = getattr(artist, "get_ha", None) or getattr(
                artist, "get_horizontalalignment", None
            )
            get_va = getattr(artist, "get_va", None) or getattr(
                artist, "get_verticalalignment", None
            )
            get_wt = getattr(artist, "get_fontweight", None) or getattr(
                artist, "get_weight", None
            )
            get_rot = getattr(artist, "get_rotation", None)
            self.text(
                tx,
                ty,
                str(artist.get_text()),
                color=get_col() if callable(get_col) else None,
                fontsize=get_fs() if callable(get_fs) else None,
                ha=get_ha() if callable(get_ha) else None,
                va=get_va() if callable(get_va) else None,
                weight=get_wt() if callable(get_wt) else None,
                rotation=get_rot() if callable(get_rot) else None,
                transform=_extract_artist_transform(artist),
            )
            return artist

        return artist

    def add_axes(self, rect: Sequence[float], **kwargs: Any) -> Axes:
        """Create a positioned :class:`Axes` at ``rect = [left, bottom, width, height]`` in figure fraction.

        Parameters
        ----------
        rect : sequence of 4 float
            Normalized bounding box ``[left, bottom, width, height]`` in ``[0, 1]``
            figure coordinates (or in the coordinate space specified by ``transform``).
        **kwargs : Any
            Optional ``proj`` / ``projection``, ``proj_kw``, ``transform`` (default
            ``"figure"``), ``indicate_zoom`` / ``zoom``, ``frameon``, and formatting
            options forwarded to :meth:`Axes.format`.

        Returns
        -------
        Axes
            Newly created positioned axes instance.
        """
        if len(rect) != 4:
            raise ValueError(
                f"add_axes rect must have 4 elements [x, y, w, h], got {len(rect)}"
            )
        if not self._axes:
            self.subplots(1, 1)
            self._hide_implicit_canvas()
        elif (
            self._is_fresh_figure
            and not self._implicit_canvas_hidden
            and self._is_untouched_implicit_canvas(self._axes[0])
        ):
            self._hide_implicit_canvas()
        proj = kwargs.pop("projection", kwargs.pop("proj", None))
        proj_kw = kwargs.pop("proj_kw", None)
        zoom = kwargs.pop("indicate_zoom", kwargs.pop("zoom", False))
        transform = kwargs.pop("transform", "figure")
        frameon = kwargs.pop("frameon", kwargs.pop("frame_on", None))
        sharex = kwargs.pop("sharex", None)
        sharey = kwargs.pop("sharey", None)
        rect_vals = [float(v) for v in rect]
        host = self._axes[0]
        ax = host.inset_axes(
            rect_vals,
            transform=transform,
            indicate_zoom=bool(zoom),
            _is_positioned_axes=True,
        )
        self._added_axes.append(ax)
        if proj is not None:
            _apply_axes_projection(
                ax, self._handle, proj, proj_kw, None, None, None, None, None
            )
        if sharex is not None and sharex is not False:
            _link_shared_axes_pair(sharex, ax, "x")
        if sharey is not None and sharey is not False:
            _link_shared_axes_pair(sharey, ax, "y")
        if kwargs:
            ax.format(**kwargs)
        if frameon is not None:
            ax.set_frame_on(bool(frameon))
        if (
            self._live_viewer is not None
            and self._live_viewer.is_alive()
            and not isinstance(ax._handle, _LiveSyncHandle)
        ):
            self._attach_live_sync()
        return ax

    def tight_layout(self, *args: object, **kwargs: object) -> Figure:
        """No-op compatibility method (Plotato's layout solver is already deterministic and overlap-free).

        Parameters
        ----------
        *args : Any
            Ignored positional Matplotlib compatibility arguments.
        **kwargs : Any
            Ignored keyword Matplotlib compatibility arguments (e.g. ``pad``, ``rect``).

        Returns
        -------
        Figure
            ``self`` for method chaining.
        """
        return cast("Figure", self)
