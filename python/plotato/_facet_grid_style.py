"""Title, label, format, and legend styling methods for FacetGrid."""

from __future__ import annotations

from typing import Any, TYPE_CHECKING, cast

from ._bridge import figure_bridge
from ._facet_extract import _FIGURE_FORMAT_KEYS, _VALID_LEGEND_LOCS
from ._facet_helpers import _format_abc_label
from .axes import _normalize_guide_loc
from .legends import LegendEntry
from .rc import rc

if TYPE_CHECKING:
    from .facet import FacetGrid


if TYPE_CHECKING:
    from ._typing_hosts import _FacetGridMixinHost as _MixinBase
else:
    _MixinBase = object


class _FacetGridStyleMixin(_MixinBase):
    """Mixin providing methods for ``FacetGrid``."""

    def set_titles(
        self,
        template: str | None = None,
        row_template: str | None = None,
        col_template: str | None = None,
    ) -> FacetGrid:
        """Set facet panel titles (or margin titles when ``margin_titles=True``).

        Supports ``{col_var}``, ``{col_name}``, ``{row_var}``, and
        ``{row_name}`` placeholders.

        Parameters
        ----------
        template : str, optional
            Combined panel title format string (for example ``"{col_var}: {col_name}"``).
        row_template : str, optional
            Row-only title format string used for row facets or right-margin super-labels.
        col_template : str, optional
            Column-only title format string used for column facets or top-margin super-labels.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.
        """
        use_margin = (
            self.margin_titles
            and self.col_wrap is None
            and (self.row_var is not None or self.col_var is not None)
        )

        if use_margin:
            # Clear individual panel titles and place clean outer super-labels.
            for ax in self._active_axes:
                ax.set_title("")
            fig_kw: dict[str, Any] = {}
            has_row = self.row_var is not None
            has_col = self.col_var is not None

            if has_col:
                if col_template is not None:
                    c_tmpl = col_template
                elif template is not None and (
                    not has_row
                    or ("{row_var}" not in template and "{row_name}" not in template)
                ):
                    c_tmpl = template
                else:
                    c_tmpl = "{col_var} = {col_name}"
                fig_kw["toplabels"] = [
                    c_tmpl.format(
                        col_var=self.col_var,
                        col_name=c,
                        row_var=self.row_var or "",
                        row_name="",
                    )
                    for c in self.col_names
                ]

            if has_row:
                if row_template is not None:
                    r_tmpl = row_template
                elif template is not None and (
                    not has_col
                    or ("{col_var}" not in template and "{col_name}" not in template)
                ):
                    r_tmpl = template
                else:
                    r_tmpl = "{row_var} = {row_name}"
                fig_kw["rightlabels"] = [
                    r_tmpl.format(
                        row_var=self.row_var,
                        row_name=r,
                        col_var=self.col_var or "",
                        col_name="",
                    )
                    for r in self.row_names
                ]
            if fig_kw:
                self.fig.format(**fig_kw)
            return cast("FacetGrid", self)

        # Per-panel titles.
        if self.row_var is not None and self.col_var is not None:
            if template is not None:
                eff_template = template
            elif row_template is not None or col_template is not None:
                r_part = row_template or "{row_var} = {row_name}"
                c_part = col_template or "{col_var} = {col_name}"
                eff_template = f"{r_part} | {c_part}"
            else:
                eff_template = "{row_var} = {row_name} | {col_var} = {col_name}"
            for (r_val, c_val), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        row_var=self.row_var,
                        row_name=r_val,
                        col_var=self.col_var,
                        col_name=c_val,
                    )
                )
        elif self.col_var is not None:
            eff_template = col_template or template or "{col_var} = {col_name}"
            for (_, c_val), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        col_var=self.col_var,
                        col_name=c_val,
                        row_var="",
                        row_name="",
                    )
                )
        elif self.row_var is not None:
            eff_template = row_template or template or "{row_var} = {row_name}"
            for (r_val, _), ax in self.axes_map.items():
                ax.set_title(
                    eff_template.format(
                        row_var=self.row_var,
                        row_name=r_val,
                        col_var="",
                        col_name="",
                    )
                )
        elif template is not None:
            for ax in self._active_axes:
                ax.set_title(
                    template.format(row_var="", row_name="", col_var="", col_name="")
                )

        return cast("FacetGrid", self)

    def set_axis_labels(
        self,
        x_var: str | None = None,
        y_var: str | None = None,
        clear_inner: bool = True,
    ) -> FacetGrid:
        """Set x- and y-axis labels across the facet grid.

        When ``clear_inner=True`` (default), x-axis labels are placed only on
        the bottom-most active panel in each column and y-axis labels only on
        the left-most panel in each row.

        Parameters
        ----------
        x_var : str, optional
            Horizontal x-axis label text applied to outer bottom panels (or all panels
            when ``clear_inner=False``).
        y_var : str, optional
            Vertical y-axis label text applied to outer left panels (or all panels
            when ``clear_inner=False``).
        clear_inner : bool, default True
            Suppress duplicate labels on interior panels when ``True``.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.
        """
        # Determine bottom-most active row per column (handles col_wrap trailing empty cells).
        bottom_row_for_col: dict[int, int] = {}
        left_col_for_row: dict[int, int] = {}
        for r_idx, c_idx in self._facet_coords.values():
            prev_r = bottom_row_for_col.get(c_idx, -1)
            if r_idx > prev_r:
                bottom_row_for_col[c_idx] = r_idx
            prev_c = left_col_for_row.get(r_idx, self.ncols + 1)
            if c_idx < prev_c:
                left_col_for_row[r_idx] = c_idx

        if x_var is not None:
            self._has_custom_xlabel = True
            for key, ax in self.axes_map.items():
                r_idx, c_idx = self._facet_coords[key]
                if not clear_inner or r_idx == bottom_row_for_col[c_idx]:
                    ax.set_xlabel(str(x_var))
                else:
                    ax.set_xlabel("")

        if y_var is not None:
            self._has_custom_ylabel = True
            for key, ax in self.axes_map.items():
                r_idx, c_idx = self._facet_coords[key]
                if not clear_inner or c_idx == left_col_for_row[r_idx]:
                    ax.set_ylabel(str(y_var))
                else:
                    ax.set_ylabel("")

        return cast("FacetGrid", self)

    def format(self, **kwargs: Any) -> FacetGrid:
        """Format the facet grid (forwards to ``self.axs.format(**kwargs)``).

        Preserves hidden trailing axes when ``col_wrap`` leaves unused cells.

        Parameters
        ----------
        **kwargs : Any
            Figure-level options (``suptitle``, ``abc``, ``wspace``, ``hspace``) and
            axes-level formatting options broadcast across all active facet panels.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "grp": ["A"] * 25 + ["B"] * 25}
        >>> g = plt.facet(data, x="x", y="y", col="grp", kind="line").format(grid=True, abc="a.")
        >>> assert len(g.to_svg()) > 0
        """
        if not self._unused_axes:
            self.axs.format(**kwargs)
            return cast("FacetGrid", self)

        kw = dict(kwargs)
        fig_kw: dict[str, Any] = {}
        abc_val = kw.pop("abc", None)
        for fk in list(kw.keys()):
            if fk in _FIGURE_FORMAT_KEYS:
                fig_kw[fk] = kw.pop(fk)

        if fig_kw:
            self.fig.format(**fig_kw)

        if abc_val is not None:
            self._abc = abc_val
            # Keep figure-level abc disabled so blank trailing cells never get letters.
            figure_bridge(self.fig).set_abc(None, str(rc["abcloc"]))
            for idx, ax in enumerate(self._active_axes):
                if abc_val is False:
                    ax.format(abc=False)
                else:
                    ax.format(abc=_format_abc_label(abc_val, idx))

        if kw:
            for ax in self._active_axes:
                ax.format(**kw)

        return cast("FacetGrid", self)

    def add_legend(
        self,
        title: str | None = None,
        loc: str = "r",
        **kwargs: Any,
    ) -> FacetGrid:
        """Add (or atomically replace) this grid's shared figure-level legend.

        Replaces only the figure legend owned by this ``FacetGrid`` in-place via
        ``restore_from_json``, preserving unrelated axes legends, extra figure
        legends, colorbars, and live ``twinx``/``twiny`` handles. Invalid calls
        (such as an unsupported ``loc``) leave any prior legend untouched.

        Parameters
        ----------
        title : str, optional
            Legend title. Defaults to ``self.hue_var`` when ``hue`` is set.
        loc : str, default "r"
            Outer figure-legend location (e.g. ``"r"``, ``"b"``, ``"t"``, ``"l"``).
        **kwargs : Any
            Additional arguments forwarded to :meth:`plotato.Figure.legend`.

        Returns
        -------
        FacetGrid
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> x = np.linspace(0.0, 5.0, 25)
        >>> data = {"x": np.tile(x, 2), "y": np.concatenate([np.sin(x), np.cos(x)]), "arm": ["Ctrl"] * 25 + ["Drug"] * 25}
        >>> g = plt.FacetGrid(data, hue="arm").map("plot", "x", "y").add_legend(title="Treatment", loc="r")
        >>> assert len(g.to_svg()) > 0
        """
        eff_title = self.hue_var if title is None else title

        # Validate legend location upfront so even `queue=True` calls fail atomically
        # without disturbing any existing immediate or queued legend.
        norm_loc = _normalize_guide_loc(loc, "r")
        if norm_loc not in _VALID_LEGEND_LOCS:
            raise ValueError(f"Unsupported legend location: {loc!r}")

        # Snapshot existing guide count directly on `_handle` WITHOUT flushing
        # deferred `_guide_queue` entries, so queued user legends/colorbars stay
        # untouched and we know the exact index of the legend added below.
        fig_bridge = figure_bridge(self.fig)
        n_before = len(fig_bridge.spec_meta().get("guides", []))
        guide_queue = getattr(self.fig, "_guide_queue", None)
        prev_queued_slot: dict[str, Any] | None = None
        prev_queued_key = self._queued_facet_legend_key
        # Verify exact slot object identity before popping so we NEVER remove an
        # unrelated user legend that reused the same `loc` after a prior flush.
        if (
            isinstance(guide_queue, dict)
            and prev_queued_key is not None
            and self._queued_facet_slot is not None
            and guide_queue.get(prev_queued_key) is self._queued_facet_slot
        ):
            prev_queued_slot = guide_queue.pop(prev_queued_key)

        # Temporarily stash any user-queued legend slots at `norm_loc` so
        # `self.fig.legend(...)` neither merges into nor flushes unrelated user
        # queued legends sharing the same location.
        stashed_user_slots: dict[Any, Any] = {}
        if isinstance(guide_queue, dict):
            for qk in list(guide_queue.keys()):
                if (
                    isinstance(qk, tuple)
                    and len(qk) == 3
                    and qk[0] == "legend"
                    and qk[2] == norm_loc
                ):
                    stashed_user_slots[qk] = guide_queue.pop(qk)
        before_qkeys = (
            set(guide_queue.keys()) if isinstance(guide_queue, dict) else set()
        )

        # Build and add the new legend FIRST so argument/loc validation is atomic:
        # if fig.legend() raises, restore stashed user slots and any previously
        # queued facet legend while leaving immediate legends untouched.
        try:
            if "handles" in kwargs:
                self.fig.legend(loc=loc, title=eff_title, **kwargs)
            elif self.hue_names:
                entries: list[LegendEntry] = []
                for hue_val in self.hue_names:
                    color = (
                        self._legend_color_override
                        if self._legend_color_override is not None
                        else self.palette[hue_val]
                    )
                    entry_kw: dict[str, Any] = {
                        "label": str(hue_val),
                        "color": color,
                        "kind": self._legend_kind,
                        "alpha": self._legend_alpha,
                    }
                    if self._legend_kind == "scatter":
                        entry_kw["marker"] = self._legend_marker or "o"
                    elif self._legend_kind == "line":
                        if self._legend_linestyle is not None:
                            entry_kw["linestyle"] = self._legend_linestyle
                        if self._legend_marker is not None:
                            entry_kw["marker"] = self._legend_marker
                    entries.append(LegendEntry(**entry_kw))
                self.fig.legend(handles=entries, loc=loc, title=eff_title, **kwargs)
            else:
                self.fig.legend(loc=loc, title=eff_title, **kwargs)
        except Exception:
            if isinstance(guide_queue, dict):
                guide_queue.update(stashed_user_slots)
                if prev_queued_slot is not None and prev_queued_key is not None:
                    guide_queue[prev_queued_key] = prev_queued_slot
            raise

        # Move any newly queued facet legend slot to an isolated private queue key
        # before restoring stashed user slots so user and facet queued legends at
        # the same `loc` remain strictly independent.
        new_isolated_key: Any = None
        new_isolated_slot: dict[str, Any] | None = None
        if isinstance(guide_queue, dict):
            added_qkeys = [k for k in guide_queue if k not in before_qkeys]
            if added_qkeys:
                raw_qkey = added_qkeys[-1]
                raw_slot = guide_queue.pop(raw_qkey)
                if isinstance(raw_qkey, tuple) and len(raw_qkey) == 3:
                    iso_qkey: Any = (
                        raw_qkey[0],
                        raw_qkey[1],
                        ("facet", id(self), raw_qkey[2]),
                    )
                else:
                    iso_qkey = raw_qkey
                guide_queue[iso_qkey] = raw_slot
                new_isolated_key = iso_qkey
                new_isolated_slot = raw_slot if isinstance(raw_slot, dict) else None
            # Restore stashed user slots verbatim.
            guide_queue.update(stashed_user_slots)

        guides = fig_bridge.spec_meta().get("guides", [])
        if len(guides) > n_before:
            # Immediate legend added at index `n_before`: replace prior immediate legend if any.
            self._queued_facet_legend_key = None
            self._queued_facet_slot = None
            new_idx = n_before
            if (
                self._facet_legend_index is not None
                and 0 <= self._facet_legend_index < new_idx
                and isinstance(guides[self._facet_legend_index], dict)
                and "Legend" in guides[self._facet_legend_index]
            ):
                full_doc = fig_bridge.spec_dict()
                full_guides = full_doc.get("guides", [])
                new_guide = full_guides.pop(new_idx)
                full_guides[self._facet_legend_index] = new_guide
                fig_bridge.restore_spec_dict(full_doc)
            else:
                self._facet_legend_index = new_idx
        else:
            # Deferred (`queue=True`) legend added to `_guide_queue`: remove any prior
            # immediate facet legend so flushing never produces duplicates, and attach
            # an `on_flush` callback so we learn its emitted guide index upon flush.
            if (
                self._facet_legend_index is not None
                and 0 <= self._facet_legend_index < len(guides)
                and isinstance(guides[self._facet_legend_index], dict)
                and "Legend" in guides[self._facet_legend_index]
            ):
                full_doc = fig_bridge.spec_dict()
                full_guides = full_doc.get("guides", [])
                full_guides.pop(self._facet_legend_index)
                fig_bridge.restore_spec_dict(full_doc)
                self._facet_legend_index = None
            self._queued_facet_legend_key = new_isolated_key
            self._queued_facet_slot = new_isolated_slot
            if self._queued_facet_slot is not None:
                tracked_slot = self._queued_facet_slot

                def _on_flush(
                    emitted_idx: int,
                    _slot: dict[str, Any] = tracked_slot,
                ) -> None:
                    if self._queued_facet_slot is _slot:
                        self._facet_legend_index = emitted_idx
                        self._queued_facet_legend_key = None
                        self._queued_facet_slot = None

                tracked_slot.setdefault("on_flush", []).append(_on_flush)

        return cast("FacetGrid", self)
