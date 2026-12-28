"""Formatting, spine guards, and title helpers for :class:`BrokenAxes`."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .._bridge import axes_bridge, figure_bridge
from .._spec_tree import find_axes_spec as _find_ax_spec_by_id
from .._typing import FigureFormatKwargs, Unpack
from ..data import coerce_coord_scalar
from ._broken_axis_grid import _configure_broken_grid_with_options
from ._broken_axis_guides import _BrokenAxesGuidesMixin
from ._broken_axis_segments import (
    _EMBEDDED_FORBIDDEN_FIGURE_KEYS,
    _FIGURE_FORMAT_KEYS,
    _HOST_ABC_KEYS,
    _HOST_TITLE_KEYS,
    _X_INTERIOR_TICK_KEYS,
    _Y_INTERIOR_TICK_KEYS,
    AxisSegment,
)

if TYPE_CHECKING:
    from .broken_axis import BrokenAxes


class _BrokenAxesFormatMixin(_BrokenAxesGuidesMixin):
    """Mixin providing formatting and label/title delegation for :class:`BrokenAxes`."""

    def _clear_owned_slashes(self) -> None:
        if not any(self._owned_slashes.values()):
            return
        fig_bridge = figure_bridge(self.fig)
        spec_doc = fig_bridge.spec_meta()
        for ax in self.axs.flat:
            owned = self._owned_slashes.get(ax._id)
            if not owned:
                continue
            ax_doc = _find_ax_spec_by_id(spec_doc, ax._id)
            if not isinstance(ax_doc, dict):
                continue
            anns = ax_doc.get("annotations")
            if not isinstance(anns, list) or not anns:
                continue
            remaining = list(owned)
            remove_indices: list[int] = []
            for idx, ann in enumerate(anns):
                matched_idx = next(
                    (i for i, target in enumerate(remaining) if ann == target),
                    None,
                )
                if matched_idx is not None:
                    remaining.pop(matched_idx)
                    remove_indices.append(idx)
            if remove_indices:
                fig_bridge.remove_axes_annotations_at(ax._id, remove_indices)
        self._owned_slashes = {ax._id: [] for ax in self.axs.flat}

    def _reapply_broken_spines_and_ticks(self) -> None:
        self._clear_owned_slashes()
        self._owned_slashes = _configure_broken_grid_with_options(
            figure_bridge(self.fig),
            self.axs,
            self._x_tuples,
            self._y_tuples,
            slash_d=self._diagonal_slash_size,
            tilt=self._tilt,
            despine=None,
            apply_ratios=False,
        )

    def _apply_axis_format_guards(
        self, kw: dict[str, Any], axis: str, per_panel_kw: list[list[dict[str, object]]]
    ) -> dict[str, object]:
        is_x = axis == "x"
        segs = self.xlims if is_x else self.ylims
        if segs is None:
            return {}

        for lim_key in (f"{axis}lim", f"{axis}min", f"{axis}max", f"{axis}bounds"):
            if kw.get(lim_key) is not None and not isinstance(kw[lim_key], dict):
                raise ValueError(
                    f"Cannot pass a single {lim_key!r} to BrokenAxes with broken {axis.upper()} segments; "
                    f"pass a per-axes dict or configure {axis}lims at creation."
                )

        for rev_key in (f"{axis}reverse", f"invert_{axis}"):
            if kw.get(rev_key) is not None and not isinstance(kw[rev_key], dict):
                rev_flag = bool(kw[rev_key])
                if len(segs) == 1:
                    seg = segs[0]
                    if rev_flag != seg.is_descending:
                        flipped = AxisSegment(seg.hi, seg.lo, seg.weight)
                        if is_x:
                            self.xlims, self._x_tuples = (
                                (flipped,),
                                [flipped.to_rust_tuple()],
                            )
                        else:
                            self.ylims, self._y_tuples = (
                                (flipped,),
                                [flipped.to_rust_tuple()],
                            )
                elif not all(s.is_descending == rev_flag for s in segs):
                    raise ValueError(
                        f"Cannot toggle {rev_key!r}={rev_flag!r} across multi-segment broken {axis.upper()} axes "
                        f"after creation; pass descending segments to broken_axes({axis}lims=...)."
                    )

        tk_key, tkl_key = f"{axis}ticks", f"{axis}ticklabels"
        raw_t = kw.get(tk_key)
        if raw_t is not None and not isinstance(raw_t, (dict, int, float, np.number)):
            t_vals = [coerce_coord_scalar(v) for v in raw_t]
            kw.pop(tk_key)
            tl_seq: list[object] | None = None
            raw_tl = kw.get(tkl_key)
            if isinstance(raw_tl, Sequence) and not isinstance(raw_tl, (str, bytes)):
                tl_seq = list(raw_tl)
                if len(tl_seq) != len(t_vals):
                    raise ValueError(
                        f"{tkl_key} length ({len(tl_seq)}) must match {tk_key} length ({len(t_vals)})"
                    )
                kw.pop(tkl_key)
            for idx, seg in enumerate(segs):
                match = [i for i, v in enumerate(t_vals) if seg.contains(v)]
                seg_t = [t_vals[i] for i in match]
                seg_tl = [tl_seq[i] for i in match] if tl_seq is not None else None
                for other in range(self._nrows if is_x else self._ncols):
                    cell = (
                        per_panel_kw[other][idx] if is_x else per_panel_kw[idx][other]
                    )
                    cell[tk_key] = seg_t
                    if seg_tl is not None:
                        cell[tkl_key] = seg_tl

        outer_keys = _Y_INTERIOR_TICK_KEYS if is_x else _X_INTERIOR_TICK_KEYS
        if not ((self._ncols > 1) if is_x else (self._nrows > 1)):
            return {}
        return {
            k: kw.pop(k)
            for k in list(kw)
            if k in outer_keys and not isinstance(kw[k], dict)
        }

    def format(self, **kwargs: Unpack[FigureFormatKwargs]) -> BrokenAxes:
        """Format the broken-axis figure and broadcast options cleanly across panels.

        Routes figure-level titles/labels (``xlabel``, ``ylabel``, ``title``,
        ``suptitle``) cleanly across outer edges while protecting inner broken
        spines, diagonal break slashes, and segment limits from accidental
        overwrites.

        Parameters
        ----------
        **kwargs : Any
            Plotato ``Figure.format`` and ``Axes.format`` keyword options such
            as ``xlabel``, ``ylabel``, ``title``, ``suptitle``, ``grid``,
            ``xscale``, ``yscale``, ``xlim``/``ylim`` (for unbroken axes or
            per-panel dicts), ``xticks``/``yticks``, ``spines``, ``legend``,
            and ``legend_kw``.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.

        Raises
        ------
        ValueError
            If figure-global layout options are passed on an embedded
            :class:`BrokenAxes` or if a single scalar ``xlim``/``ylim`` is
            passed for an already broken axis.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> from plotato.sci_proj import broken_axes
        >>> x = np.concatenate([np.linspace(0.0, 6.0, 40), np.linspace(40.0, 50.0, 40)])
        >>> y = np.sin(x) + 1.5
        >>> bax = broken_axes(xlims=[(0.0, 6.0), (40.0, 50.0)], refwidth=4.6)
        >>> bax.plot(x, y, color="#2563eb")
        >>> bax.format(
        ...     xlabel="Elapsed time ($t$, s)",
        ...     ylabel="Fluorescence ($F$, a.u.)",
        ...     title="Formatted Broken-Axis Time Series",
        ...     grid=True,
        ... )
        >>> bax.save("broken_axes_format.svg")
        """
        kw: dict[str, Any] = dict(kwargs)
        legend_arg = kw.pop("legend", None)
        legend_kw = kw.pop("legend_kw", None)

        for sup_k, lbl_k in (("supxlabel", "xlabel"), ("supylabel", "ylabel")):
            if sup_k in kw:
                val = kw.pop(sup_k)
                if val is not None and lbl_k not in kw:
                    kw[lbl_k] = val

        if self._host_ax is not None:
            forbidden = sorted(k for k in kw if k in _EMBEDDED_FORBIDDEN_FIGURE_KEYS)
            if forbidden:
                keys_str = ", ".join(repr(k) for k in forbidden)
                raise ValueError(
                    f"Global figure layout option(s) {keys_str} cannot be set on an embedded "
                    f"BrokenAxes; call fig.format(...) on the parent figure instead, or pass "
                    f"'wspace'/'hspace' to ax.broken_axis()."
                )
            mapping_abc = sorted(
                ak for ak in kw if ak in _HOST_ABC_KEYS and isinstance(kw[ak], Mapping)
            )
            if mapping_abc:
                keys_str = ", ".join(repr(k) for k in mapping_abc)
                raise ValueError(
                    f"Mapping-valued ABC option(s) {keys_str} cannot be set on an embedded "
                    f"BrokenAxes; pass a scalar value to label this slot."
                )
            host_kw: dict[str, Any] = {
                tk: kw.pop(tk)
                for tk in list(kw)
                if tk in _HOST_TITLE_KEYS and not isinstance(kw[tk], Mapping)
            }
            host_abc_kw = {ak: kw.pop(ak) for ak in list(kw) if ak in _HOST_ABC_KEYS}
            if "abc_loc" in host_abc_kw:
                abc_loc_val = host_abc_kw.pop("abc_loc")
                if "abcloc" not in host_abc_kw and abc_loc_val is not None:
                    host_abc_kw["abcloc"] = abc_loc_val
            if (
                "abcstyle" in host_abc_kw
                and host_abc_kw["abcstyle"] is not None
                and host_abc_kw.get("abc") in (None, True)
            ):
                host_abc_kw["abc"] = host_abc_kw["abcstyle"]
            host_kw.update(host_abc_kw)
            if host_kw:
                self._host_ax.format(**host_kw)
        else:
            fig_kw = {fk: kw.pop(fk) for fk in _FIGURE_FORMAT_KEYS if fk in kw}
            if (
                "title" in kw
                and "suptitle" not in fig_kw
                and "figtitle" not in fig_kw
                and isinstance(kw["title"], str)
            ):
                fig_kw["suptitle"] = kw.pop("title")
            if fig_kw:
                self.fig.format(**fig_kw)

        embedded_xlabel: str | None = None
        embedded_xlabel_pos: float | None = None
        embedded_ylabel: str | None = None
        embedded_ylabel_pos: float | None = None
        if self._host_ax is not None:
            if "xlabel" in kw and not isinstance(kw["xlabel"], dict):
                raw_xl = kw.pop("xlabel")
                if raw_xl is not None:
                    embedded_xlabel = str(raw_xl)
                    raw_xp = kw.pop("xlabel_pos", None)
                    w0 = self._col_widths[0] if self._col_widths else 1.0
                    embedded_xlabel_pos = (
                        float(raw_xp)
                        if raw_xp is not None
                        else (0.5 / w0 if w0 > 0.0 else 0.5)
                    )
            if "ylabel" in kw and not isinstance(kw["ylabel"], dict):
                raw_yl = kw.pop("ylabel")
                if raw_yl is not None:
                    embedded_ylabel = str(raw_yl)
                    raw_yp = kw.pop("ylabel_pos", None)
                    h0 = self._row_heights[0] if self._row_heights else 1.0
                    embedded_ylabel_pos = (
                        float(raw_yp)
                        if raw_yp is not None
                        else (1.0 - 0.5 / h0 if h0 > 0.0 else 0.5)
                    )

        scale_changed = False
        unbroken_partial_changed = False
        for axis, segs in (("x", self.xlims), ("y", self.ylims)):
            if segs is not None:
                continue
            lim_val = kw.get(f"{axis}lim")
            if lim_val is not None and not isinstance(lim_val, dict):
                lo_r, hi_r = lim_val[0], lim_val[1]
                if lo_r is not None:
                    setattr(
                        self, f"_user_unbroken_{axis}min", coerce_coord_scalar(lo_r)
                    )
                if hi_r is not None:
                    setattr(
                        self, f"_user_unbroken_{axis}max", coerce_coord_scalar(hi_r)
                    )
                if lo_r is None or hi_r is None:
                    kw.pop(f"{axis}lim")
                    if lo_r is not None:
                        kw.setdefault(f"{axis}min", lo_r)
                    if hi_r is not None:
                        kw.setdefault(f"{axis}max", hi_r)
                    unbroken_partial_changed = True
            min_val = kw.get(f"{axis}min")
            if min_val is not None and not isinstance(min_val, dict):
                setattr(self, f"_user_unbroken_{axis}min", coerce_coord_scalar(min_val))
                unbroken_partial_changed = True
            max_val = kw.get(f"{axis}max")
            if max_val is not None and not isinstance(max_val, dict):
                setattr(self, f"_user_unbroken_{axis}max", coerce_coord_scalar(max_val))
                unbroken_partial_changed = True

        if isinstance(kw.get("xscale"), str):
            new_xs = kw["xscale"].strip().lower()
            scale_changed = scale_changed or (new_xs != self._unbroken_xscale)
            self._unbroken_xscale = new_xs
        if isinstance(kw.get("yscale"), str):
            new_ys = kw["yscale"].strip().lower()
            scale_changed = scale_changed or (new_ys != self._unbroken_yscale)
            self._unbroken_yscale = new_ys

        per_panel_kw: list[list[dict[str, Any]]] = [
            [{} for _ in range(self._ncols)] for _ in range(self._nrows)
        ]
        y_outer_kw = self._apply_axis_format_guards(kw, "x", per_panel_kw)
        x_outer_kw = self._apply_axis_format_guards(kw, "y", per_panel_kw)

        reapply_spines = any(
            k in kw for k in ("spines", "xspineloc", "yspineloc", "xloc", "yloc")
        )
        if kw:
            self.axs.format(**kw)

        for r in range(self._nrows):
            for c_idx in range(self._ncols):
                cell_kw = dict(per_panel_kw[r][c_idx])
                if c_idx == 0 and y_outer_kw:
                    cell_kw.update(y_outer_kw)
                if r == self._nrows - 1 and x_outer_kw:
                    cell_kw.update(x_outer_kw)
                if cell_kw:
                    self.axs[r, c_idx].format(**cell_kw)

        if embedded_xlabel is not None:
            bl_ax = self.axs[self._nrows - 1, 0]
            bl_ax.format(xlabel=embedded_xlabel)
            if embedded_xlabel_pos is not None:
                axes_bridge(bl_ax).format(xlabel_pos=embedded_xlabel_pos)
        if embedded_ylabel is not None:
            tl_ax = self.axs[0, 0]
            tl_ax.format(ylabel=embedded_ylabel)
            if embedded_ylabel_pos is not None:
                axes_bridge(tl_ax).format(ylabel_pos=embedded_ylabel_pos)

        if reapply_spines:
            self._reapply_broken_spines_and_ticks()
        if scale_changed or unbroken_partial_changed:
            self._sync_unbroken_limits()
        if legend_arg:
            eff_lkw = dict(legend_kw) if isinstance(legend_kw, Mapping) else {}
            if isinstance(legend_arg, str):
                self.legend(loc=legend_arg, **eff_lkw)
            elif isinstance(legend_arg, Mapping):
                self.legend(**{**dict(legend_arg), **eff_lkw})
            else:
                self.legend(**eff_lkw)
        return cast("BrokenAxes", self)

    def set_xlabel(self, xlabel: str, **kwargs: Any) -> BrokenAxes:
        """Set the shared outer x-axis label across the bottom panels.

        Parameters
        ----------
        xlabel : str
            Shared x-axis label string (supports inline math such as
            ``"Time ($t$, s)"``).
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(xlabel=xlabel, **kwargs)

    def set_ylabel(self, ylabel: str, **kwargs: Any) -> BrokenAxes:
        """Set the shared outer y-axis label across the left panels.

        Parameters
        ----------
        ylabel : str
            Shared y-axis label string (supports inline math such as
            ``"Amplitude ($A$, mV)"``).
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(ylabel=ylabel, **kwargs)

    def set_title(self, label: str, **kwargs: Any) -> BrokenAxes:
        """Set the title above the broken-axis layout.

        Parameters
        ----------
        label : str
            Title text displayed above the broken-axis panels.
        **kwargs : Any
            Additional formatting keywords forwarded to :meth:`format`.

        Returns
        -------
        BrokenAxes
            This :class:`BrokenAxes` instance for fluent chaining.
        """
        return self.format(title=label, **kwargs)
