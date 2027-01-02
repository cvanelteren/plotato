"""Figure-wide formatting broadcast method (`Figure.format`)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast
from ._typing import ColorLike, LabelLike
import numpy as np
from . import axes as _axes_mod


from ._figure_grid import AxesGrid


from ._figure_helpers import (
    _coerce_color_arg,
    _coerce_label_list,
    _coerce_spacing_pt,
    _coerce_unit_in,
    _format_axes_list,
    _norm_index,
)
from ._typing import (
    Unpack,
    _FigureAxesBroadcastKwargs,
)
from .axes import (
    Axes,
)
from .rc import rc
from .units import units

if TYPE_CHECKING:
    pass
if TYPE_CHECKING:
    from .figure import Figure


if TYPE_CHECKING:
    from ._typing_protocols import _FigureMixinHost as _MixinBase
else:
    _MixinBase = object


class _FigureCoreFormatMixin(_MixinBase):
    """Figure-wide formatting broadcast method (`Figure.format`)."""

    def format(
        self,
        *,
        axs: object = None,
        suptitle: str | None = None,
        figtitle: str | None = None,
        suptitlesize: object = None,
        suptitleweight: object = None,
        suptitlepad: object = None,
        suptitlecolor: ColorLike | None = None,
        abc: bool | int | str | Sequence[str | bool | None] | None = None,
        abcloc: str | None = None,
        abc_loc: str | None = None,
        abcborder: object = None,
        abcbbox: object = None,
        abcsize: object = None,
        abcweight: object = None,
        abccolor: ColorLike | None = None,
        abcpad: object = None,
        align_row_titles: bool | None = None,
        theme: str | None = None,
        dpi: float | None = None,
        size_in: tuple[object, object] | None = None,
        figsize: tuple[object, object] | None = None,
        leftlabels: LabelLike | None = None,
        rightlabels: LabelLike | None = None,
        toplabels: LabelLike | None = None,
        bottomlabels: LabelLike | None = None,
        collabels: LabelLike | None = None,
        rowlabels: LabelLike | None = None,
        toplabelweight: object = None,
        leftlabelweight: object = None,
        rightlabelweight: object = None,
        bottomlabelweight: object = None,
        toplabelsize: object = None,
        leftlabelsize: object = None,
        rightlabelsize: object = None,
        bottomlabelsize: object = None,
        wspace: float | str | Sequence[float | str] | None = None,
        hspace: float | str | Sequence[float | str] | None = None,
        space: float | str | Sequence[float | str] | None = None,
        left: object = None,
        right: object = None,
        top: object = None,
        bottom: object = None,
        outerpad: object = None,
        innerpad: object = None,
        panelpad: object = None,
        tight: bool | None = None,
        includepanels: object = None,
        text_mode: str | None = None,
        typst_preamble: str | None = None,
        **axes_kwargs: Unpack[_FigureAxesBroadcastKwargs],
    ) -> Figure:
        """Configure figure-level styling and broadcast axes-level options to subplots.

        Parameters
        ----------
        axs : Axes, SubplotGrid, int, or sequence, optional
            Subset of axes to receive broadcast ``**axes_kwargs`` (default: all active axes).
        suptitle : str, optional
            Centered figure super-title.
        figtitle : str, optional
            UltraPlot alias for ``suptitle``.
        suptitlesize : float or str, optional
            Suptitle font size in points or named size string.
        suptitleweight : str, optional
            Suptitle font weight (e.g. ``"bold"`` or ``"normal"``).
        suptitlepad : float or str, optional
            Padding between the suptitle and top subplot edge in points or unit string.
        suptitlecolor : str or RGBA tuple, optional
            Color override for the figure suptitle text.
        abc : bool, int, str, or sequence of str, optional
            Enable subplot panel labels (e.g. ``True``, ``"a."``, ``"(a)"``, ``"A)"``),
            assign explicit per-subplot literal labels via a sequence of strings
            (e.g. ``["C.", "D.", "A.", "B."]``), or disable them with ``False`` / ``0``.
        abcloc : str, optional
            Anchor corner or edge for panel labels (e.g. ``"ul"``, ``"ur"``, ``"l"``).
        abc_loc : str, optional
            Snake-case alias for ``abcloc``.
        abcborder : bool, optional
            Draw a contrasting halo/outline around panel label glyphs.
        abcbbox : bool or dict, optional
            Draw a background box behind panel labels.
        abcsize : float or str, optional
            Panel label font size in points or named size string.
        abcweight : str, optional
            Panel label font weight (e.g. ``"bold"``).
        abccolor : str or RGBA tuple, optional
            Panel label text color as CSS/hex string or RGBA tuple.
        abcpad : float or str, optional
            Padding offset in points or unit string for panel labels.
        align_row_titles : bool, optional
            When ``True``, align panel titles across each grid row.
        theme : str, optional
            Apply a named Plotato theme (e.g. ``"default"``, ``"dark"``, ``"nature"``).
        dpi : float, optional
            Update the figure's default raster resolution in dots per inch.
        size_in : tuple of (float or str, float or str), optional
            Update overall figure ``(width, height)`` in inches or unit strings.
        figsize : tuple of (float or str, float or str), optional
            Matplotlib-compatible alias for ``size_in``.
        leftlabels : sequence of str, optional
            Row super-labels placed along the left side of the grid.
        rightlabels : sequence of str, optional
            Row super-labels placed along the right side of the grid.
        toplabels : sequence of str, optional
            Column super-labels placed across the top of the grid.
        bottomlabels : sequence of str, optional
            Column super-labels placed across the bottom of the grid.
        collabels : sequence of str, optional
            UltraPlot alias for ``toplabels`` placing column super-labels across the top edge.
        rowlabels : sequence of str, optional
            UltraPlot alias for ``leftlabels`` placing row super-labels along the left edge.
        toplabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for top column super-labels.
        leftlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for left row super-labels.
        rightlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for right row super-labels.
        bottomlabelweight : str, optional
            Font weight (such as ``"normal"`` or ``"bold"``) for bottom column super-labels.
        toplabelsize : float or str, optional
            Font size in points or named size for top column super-labels.
        leftlabelsize : float or str, optional
            Font size in points or named size for left row super-labels.
        rightlabelsize : float or str, optional
            Font size in points or named size for right row super-labels.
        bottomlabelsize : float or str, optional
            Font size in points or named size for bottom column super-labels.
        wspace : float, str, or sequence, optional
            Horizontal spacing between subplot columns (inches or unit string).
        hspace : float, str, or sequence, optional
            Vertical spacing between subplot rows (inches or unit string).
        space : float or str, optional
            Uniform spacing fallback applied to both ``wspace`` and ``hspace``.
        left : float or str, optional
            Left outer margin override in inches or unit string.
        right : float or str, optional
            Right outer margin override in inches or unit string.
        top : float or str, optional
            Top outer margin override in inches or unit string.
        bottom : float or str, optional
            Bottom outer margin override in inches or unit string.
        outerpad : float or str, optional
            Outer padding around the entire grid in points or unit string.
        innerpad : float or str, optional
            Minimum padding between adjacent subplots in points or unit string.
        panelpad : float or str, optional
            Padding between subplots and attached side panels/colorbars.
        tight : bool, optional
            Enable or disable automatic tight layout spacing.
        includepanels : bool, optional
            Include attached side panels when computing equal subplot sizing.
        text_mode : {'mathtext', 'typst', 'plain'}, optional
            Update the text interpretation mode for this figure.
        typst_preamble : str, optional
            Update or clear the Typst preamble emitted during Typst export.
        **axes_kwargs : AxesFormatKwargs
            Any :meth:`Axes.format` keyword arguments broadcast to targeted subplots.

        Returns
        -------
        Figure
            ``self`` for method chaining.

        Examples
        --------
        >>> import numpy as np
        >>> import plotato as plt
        >>> t = np.linspace(0.0, 8.0, 120)
        >>> fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(7.0, 3.0))
        >>> axs[0].plot(t, np.exp(-0.2 * t), color="#2563eb")
        >>> axs[1].plot(t, np.exp(-0.5 * t), color="#dc2626")
        >>> fig.format(suptitle="Relaxation Kinetics", abc="a.", xlabel="Time ($t$, s)", grid=True)
        >>> assert len(fig.to_svg()) > 0
        """
        eff_suptitle = suptitle if suptitle is not None else figtitle
        if eff_suptitle is not None:
            self._handle.set_suptitle(str(eff_suptitle))
        eff_abcloc = abcloc if abcloc is not None else abc_loc
        if abc is not None:
            if isinstance(abc, (Sequence, np.ndarray)) and not isinstance(
                abc, (str, bytes)
            ):
                abc_seq = list(abc)
                loc_str = (
                    str(eff_abcloc)
                    if eff_abcloc is not None
                    else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None)
                )
                self._handle.set_abc(None, None)
                for idx_ax, ax_item in enumerate(self._axes):
                    if idx_ax < len(abc_seq):
                        lbl = abc_seq[idx_ax]
                        lbl_str = "" if (lbl is None or lbl is False) else str(lbl)
                        self._handle.format_axes(
                            ax_item._id,
                            abc=lbl_str,
                            abcloc=loc_str,
                            abc_literal=bool(lbl_str),
                        )
                    else:
                        self._handle.format_axes(
                            ax_item._id,
                            abc="",
                            abc_literal=False,
                        )
            else:
                for ax_item in self._axes:
                    self._handle.format_axes(
                        ax_item._id,
                        abc="",
                        abc_literal=False,
                    )
                if abc is False or (
                    isinstance(abc, (int, np.integer)) and int(abc) == 0
                ):
                    self._handle.set_abc(None, None)
                elif abc is True or (
                    isinstance(abc, (int, np.integer)) and int(abc) == 1
                ):
                    self._handle.set_abc(
                        "a",
                        str(eff_abcloc)
                        if eff_abcloc is not None
                        else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                    )
                else:
                    self._handle.set_abc(
                        str(abc),
                        str(eff_abcloc)
                        if eff_abcloc is not None
                        else (str(rc["abcloc"]) if rc.is_explicit("abcloc") else None),
                    )
        elif eff_abcloc is not None:
            existing_abc = json.loads(self._handle.spec_meta_json()).get("abc")
            if isinstance(existing_abc, dict) and existing_abc.get("style"):
                self._handle.set_abc(str(existing_abc["style"]), str(eff_abcloc))

        for _abc_k, _abc_v in (
            ("abcborder", abcborder),
            ("abcbbox", abcbbox),
            ("abcsize", abcsize),
            ("abcweight", abcweight),
            ("abccolor", abccolor),
            ("abcpad", abcpad),
        ):
            if _abc_v is not None and _abc_k not in axes_kwargs:
                axes_kwargs[_abc_k] = _abc_v

        theme_ov: dict[str, object] = {}
        if suptitlesize is not None:
            st_fs = _axes_mod._coerce_fontsize_pt(suptitlesize)
            if st_fs is not None:
                theme_ov["suptitle_size"] = st_fs
        if suptitleweight is not None:
            theme_ov["suptitle_weight"] = str(suptitleweight)
        if suptitlepad is not None:
            theme_ov["suptitle_pad"] = float(
                units(
                    suptitlepad,
                    numeric="pt",
                    dest="pt",
                    fontsize=float(rc["font.size"]),
                )
            )
        if suptitlecolor is not None:
            st_col = _coerce_color_arg(suptitlecolor)
            if st_col is not None:
                theme_ov["suptitle_color"] = st_col
        if abcsize is not None:
            abc_fs = _axes_mod._coerce_fontsize_pt(abcsize)
            if abc_fs is not None:
                theme_ov["abc_size"] = abc_fs
        if abcweight is not None:
            theme_ov["abc_weight"] = str(abcweight)
        if abccolor is not None:
            abc_col = _coerce_color_arg(abccolor)
            if abc_col is not None:
                theme_ov["abc_color"] = abc_col
        if axs is None:
            tw = axes_kwargs.get("titleweight")
            if tw is not None:
                theme_ov["title_weight"] = str(tw)
            tc = axes_kwargs.get("titlecolor")
            if tc is not None:
                t_col = _coerce_color_arg(tc)
                if t_col is not None:
                    theme_ov["title_color"] = t_col
            ts = axes_kwargs.get("titlesize")
            if ts is not None:
                t_fs = _axes_mod._coerce_fontsize_pt(ts)
                if t_fs is not None:
                    theme_ov["title_size"] = t_fs
            lp = axes_kwargs.get("labelpad")
            if lp is not None:
                theme_ov["label_pad"] = float(
                    units(
                        lp,
                        numeric="pt",
                        dest="pt",
                        fontsize=float(rc["font.size"]),
                    )
                )
            gls = axes_kwargs.get("gridlinestyle")
            if gls is not None:
                if isinstance(gls, str):
                    theme_ov["grid_linestyle"] = gls
                else:
                    from ._patches_coerce import _normalize_linestyle

                    norm_gls = _normalize_linestyle(gls)
                    if norm_gls is not None:
                        theme_ov["grid_linestyle"] = norm_gls
        if theme_ov:
            self._handle.set_theme_override(theme_ov)

        if align_row_titles is not None:
            self._handle.set_align_row_titles(bool(align_row_titles))
        if theme is not None:
            self._handle.set_theme(theme)
        if text_mode is not None:
            self.set_text_mode(text_mode)
        if typst_preamble is not None:
            self.set_typst_preamble(typst_preamble)
        if dpi is not None:
            self._handle.set_dpi(float(dpi))
        sz = size_in if size_in is not None else figsize
        if sz is not None:
            w_in = _coerce_unit_in(sz[0])
            h_in = _coerce_unit_in(sz[1])
            assert w_in is not None and h_in is not None
            self._handle.set_size_in(w_in, h_in)
            self._refwidth_target = None
            self._refheight_target = None
            if self._subplots_adjust_params:
                self._apply_subplots_adjust()

        eff_leftlabels = leftlabels if leftlabels is not None else rowlabels
        eff_toplabels = toplabels if toplabels is not None else collabels
        if any(
            v is not None
            for v in (eff_leftlabels, rightlabels, eff_toplabels, bottomlabels)
        ):
            self._handle.set_grid_super_labels(
                left=_coerce_label_list(eff_leftlabels),
                right=_coerce_label_list(rightlabels),
                top=_coerce_label_list(eff_toplabels),
                bottom=_coerce_label_list(bottomlabels),
            )

        if includepanels is not None:
            self._layout_options["includepanels"] = bool(includepanels)
        if outerpad is not None:
            self._layout_options["outerpad"] = outerpad
        if innerpad is not None:
            self._layout_options["innerpad"] = innerpad
        if panelpad is not None:
            self._layout_options["panelpad"] = panelpad
        if tight is not None:
            self._tight_effective = bool(tight)
            self._layout_options["tight"] = bool(tight)

        eff_tight = bool(self._tight_effective)
        op_pt = _coerce_spacing_pt(outerpad)
        ip_pt = _coerce_spacing_pt(innerpad)
        if ip_pt is not None:
            self._innerpad_pt = ip_pt
        pp_pt = _coerce_spacing_pt(panelpad)

        explicit_w = wspace if wspace is not None else space
        explicit_h = hspace if hspace is not None else space
        ws_pt = _coerce_spacing_pt(explicit_w)
        hs_pt = _coerce_spacing_pt(explicit_h)
        clear_wspace = False
        clear_hspace = False

        if ws_pt is not None:
            self._wspace_explicit = True
            self._wspace_derived = False
        elif eff_tight:
            if self._wspace_derived:
                clear_wspace = True
                self._wspace_derived = False
        elif not self._wspace_explicit and (ip_pt is not None or tight is not None):
            base_ip = ip_pt if ip_pt is not None else self._innerpad_pt
            if base_ip is None:
                base_ip = float(
                    json.loads(self._handle.spec_meta_json())
                    .get("grid", {})
                    .get("inner_pad_pt", 0.0)
                )
            ws_pt = base_ip
            self._wspace_derived = True

        if hs_pt is not None:
            self._hspace_explicit = True
            self._hspace_derived = False
        elif eff_tight:
            if self._hspace_derived:
                clear_hspace = True
                self._hspace_derived = False
        elif not self._hspace_explicit and (ip_pt is not None or tight is not None):
            base_ip = ip_pt if ip_pt is not None else self._innerpad_pt
            if base_ip is None:
                base_ip = float(
                    json.loads(self._handle.spec_meta_json())
                    .get("grid", {})
                    .get("inner_pad_pt", 0.0)
                )
            hs_pt = base_ip
            self._hspace_derived = True

        l_pt = _coerce_spacing_pt(left) if left is not None else op_pt
        r_pt = _coerce_spacing_pt(right) if right is not None else op_pt
        t_pt = _coerce_spacing_pt(top) if top is not None else op_pt
        b_pt = _coerce_spacing_pt(bottom) if bottom is not None else op_pt
        if (
            clear_wspace
            or clear_hspace
            or any(
                v is not None
                for v in (ws_pt, hs_pt, l_pt, r_pt, t_pt, b_pt, op_pt, ip_pt, pp_pt)
            )
        ):
            self._handle.set_grid_spacing(
                wspace_pt=ws_pt,
                hspace_pt=hs_pt,
                left_pad_pt=l_pt,
                right_pad_pt=r_pt,
                top_pad_pt=t_pt,
                bottom_pad_pt=b_pt,
                outer_pad_pt=op_pt,
                inner_pad_pt=ip_pt,
                panel_pad_pt=pp_pt,
                clear_wspace=clear_wspace,
                clear_hspace=clear_hspace,
            )

        if axes_kwargs:
            if axs is None:
                target_axes = self.axes
            elif isinstance(axs, Axes):
                target_axes = [axs]
            elif isinstance(axs, AxesGrid):
                target_axes = axs.flat
            elif isinstance(axs, (int, np.integer)) and not isinstance(axs, bool):
                target_axes = [self._axes[_norm_index(int(axs), len(self._axes))]]
            elif isinstance(axs, Sequence) and not isinstance(axs, (str, bytes)):
                items = list(axs)
                if items and all(
                    isinstance(a, (int, np.integer)) and not isinstance(a, bool)
                    for a in items
                ):
                    target_axes = [
                        self._axes[_norm_index(int(a), len(self._axes))] for a in items
                    ]
                else:
                    target_axes = items
            else:
                raise TypeError(
                    f"axs must be Axes, AxesGrid, int, or sequence of Axes, got {type(axs).__name__}"
                )
            _format_axes_list(target_axes, axes_kwargs)
        return cast("Figure", self)
