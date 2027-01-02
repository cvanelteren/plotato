"""Internal execution body for `Axes.format`."""

from __future__ import annotations

import json
import logging
from typing import Any, TYPE_CHECKING, cast

from collections.abc import Mapping, Sequence
from ._typing import (
    AbcLoc,
    AxisLimit,
    BasemapName,
    BoundsLike,
    ColorLike,
    CycleLike,
    FormatterLike,
    LocatorLike,
    NormLike,
    ScaleLike,
    TickDir,
    TitleLoc,
)
from ._axes_helpers import (
    _coerce_mpl_rotation_to_svg_deg,
    _coerce_unit_pt,
    _find_axes_layout_entry,
    _normalize_hatch,
    _normalize_linestyle_and_dashes,
    _unwrap_plotato_spec,
)
from .colors import resolve_cycle_spec

if TYPE_CHECKING:
    from .axes import Axes


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


def _coerce_opt_label_rot(primary: object, fallback: object) -> float | None:
    raw = primary if primary is not None else fallback
    return _coerce_mpl_rotation_to_svg_deg(raw) if raw is not None else None


class _AxesFormatExecuteMixin(_MixinBase):
    """Internal execution body for `Axes.format`."""

    def _format_lookup_ax_layout(self) -> dict[str, object] | None:
        """Read and locate this axes entry from the compiled figure layout JSON."""
        try:
            full_layout = json.loads(self._handle.layout_json())
            return _find_axes_layout_entry(full_layout, self._id)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read layout_json during format: %s", exc)
            return None

    def _format_apply_post_hooks(
        self,
        *,
        resolved_norm: object,
        pending_spine_offsets: Sequence[tuple[str, float | None, float | None]],
        eff_xlim: tuple[float, float] | None,
        eff_ylim: tuple[float, float] | None,
        has_scale_update: bool,
        extra_titles: Mapping[str, str | None],
        deferred_x: Any = None,
        deferred_y: Any = None,
    ) -> None:
        """Apply post-format state hooks (deferred formatters, color norm, spine offsets, insets, datashade, extra titles)."""
        if deferred_x is not None or deferred_y is not None:
            fresh_lay = self._format_lookup_ax_layout() or {}
            deferred_kw: dict[str, Any] = {}
            for axis_key, lbl_key, fmt_obj in (
                ("x_ticks", "xticklabels", deferred_x),
                ("y_ticks", "yticklabels", deferred_y),
            ):
                if fmt_obj is None:
                    continue
                ticks_obj = fresh_lay.get(axis_key)
                maj = (
                    ticks_obj.get("major") if isinstance(ticks_obj, dict) else None
                ) or []
                lbls = fmt_obj.format_ticks([float(t["value"]) for t in maj])
                self._format_meta[lbl_key] = list(lbls)
                deferred_kw[lbl_key] = lbls
            if deferred_kw:
                self._handle.format_axes(self._id, **deferred_kw)
        if resolved_norm is not None:
            self._record_color_norm_kind(resolved_norm)
        for oside, afrac, opt in pending_spine_offsets:
            self._handle.set_spine_offset(
                self._id, oside, axes_frac=afrac, outward_pt=opt
            )
        if (eff_xlim is not None or eff_ylim is not None) and self._data_insets:
            self._update_data_insets()
        if self._datashade_layers and (
            eff_xlim is not None or eff_ylim is not None or has_scale_update
        ):
            self._refresh_datashade_layers()
        if any(t is not None for t in extra_titles.values()):
            self._handle.set_axes_extra_titles(
                self._id,
                ltitle=extra_titles["ltitle"],
                rtitle=extra_titles["rtitle"],
                ultitle=extra_titles["ultitle"],
                uctitle=extra_titles["uctitle"],
                urtitle=extra_titles["urtitle"],
                lltitle=extra_titles["lltitle"],
                lctitle=extra_titles["lctitle"],
                lrtitle=extra_titles["lrtitle"],
            )

    def _format_execute(
        self,
        extra_format_kwargs: dict[str, object],
        *,
        title: str | None = None,
        centertitle: str | None = None,
        title_align: str | None = None,
        titleloc: TitleLoc | str | None = None,
        titleabove: bool | None = None,
        ltitle: str | None = None,
        lefttitle: str | None = None,
        rtitle: str | None = None,
        righttitle: str | None = None,
        ultitle: str | None = None,
        upperlefttitle: str | None = None,
        uctitle: str | None = None,
        uppercentertitle: str | None = None,
        urtitle: str | None = None,
        upperrighttitle: str | None = None,
        lltitle: str | None = None,
        lowerlefttitle: str | None = None,
        lctitle: str | None = None,
        lowercentertitle: str | None = None,
        lrtitle: str | None = None,
        lowerrighttitle: str | None = None,
        xlabel: str | None = None,
        ylabel: str | None = None,
        zlabel: str | None = None,
        xlim: AxisLimit | None = None,
        ylim: AxisLimit | None = None,
        zlim: AxisLimit | None = None,
        xmin: float | None = None,
        xmax: float | None = None,
        ymin: float | None = None,
        ymax: float | None = None,
        xbounds: BoundsLike | None = None,
        ybounds: BoundsLike | None = None,
        inbounds: bool | None = None,
        xscale: ScaleLike | None = None,
        yscale: ScaleLike | None = None,
        zscale: ScaleLike | None = None,
        grid: bool | None = None,
        xgrid: bool | None = None,
        ygrid: bool | None = None,
        minor: bool | None = None,
        xminor: bool | None = None,
        yminor: bool | None = None,
        gridminor: bool | None = None,
        xgridminor: bool | None = None,
        ygridminor: bool | None = None,
        tickminor: bool | None = None,
        xtickminor: bool | None = None,
        ytickminor: bool | None = None,
        spines: bool | str | Mapping[str, bool] | None = None,
        xrotation: float | None = None,
        yrotation: float | None = None,
        tick_rotation_x: float | None = None,
        tick_rotation_y: float | None = None,
        xloc: str | tuple[str, float] | None = None,
        yloc: str | tuple[str, float] | None = None,
        xtickloc: str | bool | None = None,
        ytickloc: str | bool | None = None,
        xticklabelloc: str | bool | None = None,
        yticklabelloc: str | bool | None = None,
        ticklabelloc: str | bool | None = None,
        tickdir: TickDir | str | None = None,
        xtickdir: TickDir | str | None = None,
        ytickdir: TickDir | str | None = None,
        tickdirection: TickDir | str | None = None,
        xtickdirection: TickDir | str | None = None,
        ytickdirection: TickDir | str | None = None,
        ticklen: float | str | None = None,
        xticklen: float | str | None = None,
        yticklen: float | str | None = None,
        tickminorlen: float | str | None = None,
        xtickminorlen: float | str | None = None,
        ytickminorlen: float | str | None = None,
        ticklenratio: float | None = None,
        xticklenratio: float | None = None,
        yticklenratio: float | None = None,
        tickwidth: float | str | None = None,
        xtickwidth: float | str | None = None,
        ytickwidth: float | str | None = None,
        linewidth: float | str | None = None,
        titlepad: float | str | None = None,
        abcpad: float | str | None = None,
        titleborder: bool | None = None,
        titlebbox: bool | None = None,
        abcborder: bool | None = None,
        abcbbox: bool | None = None,
        xspineloc: str | tuple[str, float] | None = None,
        yspineloc: str | tuple[str, float] | None = None,
        fontsize: float | str | None = None,
        labelsize: float | str | None = None,
        xlabelsize: float | str | None = None,
        ylabelsize: float | str | None = None,
        xlabelrotation: float | str | None = None,
        ylabelrotation: float | str | None = None,
        labelweight: str | None = None,
        labelcolor: ColorLike | None = None,
        xlabelcolor: ColorLike | None = None,
        ylabelcolor: ColorLike | None = None,
        color: ColorLike | None = None,
        xcolor: ColorLike | None = None,
        ycolor: ColorLike | None = None,
        ticklabelsize: float | str | None = None,
        xticklabelsize: float | str | None = None,
        yticklabelsize: float | str | None = None,
        abc: bool | int | str | None = None,
        abcloc: AbcLoc | str | None = None,
        aspect: float | str | None = None,
        xticks: LocatorLike | None = None,
        yticks: LocatorLike | None = None,
        xticklabels: Sequence[str] | None = None,
        yticklabels: Sequence[str] | None = None,
        xlocator: LocatorLike | None = None,
        ylocator: LocatorLike | None = None,
        xminorlocator: LocatorLike | None = None,
        yminorlocator: LocatorLike | None = None,
        xformatter: FormatterLike | None = None,
        yformatter: FormatterLike | None = None,
        facecolor: ColorLike | None = None,
        margin: float | None = None,
        xmargin: float | None = None,
        ymargin: float | None = None,
        cycle: CycleLike | None = None,
        xreverse: bool | None = None,
        invert_x: bool | None = None,
        yreverse: bool | None = None,
        invert_y: bool | None = None,
        norm: NormLike | None = None,
        color_norm: NormLike | None = None,
        hatch: str | None = None,
        rlim: BoundsLike | None = None,
        rmin: float | None = None,
        rmax: float | None = None,
        r0: float | None = None,
        rlines: LocatorLike | None = None,
        rlabelpos: float | None = None,
        rborder: bool | None = None,
        rscale: ScaleLike | None = None,
        theta0: float | str | None = None,
        thetadir: float | int | str | None = None,
        thetalim: BoundsLike | None = None,
        thetamin: float | None = None,
        thetamax: float | None = None,
        thetalines: LocatorLike | None = None,
        theta_step_deg: float | None = None,
        rgrid: bool | None = None,
        thetagrid: bool | None = None,
        rlabel: str | None = None,
        tlabel: str | None = None,
        llabel: str | None = None,
        alabel: str | None = None,
        blabel: str | None = None,
        clabel: str | None = None,
        thetalabel: str | None = None,
        corrlabel: str | None = None,
        thetaunit: str | None = None,
        quadrant: int | str | None = None,
        corrlocator: LocatorLike | None = None,
        corr_ticks: Sequence[float] | None = None,
        ref_std: float | None = None,
        refstd: float | None = None,
        show_rmsd: bool | None = None,
        lon0: float | None = None,
        center_lon: float | None = None,
        lonlim: BoundsLike | None = None,
        latlim: BoundsLike | None = None,
        boundinglat: float | None = None,
        extent: Sequence[float] | None = None,
        lonlines: LocatorLike | None = None,
        lon_step: float | None = None,
        latlines: LocatorLike | None = None,
        lat_step: float | None = None,
        lonlocator: LocatorLike | None = None,
        latlocator: LocatorLike | None = None,
        lonminorlocator: LocatorLike | None = None,
        latminorlocator: LocatorLike | None = None,
        lonformatter: FormatterLike | None = None,
        latformatter: FormatterLike | None = None,
        lonticklen: float | str | None = None,
        latticklen: float | str | None = None,
        inlinelabels: bool | None = None,
        coast: bool | None = None,
        borders: bool | None = None,
        innerborders: bool | ColorLike | None = None,
        rivers: bool | None = None,
        lakes: bool | None = None,
        land: bool | ColorLike | None = None,
        landcolor: ColorLike | None = None,
        ocean: bool | ColorLike | None = None,
        oceancolor: ColorLike | None = None,
        coastcolor: ColorLike | None = None,
        bordercolor: ColorLike | None = None,
        innerborderscolor: ColorLike | None = None,
        rivercolor: ColorLike | None = None,
        lakecolor: ColorLike | None = None,
        longrid: bool | None = None,
        latgrid: bool | None = None,
        geogridminor: bool | None = None,
        labels: bool | str | Sequence[bool] | None = None,
        lonlabels: bool | str | Sequence[bool] | None = None,
        latlabels: bool | str | Sequence[bool] | None = None,
        rotate_labels: bool | None = None,
        rotatelabels: bool | None = None,
        dms: bool | None = None,
        round: bool | None = None,
        round_boundary: bool | None = None,
        basemap: BasemapName | str | None = None,
    ) -> Axes:
        extra_kw: dict[str, object] = dict(extra_format_kwargs)
        self._format_record_extra_meta(
            titleabove=titleabove,
            abcpad=abcpad,
            labelweight=labelweight,
            inlinelabels=inlinelabels,
            lonticklen=lonticklen,
            latticklen=latticklen,
            lonminorlocator=lonminorlocator,
            latminorlocator=latminorlocator,
            lonformatter=lonformatter,
            latformatter=latformatter,
            xminorlocator=xminorlocator,
            yminorlocator=yminorlocator,
            extra_format_kwargs=extra_kw,
        )

        eff_title, eff_title_align, extra_titles, eff_abc = (
            self._format_resolve_titles_and_abc(
                title=title,
                centertitle=centertitle,
                title_align=title_align,
                titleloc=titleloc,
                ltitle=ltitle,
                lefttitle=lefttitle,
                rtitle=rtitle,
                righttitle=righttitle,
                ultitle=ultitle,
                upperlefttitle=upperlefttitle,
                uctitle=uctitle,
                uppercentertitle=uppercentertitle,
                urtitle=urtitle,
                upperrighttitle=upperrighttitle,
                lltitle=lltitle,
                lowerlefttitle=lowerlefttitle,
                lctitle=lctitle,
                lowercentertitle=lowercentertitle,
                lrtitle=lrtitle,
                lowerrighttitle=lowerrighttitle,
                abc=abc,
                extra_format_kwargs=extra_kw,
            )
        )

        spine_info = self._format_resolve_spines_and_tick_locs(
            spines=spines,
            xloc=xloc,
            yloc=yloc,
            xspineloc=xspineloc,
            yspineloc=yspineloc,
            xtickloc=xtickloc,
            ytickloc=ytickloc,
            xticklabelloc=xticklabelloc,
            yticklabelloc=yticklabelloc,
            ticklabelloc=ticklabelloc,
        )

        style_info = self._format_resolve_tick_and_grid_style(
            spines=spine_info["spines"],
            tickdir=tickdir,
            xtickdir=xtickdir,
            ytickdir=ytickdir,
            tickdirection=tickdirection,
            xtickdirection=xtickdirection,
            ytickdirection=ytickdirection,
            ticklen=ticklen,
            xticklen=xticklen,
            yticklen=yticklen,
            tickminorlen=tickminorlen,
            xtickminorlen=xtickminorlen,
            ytickminorlen=ytickminorlen,
            ticklenratio=ticklenratio,
            xticklenratio=xticklenratio,
            yticklenratio=yticklenratio,
            tickwidth=tickwidth,
            xtickwidth=xtickwidth,
            ytickwidth=ytickwidth,
            linewidth=linewidth,
            fontsize=fontsize,
            labelsize=labelsize,
            ticklabelsize=ticklabelsize,
            grid=grid,
            xgrid=xgrid,
            ygrid=ygrid,
            minor=minor,
            xminor=xminor,
            yminor=yminor,
            gridminor=gridminor,
            xgridminor=xgridminor,
            ygridminor=ygridminor,
            tickminor=tickminor,
            xtickminor=xtickminor,
            ytickminor=ytickminor,
            thetagrid=thetagrid,
            rgrid=rgrid,
            extra_format_kwargs=extra_kw,
        )

        if aspect is not None:
            self._user_aspect = True
        rot_x = tick_rotation_x if tick_rotation_x is not None else xrotation
        rot_y = tick_rotation_y if tick_rotation_y is not None else yrotation
        if rot_y is not None:
            self._yrotation = float(rot_y)
        marg_x = xmargin if xmargin is not None else margin
        marg_y = ymargin if ymargin is not None else margin
        resolved_norm = _unwrap_plotato_spec(
            color_norm if color_norm is not None else norm
        )
        resolved_cycle = resolve_cycle_spec(cycle)

        cached_layout: dict[str, object] | None = None

        def _get_ax_layout() -> dict[str, object] | None:
            nonlocal cached_layout
            if cached_layout is None:
                cached_layout = self._format_lookup_ax_layout()
            return cached_layout

        scale_info = self._format_resolve_scales_and_limits(
            xlim=xlim,
            ylim=ylim,
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            xbounds=xbounds,
            ybounds=ybounds,
            xscale=xscale,
            yscale=yscale,
            zscale=zscale,
            xreverse=xreverse,
            invert_x=invert_x,
            yreverse=yreverse,
            invert_y=invert_y,
            get_ax_layout=_get_ax_layout,
        )

        eff_xlim, eff_ylim = self._format_apply_projection_kwargs(
            rlim=rlim,
            rmin=rmin,
            rmax=rmax,
            r0=r0,
            rlabelpos=rlabelpos,
            rborder=rborder,
            rscale=rscale,
            theta0=theta0,
            thetadir=thetadir,
            thetalim=thetalim,
            thetamin=thetamin,
            thetamax=thetamax,
            thetalines=thetalines,
            theta_step_deg=theta_step_deg,
            rlabel=rlabel,
            tlabel=tlabel,
            llabel=llabel,
            alabel=alabel,
            blabel=blabel,
            clabel=clabel,
            thetalabel=thetalabel,
            corrlabel=corrlabel,
            thetaunit=thetaunit,
            quadrant=quadrant,
            corrlocator=corrlocator,
            corr_ticks=corr_ticks,
            ref_std=ref_std,
            refstd=refstd,
            show_rmsd=show_rmsd,
            lon0=lon0,
            center_lon=center_lon,
            lonlim=lonlim,
            latlim=latlim,
            boundinglat=boundinglat,
            extent=extent,
            lonlines=lonlines,
            lon_step=lon_step,
            latlines=latlines,
            lat_step=lat_step,
            lonlocator=lonlocator,
            latlocator=latlocator,
            coast=coast,
            borders=borders,
            innerborders=innerborders,
            rivers=rivers,
            lakes=lakes,
            land=land,
            landcolor=landcolor,
            ocean=ocean,
            oceancolor=oceancolor,
            coastcolor=coastcolor,
            bordercolor=bordercolor,
            innerborderscolor=innerborderscolor,
            rivercolor=rivercolor,
            lakecolor=lakecolor,
            longrid=longrid,
            latgrid=latgrid,
            geogridminor=geogridminor,
            gridminor=gridminor,
            labels=labels,
            lonlabels=lonlabels,
            latlabels=latlabels,
            rotate_labels=rotate_labels,
            rotatelabels=rotatelabels,
            dms=dms,
            round=round,
            round_boundary=round_boundary,
            basemap=basemap,
            eff_xlim=scale_info["eff_xlim"],
            eff_ylim=scale_info["eff_ylim"],
            extra_format_kwargs=extra_kw,
        )

        eff_xlim, eff_ylim, ix, iy = self._format_cache_meta_and_normalize_limits(
            eff_title=eff_title,
            eff_title_align=eff_title_align,
            extra_titles=extra_titles,
            xlabel=xlabel,
            ylabel=ylabel,
            xticklabelloc=xticklabelloc,
            yticklabelloc=yticklabelloc,
            xtickloc=xtickloc,
            ytickloc=ytickloc,
            eff_xlim=eff_xlim,
            eff_ylim=eff_ylim,
            ix=scale_info["ix"],
            iy=scale_info["iy"],
        )

        tick_info = self._format_resolve_ticks_locators_formatters(
            xticks=xticks,
            yticks=yticks,
            xticklabels=xticklabels,
            yticklabels=yticklabels,
            xlocator=xlocator,
            ylocator=ylocator,
            xformatter=xformatter,
            yformatter=yformatter,
            rlines=rlines,
            rlim=rlim,
            rmax=rmax,
            eff_xlim=eff_xlim,
            eff_ylim=eff_ylim,
            hide_x_ticks=spine_info["hide_x_ticks"],
            hide_y_ticks=spine_info["hide_y_ticks"],
            get_ax_layout=_get_ax_layout,
        )

        extra_styles = self._format_resolve_extra_styles_and_theme(
            facecolor=facecolor,
            eff_axes_lw_pt=style_info["eff_axes_lw_pt"],
            eff_lw_pt=style_info["eff_lw_pt"],
            extra_format_kwargs=extra_kw,
        )

        eff_labelsize = style_info["eff_labelsize"]
        eff_ticklabelsize = style_info["eff_ticklabelsize"]
        eff_grid_ls = extra_styles["eff_grid_ls"]
        eff_grid_ls_str, eff_grid_dp, eff_grid_do = _normalize_linestyle_and_dashes(
            eff_grid_ls
        )
        eff_grid_lw = extra_styles["eff_grid_lw"]
        eff_grid_alpha = extra_styles["eff_grid_alpha"]
        eff_title_weight = extra_styles["eff_title_weight"]
        eff_edgecolor = extra_styles["eff_edgecolor"]

        fmt_call_kw: dict[str, Any] = dict(
            title=eff_title,
            title_align=eff_title_align,
            xlabel=xlabel,
            ylabel=ylabel,
            zlabel=zlabel,
            xlim=eff_xlim,
            ylim=eff_ylim,
            zlim=(
                (
                    float(zlim[0]) if zlim[0] is not None else 0.0,
                    float(zlim[1]) if zlim[1] is not None else 1.0,
                )
                if zlim is not None and zlim[0] is not None and zlim[1] is not None
                else None
            ),
            xscale=scale_info["resolved_xscale"],
            yscale=scale_info["resolved_yscale"],
            zscale=scale_info["resolved_zscale"],
            invert_x=ix,
            invert_y=iy,
            aspect=aspect,
            grid_x=bool(style_info["gx"]) if style_info["gx"] is not None else None,
            grid_y=bool(style_info["gy"]) if style_info["gy"] is not None else None,
            minor_ticks_x=(
                bool(style_info["mx"]) if style_info["mx"] is not None else None
            ),
            minor_ticks_y=(
                bool(style_info["my"]) if style_info["my"] is not None else None
            ),
            spines=style_info["spines"],
            xticks=tick_info["eff_xticks"],
            yticks=tick_info["eff_yticks"],
            xticklabels=tick_info["eff_xticklabels"],
            yticklabels=tick_info["eff_yticklabels"],
            tick_rotation_x=float(rot_x) if rot_x is not None else None,
            facecolor=extra_styles["eff_facecolor"],
            margin_x=float(marg_x) if marg_x is not None else None,
            margin_y=float(marg_y) if marg_y is not None else None,
            cycle=resolved_cycle,
            color_norm=resolved_norm,
            hatch=_normalize_hatch(hatch, strict=True),
            grid_minor_x=style_info["gmx"],
            grid_minor_y=style_info["gmy"],
            tick_rotation_y=float(rot_y) if rot_y is not None else None,
            x_tick_loc=spine_info["rust_x_tick_loc"],
            y_tick_loc=spine_info["rust_y_tick_loc"],
            xtick_loc=spine_info["rust_xtick_loc"],
            ytick_loc=spine_info["rust_ytick_loc"],
            xtick_label_loc=spine_info["rust_xtick_label_loc"],
            ytick_label_loc=spine_info["rust_ytick_label_loc"],
            tick_dir_x=style_info["eff_xtickdir"],
            tick_dir_y=style_info["eff_ytickdir"],
            x_bounds=scale_info["eff_xbounds"],
            y_bounds=scale_info["eff_ybounds"],
            inbounds=bool(inbounds) if inbounds is not None else None,
            x_spine_loc=spine_info["rust_x_spine_loc"],
            y_spine_loc=spine_info["rust_y_spine_loc"],
            xlabel_size=_coerce_unit_pt(
                xlabelsize if xlabelsize is not None else eff_labelsize
            ),
            ylabel_size=_coerce_unit_pt(
                ylabelsize if ylabelsize is not None else eff_labelsize
            ),
            xlabel_color=xlabelcolor if xlabelcolor is not None else labelcolor,
            ylabel_color=ylabelcolor if ylabelcolor is not None else labelcolor,
            xlabel_rotation=_coerce_opt_label_rot(
                xlabelrotation, extra_kw.get("xlabel_rotation")
            ),
            ylabel_rotation=_coerce_opt_label_rot(
                ylabelrotation, extra_kw.get("ylabel_rotation")
            ),
            tick_label_size_x=_coerce_unit_pt(
                xticklabelsize if xticklabelsize is not None else eff_ticklabelsize
            ),
            tick_label_size_y=_coerce_unit_pt(
                yticklabelsize if yticklabelsize is not None else eff_ticklabelsize
            ),
            abc=eff_abc,
            abcloc=abcloc,
            x_locator=tick_info["eff_x_locator"],
            y_locator=tick_info["eff_y_locator"],
            x_formatter=tick_info["eff_x_formatter"],
            y_formatter=tick_info["eff_y_formatter"],
            x_color=xcolor if xcolor is not None else color,
            y_color=ycolor if ycolor is not None else color,
            xtick_len_pt=style_info["eff_xticklen"],
            ytick_len_pt=style_info["eff_yticklen"],
            xtick_minor_len_pt=style_info["eff_xtickminorlen"],
            ytick_minor_len_pt=style_info["eff_ytickminorlen"],
            xtick_width_pt=style_info["eff_xtickwidth"],
            ytick_width_pt=style_info["eff_ytickwidth"],
            title_pad_pt=_coerce_unit_pt(titlepad),
            title_above=bool(titleabove) if titleabove is not None else None,
            title_border=bool(titleborder) if titleborder is not None else None,
            title_bbox=bool(titlebbox) if titlebbox is not None else None,
            abc_border=bool(abcborder) if abcborder is not None else None,
            abc_bbox=bool(abcbbox) if abcbbox is not None else None,
            grid_linestyle=eff_grid_ls_str,
            grid_dash_pattern=eff_grid_dp,
            grid_dash_offset=eff_grid_do,
            grid_linewidth=float(eff_grid_lw) if eff_grid_lw is not None else None,
            grid_alpha=float(eff_grid_alpha) if eff_grid_alpha is not None else None,
            grid_color_x=extra_styles["eff_grid_color"],
            grid_color_y=extra_styles["eff_grid_color"],
            title_weight=(
                str(eff_title_weight) if eff_title_weight is not None else None
            ),
            title_color=extra_styles["eff_title_color"],
            label_pad_x=extra_styles["eff_label_pad_x"],
            label_pad_y=extra_styles["eff_label_pad_y"],
            abc_size=extra_styles["eff_abc_size"],
            abc_color=extra_styles["eff_abc_color"],
            spine_linewidth=extra_styles["eff_spine_lw"],
            spine_color_bottom=eff_edgecolor,
            spine_color_top=eff_edgecolor,
            spine_color_left=eff_edgecolor,
            spine_color_right=eff_edgecolor,
            tick_color_x=extra_styles["eff_xtick_color"],
            tick_color_y=extra_styles["eff_ytick_color"],
            tick_label_color_x=extra_styles["eff_xticklabel_color"],
            tick_label_color_y=extra_styles["eff_yticklabel_color"],
        )
        self._handle.format_axes(
            self._id, **{k: v for k, v in fmt_call_kw.items() if v is not None}
        )
        self._format_apply_post_hooks(
            resolved_norm=resolved_norm,
            pending_spine_offsets=spine_info["pending_spine_offsets"],
            eff_xlim=eff_xlim,
            eff_ylim=eff_ylim,
            has_scale_update=(
                fmt_call_kw.get("xscale") is not None
                or fmt_call_kw.get("yscale") is not None
            ),
            extra_titles=extra_titles,
            deferred_x=tick_info.get("deferred_x_formatter"),
            deferred_y=tick_info.get("deferred_y_formatter"),
        )
        return cast("Axes", self)
