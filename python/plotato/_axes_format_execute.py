"""Internal execution body for `Axes.format`."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any
from ._axes_helpers import (
    _coerce_mpl_rotation_to_svg_deg,
    _coerce_unit_pt,
    _find_axes_layout_entry,
    _normalize_hatch,
    _unwrap_plotato_spec,
)
from .colors import resolve_cycle_spec

if TYPE_CHECKING:
    from .axes import Axes


class _AxesFormatExecuteMixin:
    """Internal execution body for `Axes.format`."""

    def _format_execute(
        self,
        extra_format_kwargs: dict[str, Any],
        *,
        title: Any = None,
        centertitle: Any = None,
        title_align: Any = None,
        titleloc: Any = None,
        titleabove: Any = None,
        ltitle: Any = None,
        lefttitle: Any = None,
        rtitle: Any = None,
        righttitle: Any = None,
        ultitle: Any = None,
        upperlefttitle: Any = None,
        uctitle: Any = None,
        uppercentertitle: Any = None,
        urtitle: Any = None,
        upperrighttitle: Any = None,
        lltitle: Any = None,
        lowerlefttitle: Any = None,
        lctitle: Any = None,
        lowercentertitle: Any = None,
        lrtitle: Any = None,
        lowerrighttitle: Any = None,
        xlabel: Any = None,
        ylabel: Any = None,
        zlabel: Any = None,
        xlim: Any = None,
        ylim: Any = None,
        zlim: Any = None,
        xmin: Any = None,
        xmax: Any = None,
        ymin: Any = None,
        ymax: Any = None,
        xbounds: Any = None,
        ybounds: Any = None,
        inbounds: Any = None,
        xscale: Any = None,
        yscale: Any = None,
        zscale: Any = None,
        grid: Any = None,
        xgrid: Any = None,
        ygrid: Any = None,
        minor: Any = None,
        xminor: Any = None,
        yminor: Any = None,
        gridminor: Any = None,
        xgridminor: Any = None,
        ygridminor: Any = None,
        tickminor: Any = None,
        xtickminor: Any = None,
        ytickminor: Any = None,
        spines: Any = None,
        xrotation: Any = None,
        yrotation: Any = None,
        tick_rotation_x: Any = None,
        tick_rotation_y: Any = None,
        xloc: Any = None,
        yloc: Any = None,
        xtickloc: Any = None,
        ytickloc: Any = None,
        xticklabelloc: Any = None,
        yticklabelloc: Any = None,
        ticklabelloc: Any = None,
        tickdir: Any = None,
        xtickdir: Any = None,
        ytickdir: Any = None,
        tickdirection: Any = None,
        xtickdirection: Any = None,
        ytickdirection: Any = None,
        ticklen: Any = None,
        xticklen: Any = None,
        yticklen: Any = None,
        tickminorlen: Any = None,
        xtickminorlen: Any = None,
        ytickminorlen: Any = None,
        ticklenratio: Any = None,
        xticklenratio: Any = None,
        yticklenratio: Any = None,
        tickwidth: Any = None,
        xtickwidth: Any = None,
        ytickwidth: Any = None,
        linewidth: Any = None,
        titlepad: Any = None,
        abcpad: Any = None,
        titleborder: Any = None,
        titlebbox: Any = None,
        abcborder: Any = None,
        abcbbox: Any = None,
        xspineloc: Any = None,
        yspineloc: Any = None,
        fontsize: Any = None,
        labelsize: Any = None,
        xlabelsize: Any = None,
        ylabelsize: Any = None,
        xlabelrotation: Any = None,
        ylabelrotation: Any = None,
        labelweight: Any = None,
        labelcolor: Any = None,
        xlabelcolor: Any = None,
        ylabelcolor: Any = None,
        color: Any = None,
        xcolor: Any = None,
        ycolor: Any = None,
        ticklabelsize: Any = None,
        xticklabelsize: Any = None,
        yticklabelsize: Any = None,
        abc: Any = None,
        abcloc: Any = None,
        aspect: Any = None,
        xticks: Any = None,
        yticks: Any = None,
        xticklabels: Any = None,
        yticklabels: Any = None,
        xlocator: Any = None,
        ylocator: Any = None,
        xminorlocator: Any = None,
        yminorlocator: Any = None,
        xformatter: Any = None,
        yformatter: Any = None,
        facecolor: Any = None,
        margin: Any = None,
        xmargin: Any = None,
        ymargin: Any = None,
        cycle: Any = None,
        xreverse: Any = None,
        invert_x: Any = None,
        yreverse: Any = None,
        invert_y: Any = None,
        norm: Any = None,
        color_norm: Any = None,
        hatch: Any = None,
        rlim: Any = None,
        rmin: Any = None,
        rmax: Any = None,
        r0: Any = None,
        rlines: Any = None,
        rlabelpos: Any = None,
        rborder: Any = None,
        rscale: Any = None,
        theta0: Any = None,
        thetadir: Any = None,
        thetalim: Any = None,
        thetamin: Any = None,
        thetamax: Any = None,
        thetalines: Any = None,
        theta_step_deg: Any = None,
        rgrid: Any = None,
        thetagrid: Any = None,
        rlabel: Any = None,
        tlabel: Any = None,
        llabel: Any = None,
        alabel: Any = None,
        blabel: Any = None,
        clabel: Any = None,
        thetalabel: Any = None,
        corrlabel: Any = None,
        thetaunit: Any = None,
        quadrant: Any = None,
        corrlocator: Any = None,
        corr_ticks: Any = None,
        ref_std: Any = None,
        refstd: Any = None,
        show_rmsd: Any = None,
        lon0: Any = None,
        center_lon: Any = None,
        lonlim: Any = None,
        latlim: Any = None,
        boundinglat: Any = None,
        extent: Any = None,
        lonlines: Any = None,
        lon_step: Any = None,
        latlines: Any = None,
        lat_step: Any = None,
        lonlocator: Any = None,
        latlocator: Any = None,
        lonminorlocator: Any = None,
        latminorlocator: Any = None,
        lonformatter: Any = None,
        latformatter: Any = None,
        lonticklen: Any = None,
        latticklen: Any = None,
        inlinelabels: Any = None,
        coast: Any = None,
        borders: Any = None,
        innerborders: Any = None,
        rivers: Any = None,
        lakes: Any = None,
        land: Any = None,
        landcolor: Any = None,
        ocean: Any = None,
        oceancolor: Any = None,
        coastcolor: Any = None,
        bordercolor: Any = None,
        innerborderscolor: Any = None,
        rivercolor: Any = None,
        lakecolor: Any = None,
        longrid: Any = None,
        latgrid: Any = None,
        geogridminor: Any = None,
        labels: Any = None,
        lonlabels: Any = None,
        latlabels: Any = None,
        rotate_labels: Any = None,
        rotatelabels: Any = None,
        dms: Any = None,
        round: Any = None,
        round_boundary: Any = None,
        basemap: Any = None,
    ) -> Axes:
        extra_kw: dict[str, Any] = dict(extra_format_kwargs)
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

        # Lazy layout lookup only when needed for partial xlim/ylim, xmin/xmax/ymin/ymax, or fallback locator/formatter
        cached_layout: dict[str, Any] | None = None

        def _get_ax_layout() -> dict[str, Any] | None:
            nonlocal cached_layout
            if cached_layout is None:
                try:
                    full_layout = json.loads(self._handle.layout_json())
                    cached_layout = _find_axes_layout_entry(full_layout, self._id)
                except Exception:
                    return None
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
            zlim=(float(zlim[0]), float(zlim[1])) if zlim is not None else None,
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
            hatch=_normalize_hatch(hatch),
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
            xlabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    xlabelrotation
                    if xlabelrotation is not None
                    else extra_kw.get("xlabel_rotation")
                )
                if (
                    xlabelrotation is not None
                    or extra_kw.get("xlabel_rotation") is not None
                )
                else None
            ),
            ylabel_rotation=(
                _coerce_mpl_rotation_to_svg_deg(
                    ylabelrotation
                    if ylabelrotation is not None
                    else extra_kw.get("ylabel_rotation")
                )
                if (
                    ylabelrotation is not None
                    or extra_kw.get("ylabel_rotation") is not None
                )
                else None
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
            grid_linestyle=str(eff_grid_ls) if eff_grid_ls is not None else None,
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
        self._handle.format_axes(self._id, **fmt_call_kw)
        if resolved_norm is not None:
            self._record_color_norm_kind(resolved_norm)

        for oside, afrac, opt in spine_info["pending_spine_offsets"]:
            self._handle.set_spine_offset(
                self._id,
                oside,
                axes_frac=afrac,
                outward_pt=opt,
            )

        if (eff_xlim is not None or eff_ylim is not None) and self._data_insets:
            self._update_data_insets()
        if self._datashade_layers and (
            eff_xlim is not None
            or eff_ylim is not None
            or fmt_call_kw.get("xscale") is not None
            or fmt_call_kw.get("yscale") is not None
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
        return self
