"""Axes format helpers for polar, ternary, Taylor, geo, and 3D globe projections."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._typing import LabelLike, LocatorLike
from ._axes_helpers import (
    _coerce_geo_lines,
    _coerce_step_deg,
    _color_obj_to_hex,
    _parse_geo_label_sides,
    _parse_polar_rscale,
    _parse_polar_theta0,
    _parse_polar_thetadir,
    _parse_taylor_corr_ticks,
    _parse_taylor_quadrant,
    _resolve_geo_color_arg,
)
from ._typing import BasemapName
from .rc import rc

if TYPE_CHECKING:
    pass


if TYPE_CHECKING:
    from ._typing_protocols import _AxesMixinHost as _MixinBase
else:
    _MixinBase = object

_LOGGER = logging.getLogger("plotato")


class _AxesFormatProjectionMixin(_MixinBase):
    """Axes format helpers for polar, ternary, Taylor, geo, and 3D globe projections."""

    def _format_apply_projection_kwargs(
        self,
        *,
        rlim: tuple[float, float] | None,
        rmin: float | None,
        rmax: float | None,
        r0: float | None,
        rlabelpos: float | None,
        rborder: bool | None,
        rscale: str | None,
        theta0: float | str | None,
        thetadir: float | int | str | None,
        thetalim: tuple[float, float] | None,
        thetamin: float | None,
        thetamax: float | None,
        thetalines: LocatorLike,
        theta_step_deg: float | None,
        rlabel: str | None,
        tlabel: str | None,
        llabel: str | None,
        alabel: str | None,
        blabel: str | None,
        clabel: str | None,
        thetalabel: str | None,
        corrlabel: str | None,
        thetaunit: str | None,
        quadrant: int | str | None,
        corrlocator: LocatorLike,
        corr_ticks: Sequence[float] | None,
        ref_std: float | None,
        refstd: float | None,
        show_rmsd: bool | None,
        lon0: float | None,
        center_lon: float | None,
        lonlim: tuple[float, float] | None,
        latlim: tuple[float, float] | None,
        boundinglat: float | None,
        extent: Sequence[float] | None,
        lonlines: LocatorLike,
        lon_step: float | None,
        latlines: LocatorLike,
        lat_step: float | None,
        lonlocator: LocatorLike,
        latlocator: LocatorLike,
        coast: bool | None,
        borders: bool | None,
        innerborders: bool | str | None,
        rivers: bool | None,
        lakes: bool | None,
        land: object,
        landcolor: str | None,
        ocean: object,
        oceancolor: str | None,
        coastcolor: str | None,
        bordercolor: str | None,
        innerborderscolor: str | None,
        rivercolor: str | None,
        lakecolor: str | None,
        longrid: bool | None,
        latgrid: bool | None,
        geogridminor: bool | None,
        gridminor: bool | None,
        labels: bool | LabelLike,
        lonlabels: bool | str | Sequence[bool],
        latlabels: bool | str | Sequence[bool],
        rotate_labels: bool | None,
        rotatelabels: bool | None,
        dms: bool | None,
        round: bool | None,
        round_boundary: bool | None,
        basemap: BasemapName | str | None,
        eff_xlim: tuple[float, float] | None,
        eff_ylim: tuple[float, float] | None,
        extra_format_kwargs: dict[str, Any],
    ) -> tuple[tuple[float, float] | None, tuple[float, float] | None]:
        """Delegate Ternary, Polar, Taylor, Geo, Globe3D, and basemap formatting kwargs."""
        if (
            not self._is_ternary
            and rlim is None
            and rmin is None
            and rmax is None
            and r0 is None
            and rlabelpos is None
            and rborder is None
            and rscale is None
            and theta0 is None
            and thetadir is None
            and thetalim is None
            and thetamin is None
            and thetamax is None
            and thetalines is None
            and theta_step_deg is None
            and rlabel is None
            and thetalabel is None
            and corrlabel is None
            and thetaunit is None
            and quadrant is None
            and corrlocator is None
            and corr_ticks is None
            and ref_std is None
            and refstd is None
            and show_rmsd is None
            and lon0 is None
            and center_lon is None
            and lonlim is None
            and latlim is None
            and boundinglat is None
            and extent is None
            and lonlines is None
            and lon_step is None
            and latlines is None
            and lat_step is None
            and lonlocator is None
            and latlocator is None
            and coast is None
            and borders is None
            and innerborders is None
            and rivers is None
            and lakes is None
            and land is None
            and landcolor is None
            and ocean is None
            and oceancolor is None
            and coastcolor is None
            and bordercolor is None
            and innerborderscolor is None
            and rivercolor is None
            and lakecolor is None
            and longrid is None
            and latgrid is None
            and geogridminor is None
            and gridminor is None
            and labels is None
            and lonlabels is None
            and latlabels is None
            and rotate_labels is None
            and rotatelabels is None
            and dms is None
            and round is None
            and round_boundary is None
            and basemap is None
            and not extra_format_kwargs
        ):
            return eff_xlim, eff_ylim

        # Route Ternary vertex labels before polar configuration
        if self._is_ternary:
            eff_tlab = tlabel if tlabel is not None else alabel
            eff_llab = llabel if llabel is not None else blabel
            eff_rlab = rlabel if rlabel is not None else clabel
            if eff_tlab is not None:
                self.set_tlabel(eff_tlab)
            if eff_llab is not None:
                self.set_llabel(eff_llab)
            if eff_rlab is not None:
                self.set_rlabel(eff_rlab)

        # Route Polar configuration directly to Rust `configure_polar`
        eff_polar_rlabel = None if self._is_ternary else rlabel
        eff_theta0 = _parse_polar_theta0(theta0)
        eff_thetadir = _parse_polar_thetadir(thetadir)
        eff_thetalim: tuple[float, float] | None = (
            (float(thetalim[0]), float(thetalim[1])) if thetalim is not None else None
        )
        if thetamin is not None or thetamax is not None:
            if eff_thetalim is not None:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else eff_thetalim[0],
                    float(thetamax) if thetamax is not None else eff_thetalim[1],
                )
            else:
                eff_thetalim = (
                    float(thetamin) if thetamin is not None else 0.0,
                    float(thetamax) if thetamax is not None else 360.0,
                )
        eff_r_scale_log = _parse_polar_rscale(rscale)
        eff_theta_step = _coerce_step_deg(
            theta_step_deg if theta_step_deg is not None else thetalines
        )
        if any(
            v is not None
            for v in (
                eff_theta0,
                eff_thetadir,
                eff_thetalim,
                r0,
                rlabelpos,
                rborder,
                eff_r_scale_log,
                eff_theta_step,
                thetalabel,
                eff_polar_rlabel,
            )
        ):
            self._handle.configure_polar(
                self._id,
                theta0_deg=eff_theta0,
                theta_dir=eff_thetadir,
                thetalim=eff_thetalim,
                r0=float(r0) if r0 is not None else None,
                r_label_pos_deg=float(rlabelpos) if rlabelpos is not None else None,
                show_r_border=bool(rborder) if rborder is not None else None,
                r_scale_log=eff_r_scale_log,
                theta_step_deg=eff_theta_step,
                theta_label=str(thetalabel) if thetalabel is not None else None,
                r_label=str(eff_polar_rlabel) if eff_polar_rlabel is not None else None,
            )

        # Support geo lonlocator/latlocator as aliases for lonlines/latlines
        if lonlines is None and lonlocator is not None:
            lonlines = lonlocator
        if latlines is None and latlocator is not None:
            latlines = latlocator

        eff_center_lon = (
            float(center_lon)
            if center_lon is not None
            else (float(lon0) if lon0 is not None else None)
        )
        eff_lonlim: tuple[float, float] | None = (
            (float(lonlim[0]), float(lonlim[1])) if lonlim is not None else None
        )
        eff_latlim: tuple[float, float] | None = (
            (float(latlim[0]), float(latlim[1])) if latlim is not None else None
        )
        lonmin = extra_format_kwargs.get("lonmin")
        lonmax = extra_format_kwargs.get("lonmax")
        if eff_lonlim is None and (lonmin is not None or lonmax is not None):
            eff_lonlim = (
                float(lonmin) if lonmin is not None else -180.0,
                float(lonmax) if lonmax is not None else 180.0,
            )
        latmin = extra_format_kwargs.get("latmin")
        latmax = extra_format_kwargs.get("latmax")
        if eff_latlim is None and (latmin is not None or latmax is not None):
            eff_latlim = (
                float(latmin) if latmin is not None else -90.0,
                float(latmax) if latmax is not None else 90.0,
            )
        if extent is not None and len(extent) == 4:
            if eff_lonlim is None:
                eff_lonlim = (float(extent[0]), float(extent[1]))
            if eff_latlim is None:
                eff_latlim = (float(extent[2]), float(extent[3]))
        eff_lon_step_arg, eff_lon_lines = _coerce_geo_lines(lonlines)
        eff_lat_step_arg, eff_lat_lines = _coerce_geo_lines(latlines)
        eff_lon_step = float(lon_step) if lon_step is not None else eff_lon_step_arg
        eff_lat_step = float(lat_step) if lat_step is not None else eff_lat_step_arg
        eff_round = round_boundary if round_boundary is not None else round
        eff_geo_minor = geogridminor if geogridminor is not None else gridminor
        eff_rotate_labels = rotate_labels if rotate_labels is not None else rotatelabels
        (
            show_geo_labels,
            show_lon_labels,
            show_lat_labels,
            lon_label_sides,
            lat_label_sides,
        ) = _parse_geo_label_sides(labels, lonlabels, latlabels)
        eff_geo_ocean = _resolve_geo_color_arg(
            ocean, oceancolor, str(rc.get("ocean.color", "#cfe5f5") or "#cfe5f5")
        )
        eff_geo_land = _resolve_geo_color_arg(
            land, landcolor, str(rc.get("land.color", "#eae4d8") or "#eae4d8")
        )
        eff_innerborders: bool | None
        eff_innerborders_color: str | None
        if isinstance(innerborders, str):
            if innerborders.strip().lower() in ("none", "false", ""):
                eff_innerborders = False
                eff_innerborders_color = innerborderscolor
            else:
                eff_innerborders = True
                eff_innerborders_color = (
                    innerborderscolor if innerborderscolor is not None else innerborders
                )
        elif innerborders is not None:
            eff_innerborders = bool(innerborders)
            eff_innerborders_color = innerborderscolor
        else:
            eff_innerborders = True if innerborderscolor is not None else None
            eff_innerborders_color = innerborderscolor

        has_geo_kwargs = any(
            v is not None
            for v in (
                eff_center_lon,
                coast,
                longrid,
                latgrid,
                eff_geo_ocean,
                eff_geo_land,
                borders,
                eff_innerborders,
                rivers,
                eff_lonlim,
                eff_latlim,
                boundinglat,
                eff_lon_step,
                eff_lat_step,
                eff_lon_lines,
                eff_lat_lines,
                show_geo_labels,
                show_lon_labels,
                show_lat_labels,
                lon_label_sides,
                lat_label_sides,
                eff_rotate_labels,
                dms,
                lakes,
                eff_round,
                geogridminor,
                gridminor if self.projection == "geo" else None,
                coastcolor,
                bordercolor,
                eff_innerborders_color,
                rivercolor,
                lakecolor,
            )
        )
        eff_quadrant = _parse_taylor_quadrant(quadrant)
        eff_ref_std = ref_std if ref_std is not None else refstd
        eff_corr_ticks = _parse_taylor_corr_ticks(
            corr_ticks if corr_ticks is not None else corrlocator
        )
        std_max = extra_format_kwargs.get("std_max")
        has_taylor_kwargs = any(
            v is not None
            for v in (
                eff_quadrant,
                eff_ref_std,
                show_rmsd,
                rlim,
                rmin,
                rmax,
                std_max,
                eff_corr_ticks,
                thetaunit,
                corrlabel,
            )
        )

        if basemap is not None:
            self._handle.set_basemap(self._id, str(basemap))

        if has_geo_kwargs or has_taylor_kwargs:
            proj_name = self.projection

            if proj_name == "taylor" and has_taylor_kwargs:
                new_std_max: float | None = None
                if rlim is not None:
                    new_std_max = float(rlim[1])
                elif rmax is not None:
                    new_std_max = float(rmax)
                elif std_max is not None:
                    new_std_max = float(std_max)
                self._handle.configure_taylor(
                    self._id,
                    quadrant=eff_quadrant,
                    ref_std=float(eff_ref_std) if eff_ref_std is not None else None,
                    show_rmsd=bool(show_rmsd) if show_rmsd is not None else None,
                    std_max=new_std_max,
                    corr_ticks=eff_corr_ticks,
                    theta_unit=str(thetaunit) if thetaunit is not None else None,
                    corr_label=str(corrlabel) if corrlabel is not None else None,
                )
            elif rlim is not None or rmin is not None or rmax is not None:
                if eff_ylim is None:
                    if rlim is not None:
                        eff_ylim = (float(rlim[0]), float(rlim[1]))
                    else:
                        r_lo = float(rmin) if rmin is not None else 0.0
                        r_hi = float(rmax) if rmax is not None else 1.0
                        eff_ylim = (r_lo, r_hi)

            if proj_name == "geo" and has_geo_kwargs:
                show_grat = (
                    bool(longrid or latgrid)
                    if (longrid is not None or latgrid is not None)
                    else None
                )
                self._handle.configure_geo(
                    self._id,
                    center_lon=eff_center_lon,
                    show_coastlines=bool(coast) if coast is not None else None,
                    show_graticules=show_grat,
                    ocean_color=eff_geo_ocean,
                    land_color=eff_geo_land,
                    show_borders=bool(borders) if borders is not None else None,
                    show_rivers=bool(rivers) if rivers is not None else None,
                    lonlim=eff_lonlim,
                    latlim=eff_latlim,
                    boundinglat=float(boundinglat) if boundinglat is not None else None,
                    lon_step=eff_lon_step,
                    lat_step=eff_lat_step,
                    show_labels=show_geo_labels,
                    show_lon_labels=show_lon_labels,
                    show_lat_labels=show_lat_labels,
                    dms=bool(dms) if dms is not None else None,
                    show_lakes=bool(lakes) if lakes is not None else None,
                    round_boundary=bool(eff_round) if eff_round is not None else None,
                    show_minor_graticules=(
                        bool(eff_geo_minor) if eff_geo_minor is not None else None
                    ),
                    coast_color=str(coastcolor) if coastcolor is not None else None,
                    border_color=str(bordercolor) if bordercolor is not None else None,
                    river_color=str(rivercolor) if rivercolor is not None else None,
                    lake_color=str(lakecolor) if lakecolor is not None else None,
                    innerborders=eff_innerborders,
                    innerborders_color=(
                        str(eff_innerborders_color)
                        if eff_innerborders_color is not None
                        else None
                    ),
                    lon_label_sides=lon_label_sides,
                    lat_label_sides=lat_label_sides,
                    rotate_labels=(
                        bool(eff_rotate_labels)
                        if eff_rotate_labels is not None
                        else None
                    ),
                    lon_lines=eff_lon_lines,
                    lat_lines=eff_lat_lines,
                )
                self._format_sync_geo_gridliner(
                    lonlocator=lonlocator,
                    latlocator=latlocator,
                    labels=labels,
                    lonlabels=lonlabels,
                    latlabels=latlabels,
                    show_geo_labels=show_geo_labels,
                )
                # Keep Rust x_bounds/y_bounds synced with geo lonlim/latlim on geo insets
                # so host zoom indicator rectangles map to the exact (lonlim, latlim) box.
                if self._is_inset:
                    if eff_lonlim is not None and eff_xlim is None:
                        eff_xlim = eff_lonlim
                    if eff_latlim is not None and eff_ylim is None:
                        eff_ylim = eff_latlim
            elif proj_name == "globe3d" and any(
                v is not None
                for v in (
                    coast,
                    borders,
                    rivers,
                    land,
                    landcolor,
                    ocean,
                    oceancolor,
                    longrid,
                    latgrid,
                )
            ):
                self._format_update_globe3d(
                    coast=coast,
                    borders=borders,
                    rivers=rivers,
                    longrid=longrid,
                    latgrid=latgrid,
                    eff_geo_ocean=eff_geo_ocean,
                    eff_geo_land=eff_geo_land,
                )
            elif has_geo_kwargs:
                import warnings as _warnings

                _warnings.warn(
                    "Ignoring geographic formatting keyword(s) on non-geographic axes.",
                    UserWarning,
                    stacklevel=3,
                )

        return eff_xlim, eff_ylim

    def _format_sync_geo_gridliner(
        self,
        *,
        lonlocator: LocatorLike,
        latlocator: LocatorLike,
        labels: bool | LabelLike | None,
        lonlabels: bool | str | Sequence[bool],
        latlabels: bool | str | Sequence[bool],
        show_geo_labels: bool | None,
    ) -> None:
        """Synchronize Cartopy-compatible gridliner proxy & toggle geo border labels."""
        gl = self.gridlines_major
        if lonlocator is not None:
            gl.xlocator = lonlocator
        if latlocator is not None:
            gl.ylocator = latlocator
        bflags = self._border_flags()
        has_multi = (
            self._figure is not None and len(getattr(self._figure, "_axes", ())) > 1
        )
        lbl_tok = str(labels).strip().lower() if isinstance(labels, str) else None
        if lbl_tok in ("both", "all"):
            top_on = bflags["top"] if has_multi else True
            bot_on = bflags["bottom"] if has_multi else True
            left_on = bflags["left"] if has_multi else True
            right_on = bflags["right"] if has_multi else True
        elif labels is True or show_geo_labels is True:
            top_on = False
            bot_on = bflags["bottom"] if has_multi else True
            left_on = bflags["left"] if has_multi else True
            right_on = False
        elif labels is False or show_geo_labels is False:
            top_on = bot_on = left_on = right_on = False
        else:
            top_on = gl.top_labels
            bot_on = gl.bottom_labels
            left_on = gl.left_labels
            right_on = gl.right_labels

        if lonlabels is not None:
            lon_tok = (
                str(lonlabels).strip().lower() if isinstance(lonlabels, str) else None
            )
            if lon_tok in ("both", "all", "bt", "tb", "lrtb", "lrbt"):
                top_on = bflags["top"] if has_multi else True
                bot_on = bflags["bottom"] if has_multi else True
            elif lon_tok in ("t", "top"):
                top_on = bflags["top"] if has_multi else True
                bot_on = False
            elif lon_tok in ("b", "bottom") or lonlabels is True:
                bot_on = bflags["bottom"] if has_multi else True
                top_on = False
            elif lonlabels is False or lon_tok in ("", "none", "false", "off"):
                top_on = bot_on = False

        if latlabels is not None:
            lat_tok = (
                str(latlabels).strip().lower() if isinstance(latlabels, str) else None
            )
            if lat_tok in ("both", "all", "lr", "rl", "lrtb", "lrbt"):
                left_on = bflags["left"] if has_multi else True
                right_on = bflags["right"] if has_multi else True
            elif lat_tok in ("r", "right"):
                right_on = bflags["right"] if has_multi else True
                left_on = False
            elif lat_tok in ("l", "left") or latlabels is True:
                left_on = bflags["left"] if has_multi else True
                right_on = False
            elif latlabels is False or lat_tok in ("", "none", "false", "off"):
                left_on = right_on = False

        self._toggle_gridliner_labels(top=top_on, bottom=bot_on)
        self._toggle_gridliner_labels(left=left_on, right=right_on)

    def _format_update_globe3d(
        self,
        *,
        coast: bool | None,
        borders: bool | None,
        rivers: bool | None,
        longrid: bool | None,
        latgrid: bool | None,
        eff_geo_ocean: str | None,
        eff_geo_land: str | None,
    ) -> None:
        """Apply geo feature toggles onto a 3D orthographic globe projection."""
        spec_axes = None
        try:
            spec_doc = json.loads(self._handle.spec_meta_json())
            spec_axes = self._find_ax_spec_in_doc(spec_doc, self._id)
        except (AttributeError, KeyError, RuntimeError, TypeError, ValueError) as exc:
            _LOGGER.debug("Failed to read projection spec from spec_meta_json: %s", exc)
            spec_axes = None
        proj_obj = spec_axes.get("projection") if isinstance(spec_axes, dict) else None
        g_cfg = (
            proj_obj["Globe3D"]
            if isinstance(proj_obj, dict) and "Globe3D" in proj_obj
            else {}
        )
        cam = g_cfg.get("camera") or {}
        show_grat = (
            bool(longrid or latgrid)
            if (longrid is not None or latgrid is not None)
            else bool(g_cfg.get("show_graticules", True))
        )
        globe_ocean = (
            eff_geo_ocean
            if eff_geo_ocean is not None
            else _color_obj_to_hex(g_cfg.get("ocean_color"))
        )
        globe_land = (
            eff_geo_land
            if eff_geo_land is not None
            else _color_obj_to_hex(g_cfg.get("land_color"))
        )
        self._handle.set_axes_projection_globe(
            self._id,
            elev=cam.get("elev_deg"),
            azim=cam.get("azim_deg"),
            distance=cam.get("distance"),
            show_coastlines=bool(coast)
            if coast is not None
            else bool(g_cfg.get("show_coastlines", True)),
            show_graticules=show_grat,
            ocean_color=globe_ocean,
            land_color=globe_land,
            show_borders=bool(borders)
            if borders is not None
            else bool(g_cfg.get("show_borders", False)),
            show_rivers=bool(rivers)
            if rivers is not None
            else bool(g_cfg.get("show_rivers", False)),
        )
