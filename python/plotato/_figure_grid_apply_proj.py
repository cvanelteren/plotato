"""Apply geographic, polar, Taylor, WCS, 3D, or plugin projections to an ``Axes``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from typing import cast as _typing_cast

import numpy as np

from ._figure_grid_axes import Proj
from ._figure_grid_proj import (
    _GEO_PROJECTION_ALIASES,
    _WCS_PROJECTION_CODES,
    _coerce_f64_pair,
    _extract_astropy_wcs_params,
    _extract_cartopy_crs_params,
    _parse_polar_rscale,
    _parse_polar_theta0,
    _parse_polar_thetadir,
    _parse_taylor_quadrant,
)
from ._figure_helpers import _coerce_color_arg, _opt_bool
from ._plotato import FigureHandle, available_geo_projections
from .axes import Axes


def _apply_axes_projection(
    ax: Axes,
    handle: FigureHandle,
    proj: Any,
    proj_kw: dict[str, Any] | None,
    elev: float | None,
    azim: float | None,
    distance: float | None,
    fov: float | None,
    orthographic: bool | None,
) -> None:
    if proj is None:
        return
    if isinstance(proj, Proj):
        merged_kw = {**proj.kwargs, **(proj_kw or {})}
        _apply_axes_projection(
            ax,
            handle,
            proj.name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return
    kw = dict(proj_kw) if proj_kw is not None else {}

    # Cartopy CRS instance -> native Plotato geo projection!
    crs_params = _extract_cartopy_crs_params(proj)
    if crs_params is not None:
        crs_name, crs_kw = crs_params
        merged_kw = {**crs_kw, **kw}
        _apply_axes_projection(
            ax,
            handle,
            crs_name,
            merged_kw,
            elev,
            azim,
            distance,
            fov,
            orthographic,
        )
        return

    # Duck-typed Astropy WCS object -> native pure-Rust FITS WCS projection (including SIP)!
    wcs_params = _extract_astropy_wcs_params(proj)
    if wcs_params is not None:
        frame = str(kw.get("frame", wcs_params["frame"]))
        handle.set_wcs_projection(
            ax._id,
            projection=str(kw.get("projection", wcs_params["projection"])),
            crpix=tuple(kw.get("crpix", wcs_params["crpix"])),
            crval=tuple(kw.get("crval", wcs_params["crval"])),
            cd=_typing_cast(
                tuple[tuple[float, float], tuple[float, float]],
                tuple(tuple(row) for row in kw.get("cd", wcs_params["cd"])),
            ),
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a", wcs_params["sip_a"]),
            sip_b=kw.get("sip_b", wcs_params["sip_b"]),
            sip_ap=kw.get("sip_ap", wcs_params["sip_ap"]),
            sip_bp=kw.get("sip_bp", wcs_params["sip_bp"]),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        frame_u = frame.upper()
        if frame_u.startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame_u.startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return

    if not isinstance(proj, str):
        raise TypeError(
            f"projection must be a str, Astropy WCS, dict, or sequence thereof, got {type(proj).__name__}"
        )
    p = proj.strip().lower()
    from .plugins import _PROJECTION_REGISTRY, _resolve_custom_projection

    if p in _PROJECTION_REGISTRY:
        custom_proj = _resolve_custom_projection(p)
        if custom_proj is not None:
            handler, default_aspect = custom_proj
            ax._custom_projection = p  # type: ignore[attr-defined]
            if default_aspect is not None:
                ax.format(aspect=default_aspect)
            handler(ax, **kw)
            return
    _wcs_only_keys = (
        "wcs",
        "crpix",
        "crval",
        "cd",
        "cdelt",
        "frame",
        "sip_a",
        "sip_b",
        "sip_ap",
        "sip_bp",
    )
    _is_wcs_code = p in ("wcs", "astro") or (
        p in _WCS_PROJECTION_CODES
        and (p not in _GEO_PROJECTION_ALIASES or any(k in kw for k in _wcs_only_keys))
    )
    if _is_wcs_code:
        if "wcs" in kw and _extract_astropy_wcs_params(kw["wcs"]) is not None:
            wcs_obj = kw.pop("wcs")
            _apply_axes_projection(
                ax, handle, wcs_obj, kw, elev, azim, distance, fov, orthographic
            )
            return
        code = str(kw.get("projection", "TAN" if p in ("wcs", "astro") else p.upper()))
        crpix = tuple(kw.get("crpix", (128.0, 128.0)))
        crval = tuple(kw.get("crval", (180.0, 30.0)))
        if "cd" in kw:
            cd_raw = kw["cd"]
            cd = (
                (float(cd_raw[0][0]), float(cd_raw[0][1])),
                (float(cd_raw[1][0]), float(cd_raw[1][1])),
            )
        elif "cdelt" in kw:
            cdelt = kw["cdelt"]
            cd = ((float(cdelt[0]), 0.0), (0.0, float(cdelt[1])))
        else:
            cd = ((-0.01, 0.0), (0.0, 0.01))
        frame = str(kw.get("frame", "ICRS"))
        handle.set_wcs_projection(
            ax._id,
            projection=code,
            crpix=(float(crpix[0]), float(crpix[1])),
            crval=(float(crval[0]), float(crval[1])),
            cd=cd,
            frame=frame,
            show_grid=bool(kw.get("show_grid", kw.get("grid", True))),
            grid_color=kw.get("grid_color"),
            grid_alpha=float(kw.get("grid_alpha", 0.45)),
            sip_a=kw.get("sip_a"),
            sip_b=kw.get("sip_b"),
            sip_ap=kw.get("sip_ap"),
            sip_bp=kw.get("sip_bp"),
            grid_linestyle=kw.get("grid_linestyle", kw.get("ls")),
            grid_linewidth=kw.get("grid_linewidth", kw.get("lw")),
            spacing_lon_deg=kw.get("spacing_lon_deg"),
            spacing_lat_deg=kw.get("spacing_lat_deg"),
            formatter_lon=kw.get("formatter_lon"),
            formatter_lat=kw.get("formatter_lat"),
        )
        ax._wcs_frame = frame
        if frame.upper().startswith("GAL"):
            ax.format(xlabel="Galactic l", ylabel="Galactic b")
        elif frame.upper().startswith("ECL"):
            ax.format(xlabel="Ecliptic Lon", ylabel="Ecliptic Lat")
        else:
            ax.format(xlabel="RA", ylabel="Dec")
        return
    if p in ("ternary", "simplex"):
        from .ternary import init_ternary_axes

        init_ternary_axes(
            ax,
            scale=float(kw.get("scale", 1.0)),
            nticks=int(kw.get("nticks", 5)),
            grid=bool(kw.get("grid", True)),
            show_ticks=bool(kw.get("show_ticks", kw.get("ticks", True))),
            gridcolor=kw.get("gridcolor", kw.get("grid_color")),
            gridalpha=float(kw.get("gridalpha", kw.get("grid_alpha", 0.32))),
            edgecolor=kw.get("edgecolor", kw.get("edge_color")),
            tlabel=kw.get("tlabel", kw.get("alabel")),
            llabel=kw.get("llabel", kw.get("blabel")),
            rlabel=kw.get("rlabel", kw.get("clabel")),
            facecolor=kw.get("facecolor"),
        )
        return
    if p == "taylor":
        quadrant = _parse_taylor_quadrant(kw.get("quadrant", 1))
        std_max_val = kw.get("std_max")
        if std_max_val is None and kw.get("rlim") is not None:
            rlim_v = kw["rlim"]
            if isinstance(rlim_v, (Sequence, np.ndarray)) and len(rlim_v) == 2:
                std_max_val = rlim_v[1]
        taylor_extra = {}
        ct = kw.get("corr_ticks", kw.get("corrticks"))
        if ct is not None:
            taylor_extra["corr_ticks"] = [float(v) for v in ct]
        if kw.get("theta_unit") is not None:
            taylor_extra["theta_unit"] = str(kw["theta_unit"])
        cl = kw.get("corr_label", kw.get("corrlabel"))
        if cl is not None:
            taylor_extra["corr_label"] = str(cl)
        handle.set_axes_projection_taylor(
            ax._id,
            quadrant=quadrant,
            std_max=float(std_max_val) if std_max_val is not None else None,
            ref_std=float(kw["ref_std"]) if kw.get("ref_std") is not None else None,
            show_rmsd=bool(kw.get("show_rmsd", True)),
            **taylor_extra,
        )
        return
    if p in ("2d", "cart", "cartesian", "cartesian2d", "rectilinear"):
        return
    if p == "geo" and kw.get("map_projection") is not None:
        mp_proj = kw.pop("map_projection")
        _apply_axes_projection(
            ax, handle, mp_proj, kw, elev, azim, distance, fov, orthographic
        )
        return
    if p in ("3d", "threed", "three"):
        ax._is_3d = True
        handle.set_axes_projection_3d(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            fov=kw.get("fov", fov),
            orthographic=_opt_bool(kw.get("orthographic", orthographic)),
        )
        return
    if p == "polar":
        handle.set_axes_projection_polar(ax._id)
        polar_kw = {}
        t0 = kw.get("theta0_deg", kw.get("theta0", kw.get("theta_zero_location")))
        if t0 is not None:
            polar_kw["theta0_deg"] = _parse_polar_theta0(t0)
        td = kw.get("theta_dir", kw.get("thetadir", kw.get("theta_direction")))
        if td is not None:
            polar_kw["theta_dir"] = _parse_polar_thetadir(td)
        if kw.get("thetalim") is not None:
            polar_kw["thetalim"] = _coerce_f64_pair(kw["thetalim"], "thetalim")
        if kw.get("r0") is not None:
            polar_kw["r0"] = float(kw["r0"])
        rlp = kw.get("r_label_pos_deg", kw.get("rlabelpos", kw.get("r_label_position")))
        if rlp is not None:
            polar_kw["r_label_pos_deg"] = float(rlp)
        rb = kw.get("show_r_border", kw.get("rborder"))
        if rb is not None:
            polar_kw["show_r_border"] = bool(rb)
        rs = kw.get("r_scale_log", kw.get("rscale"))
        if rs is not None:
            polar_kw["r_scale_log"] = _parse_polar_rscale(rs)
        ts = kw.get("theta_step_deg", kw.get("thetastep", kw.get("theta_step")))
        if ts is not None:
            polar_kw["theta_step_deg"] = float(ts)
        tlab = kw.get("theta_label", kw.get("thetalabel"))
        if tlab is not None:
            polar_kw["theta_label"] = str(tlab)
        rlab = kw.get("r_label", kw.get("rlabel"))
        if rlab is not None:
            polar_kw["r_label"] = str(rlab)
        if polar_kw:
            handle.configure_polar(ax._id, **polar_kw)
        return
    if p in ("globe", "globe3d"):
        ax._is_3d = True
        handle.set_axes_projection_globe(
            ax._id,
            elev=kw.get("elev", elev),
            azim=kw.get("azim", azim),
            distance=kw.get("distance", distance),
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
        )
        return
    if p in _GEO_PROJECTION_ALIASES:
        geo_extra = {}
        if kw.get("std_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["std_parallels"], "std_parallels"
            )
        elif kw.get("standard_parallels") is not None:
            geo_extra["std_parallels"] = _coerce_f64_pair(
                kw["standard_parallels"], "standard_parallels"
            )
        elif kw.get("lat_1") is not None and kw.get("lat_2") is not None:
            geo_extra["std_parallels"] = (float(kw["lat_1"]), float(kw["lat_2"]))
        if kw.get("satellite_height") is not None:
            geo_extra["satellite_height"] = float(kw["satellite_height"])
        if kw.get("lonlim") is not None:
            geo_extra["lonlim"] = _coerce_f64_pair(kw["lonlim"], "lonlim")
        if kw.get("latlim") is not None:
            geo_extra["latlim"] = _coerce_f64_pair(kw["latlim"], "latlim")
        if kw.get("boundinglat") is not None:
            geo_extra["boundinglat"] = float(kw["boundinglat"])
        from ._axes_helpers import _coerce_geo_lines, _parse_geo_label_sides

        lon_step_arg, lon_lines_arg = _coerce_geo_lines(kw.get("lonlines"))
        lat_step_arg, lat_lines_arg = _coerce_geo_lines(kw.get("latlines"))
        if kw.get("lon_step") is not None:
            geo_extra["lon_step"] = float(kw["lon_step"])
        elif lon_step_arg is not None:
            geo_extra["lon_step"] = lon_step_arg
        if kw.get("lat_step") is not None:
            geo_extra["lat_step"] = float(kw["lat_step"])
        elif lat_step_arg is not None:
            geo_extra["lat_step"] = lat_step_arg
        if kw.get("lon_lines") is not None:
            geo_extra["lon_lines"] = [float(v) for v in kw["lon_lines"]]
        elif lon_lines_arg is not None:
            geo_extra["lon_lines"] = lon_lines_arg
        if kw.get("lat_lines") is not None:
            geo_extra["lat_lines"] = [float(v) for v in kw["lat_lines"]]
        elif lat_lines_arg is not None:
            geo_extra["lat_lines"] = lat_lines_arg
        sl = kw.get("show_labels", kw.get("labels"))
        sllon = kw.get("show_lon_labels", kw.get("lonlabels"))
        sllat = kw.get("show_lat_labels", kw.get("latlabels"))
        p_sl, p_lon, p_lat, p_lon_s, p_lat_s = _parse_geo_label_sides(sl, sllon, sllat)
        if p_sl is not None:
            geo_extra["show_labels"] = p_sl
        if p_lon is not None:
            geo_extra["show_lon_labels"] = p_lon
        if p_lat is not None:
            geo_extra["show_lat_labels"] = p_lat
        if kw.get("lon_label_sides") is not None:
            geo_extra["lon_label_sides"] = str(kw["lon_label_sides"])
        elif p_lon_s is not None:
            geo_extra["lon_label_sides"] = p_lon_s
        if kw.get("lat_label_sides") is not None:
            geo_extra["lat_label_sides"] = str(kw["lat_label_sides"])
        elif p_lat_s is not None:
            geo_extra["lat_label_sides"] = p_lat_s
        rot_lbl = kw.get("rotate_labels", kw.get("rotatelabels"))
        if rot_lbl is not None:
            geo_extra["rotate_labels"] = bool(rot_lbl)
        if kw.get("dms") is not None:
            geo_extra["dms"] = bool(kw["dms"])
        slakes = kw.get("show_lakes", kw.get("lakes"))
        if slakes is not None:
            geo_extra["show_lakes"] = bool(slakes)
        rb = kw.get("round_boundary", kw.get("round"))
        if rb is not None:
            geo_extra["round_boundary"] = bool(rb)
        if kw.get("show_minor_graticules") is not None:
            geo_extra["show_minor_graticules"] = bool(kw["show_minor_graticules"])
        if kw.get("coast_color") is not None:
            geo_extra["coast_color"] = _coerce_color_arg(kw["coast_color"])
        if kw.get("border_color") is not None:
            geo_extra["border_color"] = _coerce_color_arg(kw["border_color"])
        if kw.get("river_color") is not None:
            geo_extra["river_color"] = _coerce_color_arg(kw["river_color"])
        if kw.get("lake_color") is not None:
            geo_extra["lake_color"] = _coerce_color_arg(kw["lake_color"])
        sib = kw.get("show_innerborders", kw.get("innerborders"))
        if isinstance(sib, str):
            if sib.strip().lower() in ("none", "false", ""):
                geo_extra["show_innerborders"] = False
            else:
                geo_extra["show_innerborders"] = True
                if kw.get("innerborders_color", kw.get("innerborderscolor")) is None:
                    geo_extra["innerborders_color"] = _coerce_color_arg(sib)
        elif sib is not None:
            geo_extra["show_innerborders"] = bool(sib)
        ibc = kw.get("innerborders_color", kw.get("innerborderscolor"))
        if ibc is not None:
            geo_extra["innerborders_color"] = _coerce_color_arg(ibc)
        for k_in, cast in (
            ("pole_lon", float),
            ("pole_lat", float),
            ("central_rotated_lon", float),
            ("zone", int),
            ("southern", bool),
            ("std_parallel", float),
            ("azimuth_deg", float),
            ("lon1", float),
            ("lat1", float),
            ("lon2", float),
            ("lat2", float),
        ):
            if kw.get(k_in) is not None:
                geo_extra[k_in] = cast(kw[k_in])

        center_lon_val = kw.get(
            "center_lon", kw.get("lon_0", kw.get("lon0", kw.get("central_longitude")))
        )
        center_lat_val = kw.get(
            "center_lat", kw.get("lat_0", kw.get("lat0", kw.get("central_latitude")))
        )
        handle.set_axes_projection_geo(
            ax._id,
            projection=_GEO_PROJECTION_ALIASES[p],
            center_lon=float(center_lon_val) if center_lon_val is not None else None,
            center_lat=float(center_lat_val) if center_lat_val is not None else None,
            show_coastlines=_opt_bool(kw.get("show_coastlines", kw.get("coastlines"))),
            show_graticules=_opt_bool(kw.get("show_graticules", kw.get("graticules"))),
            ocean_color=_coerce_color_arg(kw.get("ocean_color", kw.get("ocean"))),
            land_color=_coerce_color_arg(kw.get("land_color", kw.get("land"))),
            show_borders=_opt_bool(kw.get("show_borders", kw.get("borders"))),
            show_rivers=_opt_bool(kw.get("show_rivers", kw.get("rivers"))),
            **geo_extra,
        )
        return
    from .plugins import _resolve_custom_projection

    if (custom_proj := _resolve_custom_projection(p)) is not None:
        handler, default_aspect = custom_proj
        ax._custom_projection = p  # type: ignore[attr-defined]
        if default_aspect is not None:
            ax.format(aspect=default_aspect)
        handler(ax, **kw)
        return
    from .rosti import rosti_error as _rosti_error

    raise ValueError(
        _rosti_error(
            "projection",
            f"Unknown projection {proj!r}; expected '2d', '3d', 'polar', 'taylor', 'ternary', 'wcs'/'astro', or one of {available_geo_projections()}",
            value=proj,
            candidates=[
                "2d",
                "3d",
                "polar",
                "taylor",
                "ternary",
                "wcs",
                "astro",
                *available_geo_projections(),
            ],
        )
    )
