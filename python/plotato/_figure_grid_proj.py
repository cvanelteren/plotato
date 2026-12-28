"""Projection alias tables, WCS/Cartopy extractors, and mosaic/polar parsers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from ._typing import ArrayLike

import numpy as np

from ._figure_grid_axes import Proj

_GEO_2_TO_1_PROJECTIONS = frozenset(
    {
        "platecarree",
        "robinson",
        "mollweide",
        "equal_earth",
        "hammer",
        "aitoff",
        "sinu",
        "eck1",
        "eck2",
        "eck3",
        "eck4",
        "eck5",
        "eck6",
        "kav7",
        "wintri",
        "mill",
        "cea",
        "behrmann",
        "gall",
        "peters",
        "igh",
    }
)


def _default_proj_aspect(proj_item: object) -> float:
    """Return natural width/height aspect ratio for a reference subplot projection."""
    if proj_item is None:
        return 1.0
    if isinstance(proj_item, Proj):
        return _default_proj_aspect(proj_item.name)
    crs_params = _extract_cartopy_crs_params(proj_item)
    if crs_params is not None:
        return 2.0 if crs_params[0] in _GEO_2_TO_1_PROJECTIONS else 1.0
    if isinstance(proj_item, str):
        p = proj_item.strip().lower()
        if p in ("ternary", "simplex"):
            return 1.16
        canon = _GEO_PROJECTION_ALIASES.get(p)
        if canon in _GEO_2_TO_1_PROJECTIONS:
            return 2.0
    return 1.0


_GEO_PROJECTION_ALIASES: dict[str, str] = {
    "geo": "platecarree",
    "eqc": "platecarree",
    "longlat": "platecarree",
    "pcarree": "platecarree",
    "cyl": "platecarree",
    "platecarree": "platecarree",
    "plate_carree": "platecarree",
    "plate-carree": "platecarree",
    "equirectangular": "platecarree",
    "merc": "mercator",
    "mercator": "mercator",
    "robin": "robinson",
    "robinson": "robinson",
    "moll": "mollweide",
    "mollweide": "mollweide",
    "ortho": "orthographic",
    "orthographic": "orthographic",
    "eqearth": "equal_earth",
    "equal_earth": "equal_earth",
    "equalearth": "equal_earth",
    "equal-earth": "equal_earth",
    "hammer": "hammer",
    "aitoff": "aitoff",
    "sinu": "sinu",
    "sinusoidal": "sinu",
    "eck4": "eck4",
    "eckert4": "eck4",
    "eckert_iv": "eck4",
    "eckert-iv": "eck4",
    "npstere": "npstere",
    "north_polar_stereographic": "npstere",
    "north-polar-stereographic": "npstere",
    "northpolarstereo": "npstere",
    "north_polar_stereo": "npstere",
    "spstere": "spstere",
    "south_polar_stereographic": "spstere",
    "south-polar-stereographic": "spstere",
    "southpolarstereo": "spstere",
    "south_polar_stereo": "spstere",
    "kav7": "kav7",
    "kavrayskiy7": "kav7",
    "kavrayskiyvii": "kav7",
    "kavrayskiy_vii": "kav7",
    "kavrayskiy-vii": "kav7",
    "wintri": "wintri",
    "winkeltripel": "wintri",
    "winkel_tripel": "wintri",
    "winkel-tripel": "wintri",
    "npaeqd": "npaeqd",
    "north_polar_azimuthal_equidistant": "npaeqd",
    "northpolarazimuthalequidistant": "npaeqd",
    "north-polar-azimuthal-equidistant": "npaeqd",
    "spaeqd": "spaeqd",
    "south_polar_azimuthal_equidistant": "spaeqd",
    "southpolarazimuthalequidistant": "spaeqd",
    "south-polar-azimuthal-equidistant": "spaeqd",
    "nplaea": "nplaea",
    "north_polar_lambert_azimuthal_equal_area": "nplaea",
    "northpolarlambertazimuthalequalarea": "nplaea",
    "north-polar-lambert-azimuthal-equal-area": "nplaea",
    "splaea": "splaea",
    "south_polar_lambert_azimuthal_equal_area": "splaea",
    "southpolarlambertazimuthalequalarea": "splaea",
    "south-polar-lambert-azimuthal-equal-area": "splaea",
    "npgnom": "npgnom",
    "north_polar_gnomonic": "npgnom",
    "northpolargnomonic": "npgnom",
    "north-polar-gnomonic": "npgnom",
    "spgnom": "spgnom",
    "south_polar_gnomonic": "spgnom",
    "southpolargnomonic": "spgnom",
    "south-polar-gnomonic": "spgnom",
    "lcc": "lcc",
    "lambertconformal": "lcc",
    "lambert_conformal": "lcc",
    "lambert-conformal": "lcc",
    "lambert_conformal_conic": "lcc",
    "lambertconformalconic": "lcc",
    "aea": "aea",
    "albers": "aea",
    "albersequalarea": "aea",
    "albers_equal_area": "aea",
    "albers-equal-area": "aea",
    "laea": "laea",
    "lambertazimuthalequalarea": "laea",
    "lambert_azimuthal_equal_area": "laea",
    "lambert-azimuthal-equal-area": "laea",
    "aeqd": "aeqd",
    "azimuthalequidistant": "aeqd",
    "azimuthal_equidistant": "aeqd",
    "azimuthal-equidistant": "aeqd",
    "stere": "stere",
    "stereographic": "stere",
    "gnom": "gnom",
    "gnomonic": "gnom",
    "tmerc": "tmerc",
    "transversemercator": "tmerc",
    "transverse_mercator": "tmerc",
    "transverse-mercator": "tmerc",
    "mill": "mill",
    "miller": "mill",
    "eqdc": "eqdc",
    "equidistantconic": "eqdc",
    "equidistant_conic": "eqdc",
    "equidistant-conic": "eqdc",
    "geos": "geos",
    "geostationary": "geos",
    "rotpole": "rotpole",
    "rotatedpole": "rotpole",
    "rotated_pole": "rotpole",
    "rotated-pole": "rotpole",
    "igh": "igh",
    "goode": "igh",
    "goodehomolosine": "igh",
    "goode_homolosine": "igh",
    "goode-homolosine": "igh",
    "interruptedgoodehomolosine": "igh",
    "interrupted_goode_homolosine": "igh",
    "interrupted-goode-homolosine": "igh",
    "utm": "utm",
    "nsper": "nsper",
    "nearsideperspective": "nsper",
    "nearside_perspective": "nsper",
    "nearside-perspective": "nsper",
    "eck1": "eck1",
    "eckert1": "eck1",
    "eckert_i": "eck1",
    "eckert-i": "eck1",
    "eck2": "eck2",
    "eckert2": "eck2",
    "eckert_ii": "eck2",
    "eckert-ii": "eck2",
    "eck3": "eck3",
    "eckert3": "eck3",
    "eckert_iii": "eck3",
    "eckert-iii": "eck3",
    "eck5": "eck5",
    "eckert5": "eck5",
    "eckert_v": "eck5",
    "eckert-v": "eck5",
    "eck6": "eck6",
    "eckert6": "eck6",
    "eckert_vi": "eck6",
    "eckert-vi": "eck6",
    "cass": "cass",
    "cassini": "cass",
    "cassini_soldner": "cass",
    "cassini-soldner": "cass",
    "poly": "poly",
    "polyconic": "poly",
    "cea": "cea",
    "cylindricalequalarea": "cea",
    "cylindrical_equal_area": "cea",
    "cylindrical-equal-area": "cea",
    "lambertcylindrical": "cea",
    "lambert_cylindrical": "cea",
    "lambert-cylindrical": "cea",
    "lambert_cylindrical_equal_area": "cea",
    "behrmann": "behrmann",
    "gall": "gall",
    "peters": "peters",
    "gall_peters": "peters",
    "gall-peters": "peters",
    "gallpeters": "peters",
    "hobo_dyer": "hobo_dyer",
    "hobo-dyer": "hobo_dyer",
    "hobodyer": "hobo_dyer",
    "europp": "europp",
    "euro_pp": "europp",
    "euro-pp": "europp",
    "osgb": "osgb",
    "osgb36": "osgb",
    "osgb_1936": "osgb",
    "osgb-1936": "osgb",
    "british_national_grid": "osgb",
    "bng": "osgb",
    "healpix": "healpix",
    "hpx": "healpix",
    "spilhaus": "spilhaus",
    "oblique_mercator": "oblique_mercator",
    "obliquemercator": "oblique_mercator",
    "oblique-mercator": "oblique_mercator",
    "omerc": "oblique_mercator",
    "hotine": "oblique_mercator",
    "hotine_oblique_mercator": "oblique_mercator",
    "hotine-oblique-mercator": "oblique_mercator",
    "natural_earth": "natural_earth",
    "naturalearth": "natural_earth",
    "natural-earth": "natural_earth",
    "natearth": "natural_earth",
    "ne1": "natural_earth",
    "natural_earth1": "natural_earth",
    "natural-earth1": "natural_earth",
    "natural_earth_i": "natural_earth",
    "natural-earth-i": "natural_earth",
    "natural_earth2": "natural_earth2",
    "naturalearth2": "natural_earth2",
    "natural-earth2": "natural_earth2",
    "natural_earth_2": "natural_earth2",
    "natural-earth-2": "natural_earth2",
    "natural_earth_ii": "natural_earth2",
    "natural-earth-ii": "natural_earth2",
    "natearth2": "natural_earth2",
    "ne2": "natural_earth2",
    "wagner4": "wagner4",
    "wag4": "wagner4",
    "wagner_iv": "wagner4",
    "wagner-iv": "wagner4",
    "wagneriv": "wagner4",
    "wagner_4": "wagner4",
    "wagner-4": "wagner4",
    "putp2p": "wagner4",
    "wagner7": "wagner7",
    "wag7": "wagner7",
    "wagner_vii": "wagner7",
    "wagner-vii": "wagner7",
    "wagnervii": "wagner7",
    "wagner_7": "wagner7",
    "wagner-7": "wagner7",
    "bonne": "bonne",
    "werner": "werner",
    "two_point_equidistant": "two_point_equidistant",
    "twopointequidistant": "two_point_equidistant",
    "two-point-equidistant": "two_point_equidistant",
    "tpeqd": "two_point_equidistant",
}


_WCS_PROJECTION_CODES = (
    "tan",
    "sin",
    "arc",
    "stg",
    "zea",
    "ncp",
    "ait",
    "mol",
    "car",
    "mer",
    "cea",
    "sfl",
    "par",
    "cyp",
)


def _extract_sip_matrix(sip: object, attr: str) -> list[list[float]] | None:
    mat = getattr(sip, attr, None)
    if mat is None:
        return None
    arr = np.asarray(mat, dtype=np.float64)
    if arr.ndim != 2 or arr.size == 0:
        return None
    return arr.tolist()


def _extract_astropy_wcs_params(obj: Any) -> dict[str, object] | None:
    """Detect an `astropy.wcs.WCS` (or duck-typed WCS) and extract native FITS WCS + SIP parameters."""
    wcs_inner = getattr(obj, "wcs", None)
    if wcs_inner is None or not hasattr(wcs_inner, "ctype"):
        return None
    ctypes = list(wcs_inner.ctype)
    if len(ctypes) < 2:
        return None
    c0 = str(ctypes[0]).strip().upper()
    c1 = str(ctypes[1]).strip().upper()
    c0_base = c0[:-4] if c0.endswith("-SIP") else c0
    code = c0_base.rsplit("-", 1)[-1] if "-" in c0_base else c0_base
    if code.lower() not in _WCS_PROJECTION_CODES:
        return None
    crpix = (float(wcs_inner.crpix[0]), float(wcs_inner.crpix[1]))
    crval = (float(wcs_inner.crval[0]), float(wcs_inner.crval[1]))
    if hasattr(obj, "pixel_scale_matrix"):
        psm = obj.pixel_scale_matrix
        cd = (
            (float(psm[0, 0]), float(psm[0, 1])),
            (float(psm[1, 0]), float(psm[1, 1])),
        )
    elif hasattr(wcs_inner, "has_cd") and wcs_inner.has_cd():
        m = wcs_inner.cd
        cd = (
            (float(m[0, 0]), float(m[0, 1])),
            (float(m[1, 0]), float(m[1, 1])),
        )
    else:
        pc = wcs_inner.get_pc()
        cdelt = wcs_inner.cdelt
        cd = (
            (float(pc[0, 0] * cdelt[0]), float(pc[0, 1] * cdelt[0])),
            (float(pc[1, 0] * cdelt[1]), float(pc[1, 1] * cdelt[1])),
        )
    if c0.startswith("GLON") or c1.startswith("GLAT"):
        frame = "GALACTIC"
    elif c0.startswith("ELON") or c1.startswith("ELAT"):
        frame = "ECLIPTIC"
    else:
        frame = str(getattr(wcs_inner, "radesys", "ICRS") or "ICRS")

    sip = getattr(obj, "sip", None)
    return {
        "projection": code,
        "crpix": crpix,
        "crval": crval,
        "cd": cd,
        "frame": frame,
        "sip_a": _extract_sip_matrix(sip, "a") if sip is not None else None,
        "sip_b": _extract_sip_matrix(sip, "b") if sip is not None else None,
        "sip_ap": _extract_sip_matrix(sip, "ap") if sip is not None else None,
        "sip_bp": _extract_sip_matrix(sip, "bp") if sip is not None else None,
    }


def _extract_cartopy_crs_params(obj: object) -> tuple[str, dict[str, object]] | None:
    """Detect a `cartopy.crs.Projection` / `CRS` instance and extract `(proj_name, proj_kw)`."""
    if obj is None or isinstance(obj, (str, Proj, dict)):
        return None
    mod = getattr(type(obj), "__module__", "") or ""
    p4 = getattr(obj, "proj4_params", None)
    if not (mod.startswith("cartopy.crs") or isinstance(p4, dict)):
        return None
    cls_key = type(obj).__name__.strip().lower()
    proj_name = _GEO_PROJECTION_ALIASES.get(cls_key)
    if proj_name is None and isinstance(p4, dict):
        p4_proj = str(p4.get("proj", "")).strip().lower()
        proj_name = _GEO_PROJECTION_ALIASES.get(p4_proj)
    if proj_name is None:
        proj_name = "platecarree"
    kw: dict[str, object] = {}
    if isinstance(p4, dict):
        if p4.get("lon_0") is not None:
            kw["center_lon"] = float(p4["lon_0"])
        if p4.get("lat_0") is not None:
            kw["center_lat"] = float(p4["lat_0"])
        if p4.get("lat_1") is not None and p4.get("lat_2") is not None:
            kw["std_parallels"] = (float(p4["lat_1"]), float(p4["lat_2"]))
        if p4.get("lat_ts") is not None:
            kw["std_parallel"] = float(p4["lat_ts"])
        if p4.get("h") is not None:
            kw["satellite_height"] = float(p4["h"])
        if p4.get("zone") is not None:
            kw["zone"] = int(p4["zone"])
        if "south" in p4:
            kw["southern"] = True
        if p4.get("o_lon_p") is not None:
            kw["pole_lon"] = float(p4["o_lon_p"])
        if p4.get("o_lat_p") is not None:
            kw["pole_lat"] = float(p4["o_lat_p"])
    return proj_name, kw


def _parse_mosaic_array(
    arr: ArrayLike,
) -> tuple[int, int, list[tuple[int, int, int, int]], list[int]]:
    """Convert a 1D/2D integer or string mosaic array into `(nrows, ncols, cells, sorted_ids)`.

    Zero (or `""` / `"."` / `None` in string mosaics) denotes an empty cell;
    positive integers (or non-empty string labels) denote spanning subplots.
    """
    np_arr = np.asarray(arr)
    if np_arr.ndim == 1:
        if np_arr.shape[0] == 0:
            raise ValueError("mosaic array must be a non-empty 1D or 2D grid")
        np_arr = np_arr.reshape(1, -1)
    if np_arr.ndim != 2 or np_arr.shape[0] == 0 or np_arr.shape[1] == 0:
        raise ValueError("mosaic array must be a non-empty 2D integer grid")

    if np_arr.dtype.kind in ("U", "S", "O"):
        label_to_id: dict[object, int] = {}
        next_id = 1
        int_grid = np.zeros(np_arr.shape, dtype=np.int64)
        for r in range(np_arr.shape[0]):
            for c in range(np_arr.shape[1]):
                val = np_arr[r, c]
                if isinstance(val, bytes):
                    val = val.decode("utf-8")
                if val is None:
                    int_grid[r, c] = 0
                elif isinstance(val, str):
                    s = val.strip()
                    if s in ("", "."):
                        int_grid[r, c] = 0
                    else:
                        if s not in label_to_id:
                            label_to_id[s] = next_id
                            next_id += 1
                        int_grid[r, c] = label_to_id[s]
                elif isinstance(val, (int, np.integer)) and not isinstance(val, bool):
                    iv = int(val)
                    if iv < 0:
                        raise ValueError(
                            "mosaic array entries must be >= 0 (0 = empty cell)"
                        )
                    int_grid[r, c] = iv
                else:
                    raise TypeError(
                        f"mosaic array must contain integers or strings, got {type(val).__name__}"
                    )
        np_arr = int_grid
    elif not np.issubdtype(np_arr.dtype, np.integer):
        raise TypeError(f"mosaic array must contain integers, got dtype {np_arr.dtype}")

    nrows, ncols = int(np_arr.shape[0]), int(np_arr.shape[1])
    if int(np.min(np_arr)) < 0:
        raise ValueError("mosaic array entries must be >= 0 (0 = empty cell)")

    ids = sorted({int(v) for v in np_arr.ravel() if int(v) > 0})
    if not ids:
        raise ValueError("mosaic array must contain at least one positive subplot ID")

    cells: list[tuple[int, int, int, int]] = []
    for sid in ids:
        rs, cs = np.where(np_arr == sid)
        r0, r1 = int(rs.min()), int(rs.max())
        c0, c1 = int(cs.min()), int(cs.max())
        block = np_arr[r0 : r1 + 1, c0 : c1 + 1]
        if not np.all(block == sid):
            raise ValueError(
                f"mosaic subplot ID {sid} must form a contiguous rectangle"
            )
        cells.append((r0, c0, r1 - r0 + 1, c1 - c0 + 1))
    return nrows, ncols, cells, ids


_TAYLOR_QUADRANT_ALIASES: dict[str, int] = {
    "1": 1,
    "q1": 1,
    "1q": 1,
    "quarter": 1,
    "pos": 1,
    "positive": 1,
    "ne": 1,
    "ur": 1,
    "upper right": 1,
    "upper-right": 1,
    "upper_right": 1,
    "2": 2,
    "q2": 2,
    "2q": 2,
    "half": 2,
    "semi": 2,
    "semicircle": 2,
    "both": 2,
    "nw": 2,
    "ul": 2,
    "upper left": 2,
    "upper-left": 2,
    "upper_left": 2,
    "3": 3,
    "q3": 3,
    "3q": 3,
    "three_quarter": 3,
    "three-quarter": 3,
    "sw": 3,
    "ll": 3,
    "lower left": 3,
    "lower-left": 3,
    "lower_left": 3,
    "4": 4,
    "q4": 4,
    "4q": 4,
    "full": 4,
    "circle": 4,
    "all": 4,
    "se": 4,
    "lr": 4,
    "lower right": 4,
    "lower-right": 4,
    "lower_right": 4,
}


_POLAR_THETA0_ALIASES: dict[str, float] = {
    "e": 0.0,
    "ne": 45.0,
    "n": 90.0,
    "nw": 135.0,
    "w": 180.0,
    "sw": 225.0,
    "s": 270.0,
    "se": 315.0,
}


def _parse_taylor_quadrant(val: object) -> int:
    if isinstance(val, bool):
        raise TypeError("Taylor quadrant must be int (1..4) or str, not bool")
    if isinstance(val, (int, np.integer)):
        q = int(val)
        if 1 <= q <= 4:
            return q
        raise ValueError(f"Taylor diagram quadrant must be in 1..=4, got {q}")
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _TAYLOR_QUADRANT_ALIASES:
            return _TAYLOR_QUADRANT_ALIASES[key]
        raise ValueError(f"Unknown Taylor diagram quadrant alias: {val!r}")
    raise TypeError(f"Taylor quadrant must be int or str, got {type(val).__name__}")


def _parse_polar_theta0(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in _POLAR_THETA0_ALIASES:
            return _POLAR_THETA0_ALIASES[key]
    return float(val)


def _parse_polar_thetadir(val: Any) -> float:
    if isinstance(val, str):
        key = val.strip().lower()
        if key in ("cw", "clockwise", "-1"):
            return -1.0
        if key in ("ccw", "counterclockwise", "counter-clockwise", "+1", "1"):
            return 1.0
        raise ValueError(f"Unknown polar thetadir: {val!r}")
    return float(val)


def _parse_polar_rscale(val: object) -> bool:
    if isinstance(val, str):
        key = val.strip().lower()
        if key == "log":
            return True
        if key in ("linear", "lin"):
            return False
        raise ValueError(f"Unknown polar rscale: {val!r}")
    return bool(val)


def _coerce_f64_pair(val: object, name: str) -> tuple[float, float]:
    if (
        isinstance(val, (Sequence, np.ndarray))
        and not isinstance(val, (str, bytes))
        and len(val) == 2
    ):
        return (float(val[0]), float(val[1]))
    raise ValueError(f"{name} must be a 2-element sequence, got {val!r}")
