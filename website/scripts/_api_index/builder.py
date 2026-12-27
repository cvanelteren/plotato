"""Projection catalogue, curated-field preservation, payload assembly, and `--check` drift verification."""

from __future__ import annotations

import inspect
import json
import re
import sys
from pathlib import Path
from typing import Any

from .config import (
    COMMON_PARAM_DOCS,
    EXPLORER_ASTRO,
    OUT_JSON,
    SCI_SUBMODULES,
    Axes,
    Figure,
    plt,
)
from .curated import CURATED_EXAMPLES
from .extractors import (
    RST_DOUBLE_BACKTICK_RE,
    SPHINX_ROLE_RE,
    clean_rst_inline,
    clean_summary,
    extract_c_abi,
    extract_julia_api,
    extract_python_api,
    extract_r_api,
    extract_rust_api,
    is_autogen_stub_example,
)


def extract_projections() -> list[dict[str, Any]]:
    """Curated projection & WCS entries so every map/astro node has its own detail page."""
    specs = [
        {
            "slug": "proj-robin",
            "symbol": 'proj="robin"',
            "name": "proj_robin",
            "signature": 'plt.subplots(proj="robin", proj_kw={"lon_0": 0.0})',
            "desc": "Pure-Rust Robinson pseudocylindrical world map projection with bundled Natural Earth coastlines.",
            "full_desc": "Creates a global Robinson map projection inside plotato-geo without Cartopy, GEOS, or PROJ. Supports filled contours, coastlines, country borders, land/ocean fills, and labeled lat/lon graticules.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"robin"',
                    "desc": "Selects the Robinson world projection.",
                },
                {
                    "name": "lon_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees (via proj_kw).",
                },
                {
                    "name": "coast",
                    "type": "bool",
                    "default": "False",
                    "desc": "Draw Natural Earth coastlines (via ax.format).",
                },
                {
                    "name": "borders",
                    "type": "bool",
                    "default": "False",
                    "desc": "Draw country borders (via ax.format).",
                },
                {
                    "name": "lonlines / latlines",
                    "type": "float",
                    "default": "60 / 30",
                    "desc": "Graticule meridian and parallel spacing in degrees.",
                },
            ],
            "returns": "(fig, ax) with a GeoAxes backed by plotato-geo.",
            "example": """import numpy as np
import plotato as plt

lon = np.linspace(-180, 180, 120)
lat = np.linspace(-90, 90, 60)
LON, LAT = np.meshgrid(lon, lat)
Z = np.cos(np.deg2rad(LAT) * 2) * np.sin(np.deg2rad(LON) * 2)

fig, ax = plt.subplots(proj="robin", refwidth=4.6)
m = ax.contourf(lon, lat, Z, levels=11, cmap="IceFire")
ax.colorbar(m, loc="b", label="anomaly")
ax.format(coast=True, borders=True, lonlines=60, latlines=30, labels=True)
fig.save("robinson.png")""",
        },
        {
            "slug": "proj-ortho",
            "symbol": 'proj="ortho"',
            "name": "proj_ortho",
            "signature": 'plt.subplots(proj="ortho", proj_kw={"lon_0": 10.0, "lat_0": 45.0})',
            "desc": "Pure-Rust orthographic hemisphere globe projection with automatic horizon clipping.",
            "full_desc": "Renders Earth as viewed from space with native horizon clipping of continents, coastlines, and data polygons inside plotato-geo.",
            "icon": "/generated/plot_types/proj_ortho.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"ortho"',
                    "desc": "Selects the orthographic globe projection.",
                },
                {
                    "name": "lon_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center longitude facing the viewer in degrees.",
                },
                {
                    "name": "lat_0",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center latitude facing the viewer in degrees.",
                },
                {
                    "name": "land / ocean",
                    "type": "bool",
                    "default": "False",
                    "desc": "Fill Natural Earth land and ocean polygons via ax.format().",
                },
            ],
            "returns": "(fig, ax) with an orthographic GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="ortho", proj_kw={"lon_0": 10, "lat_0": 45}, refwidth=3.6)
ax.format(coast=True, land=True, ocean=True, grid=True, title="Europe & Africa")
fig.save("globe.svg")""",
        },
        {
            "slug": "proj-polar",
            "symbol": 'proj="polar"',
            "name": "polar",
            "signature": 'plt.subplots(proj="polar")',
            "desc": "Polar (theta, r) coordinate axes with configurable angular zero location and direction.",
            "full_desc": "Plots curves, scatter points, bars, and filled sectors in polar coordinates (radians, radius) with native circular gridlines and degree labels.",
            "icon": "/generated/plot_types/polar.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"polar"',
                    "desc": "Creates a polar axes.",
                },
                {
                    "name": "theta0",
                    "type": "str",
                    "default": '"E"',
                    "desc": "Direction of 0 degrees ('E', 'N', 'W', 'S') via ax.format().",
                },
                {
                    "name": "thetadir",
                    "type": "int",
                    "default": "1",
                    "desc": "1 for counter-clockwise, -1 for clockwise angles.",
                },
                {
                    "name": "rlim",
                    "type": "tuple",
                    "default": "auto",
                    "desc": "Radial axis limits (rmin, rmax).",
                },
            ],
            "returns": "(fig, ax) with a PolarAxes.",
            "example": """import numpy as np
import plotato as plt

theta = np.linspace(0, 2 * np.pi, 240)
r = 1.0 + 0.45 * np.cos(3 * theta)

fig, ax = plt.subplots(proj="polar", refwidth=3.4)
ax.plot(theta, r, color="#e87d4b", lw=2.0)
ax.format(title="Polar curve")
fig.save("polar.svg")""",
        },
        {
            "slug": "proj-taylor",
            "symbol": 'proj="taylor"',
            "name": "taylor",
            "signature": 'plt.subplots(proj="taylor")',
            "desc": "Taylor diagram axes comparing model standard deviation, correlation, and centered RMS error.",
            "full_desc": "Built-in scientific Taylor diagram displaying standard deviation radially, Pearson correlation azimuthally, and centered RMS contours around a reference observation.",
            "icon": "/generated/plot_types/taylor.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"taylor"',
                    "desc": "Creates a Taylor diagram quadrant or hemisphere.",
                },
                {
                    "name": "ref_std",
                    "type": "float",
                    "default": "1.0",
                    "desc": "Reference observation standard deviation.",
                },
                {
                    "name": "rlim",
                    "type": "tuple",
                    "default": "auto",
                    "desc": "Maximum standard deviation radius.",
                },
            ],
            "returns": "(fig, ax) with a TaylorAxes.",
            "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(proj="taylor", refwidth=3.6)
stds = [0.95, 1.15, 0.82]
corrs = [0.94, 0.86, 0.78]
ax.scatter(np.arccos(corrs), stds, s=48, color=["#ebb04d", "#28b7b4", "#d95840"])
ax.format(title="Model skill (Taylor)")
fig.save("taylor.svg")""",
        },
        {
            "slug": "proj-wcs",
            "symbol": "projection=wcs",
            "name": "wcs",
            "signature": "plt.subplots(projection=wcs, slices=None)",
            "desc": "Native Rust astronomy FITS WCS + SIP projection accepting astropy.wcs.WCS objects directly.",
            "full_desc": "Evaluates FITS WCS projections and SIP polynomial distortions natively in Rust to < 1e-6 deg agreement with Astropy wcslib. Draws curved sexagesimal RA/Dec graticules, Galactic/FK5/ICRS/Ecliptic overlays, synthesized radio beams (ax.add_beam), and angular scalebars (ax.add_scalebar).",
            "icon": "/generated/plot_types/wcs.svg",
            "params": [
                {
                    "name": "projection",
                    "type": "astropy.wcs.WCS",
                    "default": "",
                    "desc": "An Astropy WCS object (2D, or 3D/4D spectral cube with slices=).",
                },
                {
                    "name": "slices",
                    "type": "tuple",
                    "default": "None",
                    "desc": "Slice selector for 3D/4D FITS cubes, e.g. ('x', 'y', 10).",
                },
                {
                    "name": "ax.add_beam",
                    "type": "method",
                    "default": "",
                    "desc": "Draw a synthesized radio beam ellipse (accepts astropy.units.Quantity).",
                },
                {
                    "name": "ax.add_scalebar",
                    "type": "method",
                    "default": "",
                    "desc": "Draw an angular scalebar (accepts astropy.units.Quantity).",
                },
                {
                    "name": "ax.get_coords_overlay",
                    "type": "method",
                    "default": "",
                    "desc": "Overlay 'galactic', 'fk5', 'icrs', or 'ecliptic' coordinates.",
                },
            ],
            "returns": "(fig, ax) with a native Rust WCSAxes.",
            "example": """import numpy as np
from astropy.wcs import WCS
import astropy.units as u
import plotato as plt

wcs = WCS(naxis=2)
wcs.wcs.crpix = [64.0, 64.0]
wcs.wcs.cdelt = [-0.01, 0.01]
wcs.wcs.crval = [202.47, 47.20]
wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]

yy, xx = np.mgrid[:128, :128]
sky = np.exp(-((xx - 64) ** 2 + (yy - 64) ** 2) / (2 * 16.0 ** 2))

fig, ax = plt.subplots(projection=wcs, refwidth=3.6)
ax.imshow(sky, origin="lower", cmap="Magma")
ax.add_beam(major=12 * u.arcmin, minor=8 * u.arcmin, pa=32.0)
ax.add_scalebar(length=20 * u.arcmin, label="20'")
ax.format(title="Native Rust TAN WCS")
fig.save("wcs_sky.pdf")""",
        },
        {
            "slug": "proj-ternary",
            "symbol": "proj='ternary'",
            "name": "ternary",
            "signature": 'plt.subplots(proj="ternary", proj_kw={"scale": 1.0, "nticks": 5})',
            "full_signature": 'plt.subplots(proj="ternary", proj_kw={"scale": 1.0, "nticks": 5, "grid": True, "show_ticks": True, "tlabel": None, "llabel": None, "rlabel": None, "edgecolor": None, "gridcolor": None})',
            "desc": "Equilateral ternary simplex axes for barycentric (t, l, r) compositions with 3-way gridlines and ticks.",
            "full_desc": "Creates an equilateral ternary diagram axes for three-component barycentric coordinates (t, l, r). Plotato normalizes each triplet automatically and supports plot, scatter, fill, text, tricontour, and tricontourf directly in (t, l, r) coordinates. Set vertex labels with proj_kw or ax.set_tlabel(), ax.set_llabel(), and ax.set_rlabel().",
            "icon": "/generated/plot_types/ternary.svg",
            "params": [
                {
                    "name": "scale",
                    "type": "float",
                    "default": "1.0",
                    "desc": "Simplex sum for tick labels and coordinate scaling (e.g. 1.0 or 100.0).",
                },
                {
                    "name": "nticks",
                    "type": "int",
                    "default": "5",
                    "desc": "Number of divisions along each triangle edge (minimum 2).",
                },
                {
                    "name": "grid",
                    "type": "bool",
                    "default": "True",
                    "desc": "Draw dashed 3-way constant-component gridlines across the triangle.",
                },
                {
                    "name": "show_ticks",
                    "type": "bool",
                    "default": "True",
                    "desc": "Draw tick marks and numeric tick labels along all three edges.",
                },
                {
                    "name": "tlabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the top vertex (t = scale). Also settable via ax.set_tlabel().",
                },
                {
                    "name": "llabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the bottom-left vertex (l = scale). Also settable via ax.set_llabel().",
                },
                {
                    "name": "rlabel",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Label for the bottom-right vertex (r = scale). Also settable via ax.set_rlabel().",
                },
                {
                    "name": "edgecolor",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Color of the outer equilateral triangle border and edge tick marks.",
                },
                {
                    "name": "gridcolor",
                    "type": "str | None",
                    "default": "None",
                    "desc": "Color of the internal 3-way dashed gridlines.",
                },
            ],
            "returns": "(fig, ax) with a ternary-configured Axes.",
            "example": """import numpy as np
import plotato as plt

n = 20
pts = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
t, l, r = map(np.array, zip(*pts))
z = np.exp(-((t - 0.5) ** 2 + (l - 0.25) ** 2 + (r - 0.25) ** 2) / 0.08)

fig, ax = plt.subplots(
    proj="ternary",
    proj_kw={"scale": 100.0, "nticks": 5, "tlabel": "A", "llabel": "B", "rlabel": "C"},
    refwidth=3.4,
)
m = ax.tricontourf(t * 100, l * 100, r * 100, z, levels=9, cmap="Magma")
ax.scatter([50, 25, 30], [25, 55, 20], [25, 20, 50], s=36, color="#fff6e0", edgecolor="#1c1412")
ax.colorbar(m, loc="r", label="density")
ax.format(title="Ternary composition")
fig.save("ternary.svg")""",
        },
        {
            "slug": "proj-healpix",
            "symbol": 'proj="healpix"',
            "name": "healpix",
            "signature": 'plt.subplots(proj="healpix", proj_kw={"center_lon": 0.0})',
            "desc": "Pure-Rust HEALPix equal-area sphere projection (H=4, K=3) for all-sky maps and Earth grids.",
            "full_desc": "Projects longitude and latitude onto the equal-area HEALPix (H=4, K=3) layout with an equatorial cylindrical belt and four triangular polar facets per hemisphere.",
            "icon": "/generated/plot_types/healpix.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"healpix"',
                    "desc": "Selects the HEALPix equal-area projection (alias: 'hpx').",
                },
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees (via proj_kw).",
                },
            ],
            "returns": "(fig, ax) with a HEALPix GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="healpix", refwidth=4.6)
ax.basemap("minimal")
ax.format(title="HEALPix equal-area sphere")
fig.save("healpix.svg")""",
        },
        {
            "slug": "proj-spilhaus",
            "symbol": 'proj="spilhaus"',
            "name": "spilhaus",
            "signature": 'plt.subplots(proj="spilhaus")',
            "desc": "Spilhaus conformal square world-ocean projection showing all major oceans as one connected basin.",
            "full_desc": "Centers the world map on Antarctica (66.95 deg E, 49.56 deg S) inside a conformal Adams square so the Pacific, Atlantic, Indian, and Southern oceans appear unbroken.",
            "icon": "/generated/plot_types/spilhaus.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"spilhaus"',
                    "desc": "Selects the Spilhaus ocean-centered square projection.",
                },
            ],
            "returns": "(fig, ax) with a Spilhaus GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="spilhaus", refwidth=4.2)
ax.basemap("ocean")
ax.format(title="Spilhaus world ocean")
fig.save("spilhaus.svg")""",
        },
        {
            "slug": "proj-oblique_mercator",
            "symbol": 'proj="oblique_mercator"',
            "name": "oblique_mercator",
            "signature": 'plt.subplots(proj="oblique_mercator", proj_kw={"center_lon": -74.0, "center_lat": 40.7, "azimuth_deg": 45.0})',
            "desc": "Hotine Oblique Mercator conformal projection aligned to any tilted great-circle corridor.",
            "full_desc": "Projects regions stretched along an oblique great circle with minimal conformal distortion along the specified azimuth.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center longitude in degrees.",
                },
                {
                    "name": "center_lat",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Center latitude in degrees.",
                },
                {
                    "name": "azimuth_deg",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Azimuth east of north along the central great circle.",
                },
            ],
            "returns": "(fig, ax) with an Oblique Mercator GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(
    proj="oblique_mercator",
    proj_kw={"center_lon": -74.0, "center_lat": 40.7, "azimuth_deg": 45.0},
    refwidth=4.0,
)
ax.basemap("physical")
ax.format(title="Hotine Oblique Mercator")
fig.save("omerc.svg")""",
        },
        {
            "slug": "proj-natural_earth",
            "symbol": 'proj="natural_earth"',
            "name": "natural_earth",
            "signature": 'plt.subplots(proj="natural_earth", proj_kw={"center_lon": 0.0})',
            "desc": "Natural Earth I and II polynomial pseudocylindrical world projections with rounded poles.",
            "full_desc": "Balances area and shape distortion for thematic world maps. Aliases: 'ne1', 'natural_earth2', 'ne2'.",
            "icon": "/generated/plot_types/proj_robin.svg",
            "params": [
                {
                    "name": "proj",
                    "type": "str",
                    "default": '"natural_earth"',
                    "desc": "Selects Natural Earth I ('ne1') or Natural Earth II ('natural_earth2', 'ne2').",
                },
                {
                    "name": "center_lon",
                    "type": "float",
                    "default": "0.0",
                    "desc": "Central meridian longitude in degrees.",
                },
            ],
            "returns": "(fig, ax) with a Natural Earth GeoAxes.",
            "example": """import plotato as plt

fig, ax = plt.subplots(proj="natural_earth", refwidth=4.6)
ax.basemap("voyager")
ax.format(title="Natural Earth I")
fig.save("natural_earth.svg")""",
        },
    ]
    return [
        {
            "slug": s["slug"],
            "symbol": s["symbol"],
            "name": s["name"],
            "lang": "python",
            "section": "Projections & WCS",
            "group": "Geo & astronomy (WCS)",
            "kind": "projection",
            "signature": s["signature"],
            "full_signature": s.get("full_signature", s["signature"]),
            "desc": s["desc"],
            "full_desc": s["full_desc"],
            "params": s["params"],
            "returns": s["returns"],
            "example": s["example"],
            "icon": s["icon"],
        }
        for s in specs
    ]


def load_existing_entries(path: Path) -> dict[str, dict[str, Any]]:
    """Load existing curated entries from api_reference.json keyed by slug."""
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    by_slug: dict[str, dict[str, Any]] = {}
    py = raw.get("python", {})
    groups = [
        py.get("top_level", []),
        py.get("figure", []),
        py.get("axes", []),
        py.get("classes", []),
        raw.get("projections", []),
        raw.get("rust", []),
        raw.get("julia", []),
        raw.get("r", []),
        raw.get("c_abi", []),
    ]
    for entries in groups:
        if isinstance(entries, list):
            for entry in entries:
                slug = entry.get("slug")
                if isinstance(slug, str) and slug:
                    by_slug[slug] = entry
    return by_slug


def preserve_curated_fields(
    entries: list[dict[str, Any]],
    existing: dict[str, dict[str, Any]],
) -> None:
    """Preserve genuinely hand-curated fields without overwriting fresh source docs/examples."""
    boilerplate = "Passed directly to the underlying Plotato builder."
    for entry in entries:
        source_has_example = bool(entry.pop("_source_has_example", False))
        entry.pop("_source_has_full_desc", None)
        entry.pop("_source_has_returns", None)

        prev = existing.get(entry["slug"])
        if not prev:
            continue

        prev_params = prev.get("params") or []
        cur_params = entry.get("params") or []
        if not cur_params and prev_params:
            entry["params"] = prev_params
        elif cur_params and prev_params:
            prev_by_name = {
                p["name"]: p
                for p in prev_params
                if isinstance(p, dict) and p.get("name")
            }
            for param in cur_params:
                prev_p = prev_by_name.get(param["name"])
                if not prev_p:
                    continue
                if prev_p.get("type") and not param.get("type"):
                    param["type"] = prev_p["type"]
                prev_desc = prev_p.get("desc", "")
                raw_name = param["name"].lstrip("*")
                cur_desc = param.get("desc", "")
                if (
                    prev_desc
                    and prev_desc != boilerplate
                    and (
                        not cur_desc or cur_desc == COMMON_PARAM_DOCS.get(raw_name, "")
                    )
                ):
                    param["desc"] = prev_desc

        # Preserve ONLY genuinely hand-curated richer examples when source docstring lacks one.
        prev_example = prev.get("example", "")
        lang = entry.get("lang", "python")
        if (
            not source_has_example
            and prev_example
            and entry["symbol"] not in CURATED_EXAMPLES
            and not is_autogen_stub_example(prev_example, lang=lang)
            and is_autogen_stub_example(entry.get("example", ""), lang=lang)
        ):
            entry["example"] = prev_example

        prev_icon = prev.get("icon", "")
        if prev_icon and not entry.get("icon"):
            entry["icon"] = prev_icon

        prev_returns = prev.get("returns", "")
        if prev_returns and not entry.get("returns"):
            entry["returns"] = prev_returns

        prev_desc = prev.get("desc", "")
        if prev_desc and not entry.get("desc"):
            entry["desc"] = prev_desc

        prev_full_desc = prev.get("full_desc", "")
        if prev_full_desc and not entry.get("full_desc"):
            entry["full_desc"] = prev_full_desc


def sanitize_entries_rst(entries: list[dict[str, Any]]) -> None:
    """Ensure every entry's text fields have zero raw Sphinx roles or reST double-backticks."""
    for entry in entries:
        for field in ("desc", "full_desc", "returns", "notes", "yields"):
            val = entry.get(field)
            if isinstance(val, str) and val:
                cleaned = clean_rst_inline(val)
                if field == "desc":
                    cleaned = clean_summary(cleaned)
                entry[field] = cleaned
        for param in entry.get("params", []):
            if isinstance(param, dict):
                if isinstance(param.get("desc"), str):
                    param["desc"] = clean_rst_inline(param["desc"])
                if isinstance(param.get("type"), str):
                    param["type"] = clean_rst_inline(param["type"])
        for list_field in ("raises", "attributes", "see_also"):
            for item in entry.get(list_field, []):
                if isinstance(item, dict):
                    for key in ("name", "type", "desc"):
                        if isinstance(item.get(key), str) and item[key]:
                            item[key] = clean_rst_inline(item[key])


def generate_payload(existing: dict[str, dict[str, Any]]) -> dict[str, Any]:
    py = extract_python_api()
    projs = extract_projections()
    rs = extract_rust_api()
    jl = extract_julia_api()
    r_api = extract_r_api()
    c_abi = extract_c_abi()

    # Ensure slugs are strictly unique
    seen: set[str] = set()
    all_entries = (
        py["axes"]
        + py["figure"]
        + py["top_level"]
        + py.get("classes", [])
        + projs
        + rs
        + jl
        + r_api
        + c_abi
    )
    for e in all_entries:
        base = e["slug"]
        s = base
        idx = 2
        while s in seen:
            s = f"{base}-{idx}"
            idx += 1
        e["slug"] = s
        seen.add(s)

    preserve_curated_fields(all_entries, existing)
    sanitize_entries_rst(all_entries)

    return {
        "counts": {
            "python_top": len(py["top_level"]),
            "python_figure": len(py["figure"]),
            "python_axes": len(py["axes"]),
            "python_classes": len(py.get("classes", [])),
            "projections": len(projs),
            "python_total": len(py["top_level"])
            + len(py["figure"])
            + len(py["axes"])
            + len(py.get("classes", []))
            + len(projs),
            "rust": len(rs),
            "julia": len(jl),
            "r": len(r_api),
            "c_abi": len(c_abi),
            "all": len(all_entries),
        },
        "python": py,
        "projections": projs,
        "rust": rs,
        "julia": jl,
        "r": r_api,
        "c_abi": c_abi,
    }


def check_api_docs() -> int:
    """Verify api_reference.json covers every public Python API, has valid explorer slugs, and has no drift."""
    errors: list[str] = []
    if not OUT_JSON.exists():
        print(
            f"ERROR: {OUT_JSON} does not exist. Run generate_api_index.py first.",
            file=sys.stderr,
        )
        return 1

    on_disk = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    existing = load_existing_entries(OUT_JSON)
    expected = generate_payload(existing)

    # 1. Verify every public Python API symbol is documented on disk
    disk_py = on_disk.get("python", {})
    disk_ax_names = {e["name"] for e in disk_py.get("axes", [])}
    disk_fig_names = {e["name"] for e in disk_py.get("figure", [])}
    disk_top_symbols = {e["symbol"] for e in disk_py.get("top_level", [])}

    missing_ax = sorted(
        name
        for name, member in inspect.getmembers(Axes)
        if not name.startswith("_")
        and (isinstance(member, property) or callable(member))
        and name not in disk_ax_names
    )
    missing_fig = sorted(
        name
        for name, member in inspect.getmembers(Figure)
        if not name.startswith("_")
        and (isinstance(member, property) or callable(member))
        and name not in disk_fig_names
    )
    missing_top = sorted(
        f"plt.{name}"
        for name in getattr(plt, "__all__", [])
        if not name.startswith("_")
        and getattr(plt, name, None) is not None
        and f"plt.{name}" not in disk_top_symbols
    )
    missing_sub: list[str] = []
    for mod_name, mod_obj, _ in SCI_SUBMODULES:
        for name in sorted(getattr(mod_obj, "__all__", [])):
            if name.startswith("_") or getattr(mod_obj, name, None) is None:
                continue
            sym = f"plotato.{mod_name}.{name}"
            if sym not in disk_top_symbols:
                missing_sub.append(sym)

    if missing_ax:
        errors.append(
            f"Undocumented Axes members ({len(missing_ax)}): {', '.join(missing_ax[:20])}"
        )
    if missing_fig:
        errors.append(
            f"Undocumented Figure members ({len(missing_fig)}): {', '.join(missing_fig[:20])}"
        )
    if missing_top:
        errors.append(
            f"Undocumented plotato.__all__ symbols ({len(missing_top)}): {', '.join(missing_top[:20])}"
        )
    if missing_sub:
        errors.append(
            f"Undocumented scientific submodule symbols ({len(missing_sub)}): {', '.join(missing_sub[:20])}"
        )

    # 2. Verify every slug referenced in ApiNetworkExplorer.astro exists in api_reference.json
    disk_slugs = set(existing.keys())
    if EXPLORER_ASTRO.exists():
        explorer_src = EXPLORER_ASTRO.read_text(encoding="utf-8")
        explorer_slugs = sorted(set(re.findall(r'slug:\s*"([^"]+)"', explorer_src)))
        broken_slugs = [s for s in explorer_slugs if s not in disk_slugs]
        if broken_slugs:
            errors.append(
                f"Broken ApiNetworkExplorer.astro slugs ({len(broken_slugs)}): {', '.join(broken_slugs)}"
            )

    # 3. Verify api_reference.json is up to date (no stale drift)
    if on_disk != expected:
        expected_slugs = {
            e["slug"]
            for grp in (
                expected["python"]["axes"],
                expected["python"]["figure"],
                expected["python"]["top_level"],
                expected["python"].get("classes", []),
                expected["projections"],
                expected["rust"],
                expected["julia"],
                expected.get("r", []),
                expected["c_abi"],
            )
            for e in grp
        }
        added = sorted(expected_slugs - disk_slugs)
        removed = sorted(disk_slugs - expected_slugs)
        errors.append(
            f"api_reference.json is out of date with generate_api_index.py "
            f"(disk={on_disk.get('counts', {}).get('all')}, expected={expected['counts']['all']}, "
            f"+{len(added)} new, -{len(removed)} removed). Re-run website/scripts/generate_api_index.py."
        )

    # 4. Verify zero raw Sphinx/reST inline roles or double-backticks remain in api_reference.json
    rst_violations: list[str] = []
    disk_entries = (
        disk_py.get("axes", [])
        + disk_py.get("figure", [])
        + disk_py.get("top_level", [])
        + disk_py.get("classes", [])
        + on_disk.get("projections", [])
        + on_disk.get("rust", [])
        + on_disk.get("julia", [])
        + on_disk.get("r", [])
        + on_disk.get("c_abi", [])
    )
    for entry in disk_entries:
        slug = entry.get("slug", "<unknown>")
        for field in ("desc", "full_desc", "returns", "signature", "notes", "yields"):
            val = entry.get(field, "")
            if isinstance(val, str):
                m_role = SPHINX_ROLE_RE.search(val)
                if m_role:
                    rst_violations.append(f"{slug}.{field}: {m_role.group(0)}")
                m_dbl = RST_DOUBLE_BACKTICK_RE.search(val)
                if m_dbl:
                    rst_violations.append(f"{slug}.{field}: {m_dbl.group(0)}")
        for param in entry.get("params", []):
            pdesc = param.get("desc", "") if isinstance(param, dict) else ""
            if isinstance(pdesc, str):
                m_role = SPHINX_ROLE_RE.search(pdesc)
                if m_role:
                    rst_violations.append(
                        f"{slug}.params[{param.get('name')}]: {m_role.group(0)}"
                    )
                m_dbl = RST_DOUBLE_BACKTICK_RE.search(pdesc)
                if m_dbl:
                    rst_violations.append(
                        f"{slug}.params[{param.get('name')}]: {m_dbl.group(0)}"
                    )
    if rst_violations:
        errors.append(
            f"Raw Sphinx/reST markup found in api_reference.json ({len(rst_violations)}): "
            f"{', '.join(rst_violations[:10])}"
        )

    if errors:
        print("API docs check FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"API docs check PASSED: {on_disk['counts']['all']} total symbols "
        f"(Python {on_disk['counts']['python_total']}, Rust {on_disk['counts']['rust']}, "
        f"Julia {on_disk['counts']['julia']}, R {on_disk['counts'].get('r', 0)}, "
        f"C99 {on_disk['counts']['c_abi']}), "
        f"all public Python APIs & ApiNetworkExplorer slugs verified, 0 drift."
    )
    return 0
