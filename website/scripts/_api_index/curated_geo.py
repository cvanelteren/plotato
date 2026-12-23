"""Curated runnable examples: geographic plotting and broken axes."""

from __future__ import annotations

from typing import Any

CURATED_GEO: dict[str, dict[str, Any]] = {
    "ax.choropleth": {
        "notes": "Renders geographic choropleths natively in pure Rust with zero Cartopy, GEOS, or PROJ dependencies. Pass a mapping or sequence with country=True to color all 177 bundled Natural Earth 110m countries (matching ISO-A3, ISO-A2, canonical names, and aliases such as 'UK', 'USA', and 'Holland'). Pass a GeoJSON string or mapping with a property key to parse and color GeoJSON FeatureCollections, Polygons, and MultiPolygons directly in Rust with automatic antimeridian ring splitting. Cross-language equivalents: Rust AxesHandle::choropleth_countries / AxesHandle::choropleth_geojson, Julia choropleth! / choropleth_geojson!, C99 plotato_add_country_choropleth / plotato_add_geojson_choropleth.",
        "param_docs": {
            "geometries": "Country dict or sequence (when country=True), GeoJSON string or dict, GeoDataFrame, or list of polygon rings.",
            "values": "Numeric scalar values per feature, or a GeoJSON property key string when geometries is GeoJSON.",
            "country": "Match inputs against the 177 bundled Natural Earth 110m countries when True.",
            "cmap": "Colormap name or Colormap instance (default 'Viridis').",
            "missing_color": "Fill color for unmatched countries or NaN values (defaults to a theme-aware neutral fill).",
            "missing_kw": "Optional style overrides for missing or NaN features.",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.2)
ax.basemap("minimal")
m = ax.choropleth(
    {"USA": 82.0, "FRA": 79.0, "DEU": 88.0, "JPN": 91.0, "BRA": 58.0, "AUS": 84.0},
    country=True,
    cmap="Viridis",
)
ax.colorbar(m, loc="b", label="Index score")
ax.format(title="Pure-Rust 177-country choropleth")
fig.save("choropleth.svg")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.geo_raster": {
        "notes": "Reprojects and renders 2D scalar or 3D RGB/RGBA geospatial rasters across all 51 built-in projections using native pure-Rust inverse-projection scanlines. Accepts 2D/3D NumPy arrays (with extent or 1D lon/lat), xarray.DataArray (auto-detecting coordinates, rioxarray or CF spatial_ref/grid_mapping CRS, and nodata with zero mandatory rioxarray/rasterio dependency), or a GeoTIFF path (.tif/.tiff with pure-Python TIFF/GeoTIFF tag fallback). Outside-projection, outside-limb, and nodata pixels composite 100% transparently across SVG, PDF, CPU PNG, and WGPU. Cross-language equivalents: Rust AxesHandle::geo_raster, Julia geo_raster!, C99 plotato_add_geo_raster.",
        "param_docs": {
            "data": "2D scalar array, 3D RGB/RGBA array, xarray.DataArray, or path to a GeoTIFF (.tif/.tiff) file.",
            "extent": "Geographic bounds (lon_min, lon_max, lat_min, lat_max); supports [-180, 180], [0, 360], and descending lat rows.",
            "lon": "Optional 1D longitude coordinate array used when extent is omitted.",
            "lat": "Optional 1D latitude coordinate array used when extent is omitted.",
            "cmap": "Colormap name or Colormap instance (default 'Viridis').",
            "interp": "Resampling kernel: 'bilinear' (default) or 'nearest'.",
            "nodata": "Sentinel nodata value masked to transparent alongside NaN/Inf.",
            "out_shape": "Output projected grid resolution (out_rows, out_cols) (default (256, 512)).",
        },
        "example": """import numpy as np
import plotato as plt

lat = np.linspace(89.0, -89.0, 90)
lon = np.linspace(-179.0, 179.0, 180)
LON, LAT = np.meshgrid(lon, lat)
field = np.cos(np.deg2rad(LAT)) * np.cos(np.deg2rad(LON))

fig, ax = plt.subplots(proj="robinson", refwidth=5.4)
m = ax.geo_raster(field, extent=(-180, 180, -90, 90), cmap="Viridis", interp="bilinear")
ax.colorbar(m, loc="b", label="Field")
ax.format(title="Pure-Rust inverse-projected geospatial raster")
fig.save("geo_raster.svg")""",
        "returns": "Mappable suitable for ax.colorbar(m) or fig.colorbar(m).",
    },
    "ax.geo_vector": {
        "notes": "Overlays geographic vector geometries (Polygons, MultiPolygons, LineStrings, MultiLineStrings, Points, and MultiPoints) cleanly across all 51 built-in projections with antimeridian seam handling. Accepts GeoJSON files/strings/dicts, binary ESRI Shapefiles (.shp + optional .dbf via pure-Python reader), GeoParquet (.parquet/.geoparquet via pyarrow + pure-Python WKB decoder), or any object implementing __geo_interface__ (including GeoDataFrame and shapely geometries). Pass column= for automatic choropleth coloring and colorbar support.",
        "param_docs": {
            "source": "Path (.geojson/.json/.shp/.parquet/.geoparquet), GeoJSON dict/string, or __geo_interface__ object.",
            "facecolor": "Fill color for polygons (or 'none' for outline-only).",
            "edgecolor": "Stroke color for polygon edges and lines.",
            "linewidth": "Stroke width in points (default 0.8).",
            "column": "Optional feature attribute key for continuous choropleth coloring.",
            "cmap": "Colormap used when column is specified (default 'Viridis').",
            "size": "Marker area in points^2 for Point/MultiPoint features.",
            "marker": "Marker shape for Point/MultiPoint features (default 'o').",
        },
        "example": """import plotato as plt

fc = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"score": 42.0},
            "geometry": {"type": "Polygon", "coordinates": [[[-10, 35], [20, 35], [20, 55], [-10, 55], [-10, 35]]]},
        },
        {
            "type": "Feature",
            "properties": {"score": 88.0},
            "geometry": {"type": "Polygon", "coordinates": [[[25, 35], [55, 35], [55, 55], [25, 55], [25, 35]]]},
        },
    ],
}
fig, ax = plt.subplots(proj="robinson", refwidth=5.4)
ax.basemap("minimal")
m = ax.geo_vector(fc, column="score", cmap="Plasma", colorbar=True)
ax.format(title="Geospatial vector choropleth overlay")
fig.save("geo_vector.svg")""",
        "returns": "Mappable when column is given, otherwise the Axes instance.",
    },
    "ax.basemap": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or common aliases to a geographic axes in one call. Coordinates land, ocean, coastlines, borders, lakes, rivers, graticules, canvas facecolor, and frame colors automatically. Cross-language equivalents: Rust AxesHandle::basemap / AxesHandle::basemap_named, Julia basemap!, C99 plotato_set_basemap.",
        "param_docs": {
            "preset": "Preset name or alias: 'physical' ('atlas', 'natural', 'terrain', 'earth'), 'dark' ('dark_matter', 'night'), 'minimal' ('positron', 'light', 'clean'), 'voyager' ('editorial', 'carto'), 'ocean' ('marine', 'nautical'), or 'blueprint' ('cyanotype', 'technical').",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("physical")
ax.format(title="Physical atlas basemap")
fig.save("basemap.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.great_circle": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) in pure Rust. Splits trans-Pacific paths cleanly across +/-180 deg with no horizontal wrap streak, places optional directional arrowheads and endpoint markers, and returns the exact haversine distance in kilometers. Cross-language equivalents: Rust AxesHandle::great_circle, Julia great_circle!, C99 plotato_add_great_circle.",
        "param_docs": {
            "lon0": "Origin longitude in degrees East.",
            "lat0": "Origin latitude in degrees North.",
            "lon1": "Destination longitude in degrees East.",
            "lat1": "Destination latitude in degrees North.",
            "n_points": "Number of spherical interpolation samples along the geodesic (default 128).",
            "n_arrows": "Number of directional arrowheads placed along the route (0 disables; default 1).",
            "endpoint_markers": "Draw circular markers at origin and destination when True (default True).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.2)
ax.basemap("dark")
km = ax.great_circle(139.69, 35.69, -122.42, 37.77, color="#e87d4b", linewidth=2.0, n_arrows=2, label="Tokyo -> SF")
ax.legend(loc="ll")
ax.format(title=f"Trans-Pacific geodesic ({km:.0f} km)")
fig.save("great_circle.svg")""",
        "returns": "Great-circle distance in kilometers (float).",
    },
    "ax.tissot": {
        "notes": "Draws Tissot's indicatrix spherical circles of true geodesic radius radius_km centered at each (lons[i], lats[i]) to visualize areal and angular map projection distortion. Splits circles that straddle the cut meridian and skips back-hemisphere points on orthographic globes. Cross-language equivalents: Rust AxesHandle::tissot, Julia tissot!, C99 plotato_add_tissot.",
        "param_docs": {
            "lons": "Sequence of center longitudes in degrees East.",
            "lats": "Sequence of center latitudes in degrees North matching lons.",
            "radius_km": "True spherical geodesic radius in kilometers (default 500.0).",
            "n_points": "Number of vertices sampled around each spherical circle (default 64).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("blueprint")
lons = [-120.0, 0.0, 120.0] * 3
lats = [-45.0] * 3 + [0.0] * 3 + [45.0] * 3
ax.tissot(lons, lats, radius_km=600.0, color="#e87d4b", alpha=0.38)
ax.format(title="Tissot indicatrices (600 km)")
fig.save("tissot.svg")""",
        "returns": "Number of projected polygon patches emitted (int).",
    },
    "ax.north_arrow": {
        "notes": "Adds a crisp two-tone cartographic compass North arrow and cardinal label inside a borderless 1:1 inset overlay so the arrow never warps under map projections. Automatically chooses high-contrast colors on light or dark basemaps when color is omitted. Cross-language equivalents: Rust AxesHandle::north_arrow, Julia north_arrow!, C99 plotato_add_north_arrow.",
        "param_docs": {
            "x": "Horizontal center in axes-fraction coordinates [0, 1] (default 0.92).",
            "y": "Vertical center in axes-fraction coordinates [0, 1] (default 0.86).",
            "size": "Overall compass size in axes-fraction units (default 0.11).",
            "label": "Cardinal label placed above the compass arrow (default 'N').",
            "color": "Primary filled half color (auto-contrasts with basemap when None).",
            "accent_color": "Secondary light/highlight half color (auto-contrasts when None).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("physical")
ax.north_arrow(x=0.92, y=0.86, size=0.11, label="N")
fig.save("north_arrow.svg")""",
        "returns": "The Axes instance (fluent chaining).",
    },
    "ax.geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored in axes-fraction coordinates. Computes a clean rounded distance step at the map's center latitude via haversine_km when length is omitted, adapts ink contrast to light or dark basemaps, and returns the chosen length in km or miles. Cross-language equivalents: Rust AxesHandle::geo_scalebar, Julia geo_scalebar!, C99 plotato_add_geo_scalebar.",
        "param_docs": {
            "x": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1] (default 0.06).",
            "y": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1] (default 0.06).",
            "length": "Explicit bar length in units, or None to auto-select a rounded cartographic step.",
            "units": "Distance unit: 'km' ('kilometers') or 'mi' ('miles'). Default is 'km'.",
            "segments": "Number of alternating dark and light segments along the bar (default 4).",
        },
        "example": """import plotato as plt

fig, ax = plt.subplots(proj="robin", refwidth=5.0)
ax.basemap("voyager")
chosen_km = ax.geo_scalebar(x=0.06, y=0.06, units="km", segments=4)
ax.format(title=f"Scalebar ({chosen_km:.0f} km)")
fig.save("geo_scalebar.svg")""",
        "returns": "Chosen scalebar length in the requested unit (float).",
    },
    "plt.haversine_km": {
        "notes": "Computes the spherical great-circle distance in kilometers between (lon0, lat0) and (lon1, lat1) using plotato-geo's mean Earth radius (6371.0088 km). Rust equivalent: plotato_geo::haversine_km.",
        "param_docs": {
            "lon0": "Origin longitude in degrees East.",
            "lat0": "Origin latitude in degrees North.",
            "lon1": "Destination longitude in degrees East.",
            "lat1": "Destination latitude in degrees North.",
        },
        "example": """import plotato as plt

km = plt.haversine_km(-74.006, 40.7128, 139.6917, 35.6895)
print(f"NYC to Tokyo: {km:.1f} km")""",
        "returns": "Great-circle distance in kilometers (float).",
    },
    "plt.builtin_countries": {
        "notes": "Returns metadata for all 177 bundled Natural Earth 110m countries embedded in plotato-geo (44 KiB compressed). Each tuple holds (iso_a3, iso_a2, name) for inspection or validation before calling ax.choropleth(..., country=True). Rust equivalent: plotato_geo::world_countries.",
        "example": """import plotato as plt

countries = plt.builtin_countries()
print(len(countries), countries[:3])""",
        "returns": "List of (iso_a3, iso_a2, name) string tuples for all 177 bundled countries.",
    },
    "plt.available_basemaps": {
        "notes": "Returns the canonical names of all 6 built-in cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') accepted by ax.basemap() and ax.format(basemap=...). Rust equivalent: BasemapPreset::all.",
        "example": """import plotato as plt

print(plt.available_basemaps())""",
        "returns": "List of canonical basemap preset names (list[str]).",
    },
    "AxesHandle::basemap": {
        "notes": "Applies a typed BasemapPreset (Physical, Dark, Minimal, Voyager, Ocean, or Blueprint) to this subplot, coordinating land, ocean, coastlines, borders, lakes, rivers, graticules, and frame colors. Cross-language equivalents: Python ax.basemap(), Julia basemap!, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "preset",
                "type": "BasemapPreset",
                "default": "",
                "desc": "One of Physical, Dark, Minimal, Voyager, Ocean, or Blueprint.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0)
        .geo(GeoProjection::Robinson)
        .basemap(BasemapPreset::Physical)
        .title("Physical basemap");
    fig.save("basemap.svg")
}""",
        "returns": "&mut Self for method chaining.",
    },
    "AxesHandle::basemap_named": {
        "notes": "Parses a case-insensitive basemap preset name or alias ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint', 'positron', 'dark_matter', 'cyanotype', and others) and applies it to this subplot. Cross-language equivalents: Python ax.basemap(), Julia basemap!, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "name",
                "type": "&str",
                "default": "",
                "desc": "Canonical preset name or cartographic alias.",
            },
        ],
        "example": """use plotato::{GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    fig.axes(0).geo(GeoProjection::Mollweide).basemap_named("voyager")?;
    fig.save("voyager.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::choropleth_countries": {
        "notes": "Draws a global country choropleth across all 177 bundled Natural Earth 110m countries using (country_code_or_name, value) pairs. Accepts ISO-A3, ISO-A2, canonical names, and common aliases with zero external GIS files. Cross-language equivalents: Python ax.choropleth(..., country=True), Julia choropleth!, C99 plotato_add_country_choropleth.",
        "params": [
            {
                "name": "country_values",
                "type": "&[(&str, f64)]",
                "default": "",
                "desc": "Slice of (country code or name, scalar value) pairs.",
            },
            {
                "name": "cfg",
                "type": "&ChoroplethConfig",
                "default": "",
                "desc": "Colormap, vmin/vmax, border styling, opacity, and missing-value fill config.",
            },
        ],
        "example": """use plotato::{BasemapPreset, ChoroplethConfig, GeoProjection, PlotatoError, Side, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Minimal);
    let (vmin, vmax) = ax.choropleth_countries(
        &[("USA", 42.0), ("FRA", 68.0), ("JPN", 91.0)],
        &ChoroplethConfig::default(),
    )?;
    ax.colorbar(Side::Bottom, "Viridis", vmin, vmax, Some("Index"));
    fig.save("choropleth.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::choropleth_geojson": {
        "notes": "Parses a GeoJSON document in pure Rust (FeatureCollection, Feature, Polygon, MultiPolygon, or GeometryCollection) and draws a choropleth keyed by value_property with antimeridian ring splitting. Cross-language equivalents: Python ax.choropleth(geojson, prop), Julia choropleth_geojson!, C99 plotato_add_geojson_choropleth.",
        "params": [
            {
                "name": "geojson",
                "type": "&str",
                "default": "",
                "desc": "UTF-8 GeoJSON document string.",
            },
            {
                "name": "value_property",
                "type": "&str",
                "default": "",
                "desc": "Feature property key holding numeric scalar values.",
            },
            {
                "name": "cfg",
                "type": "&ChoroplethConfig",
                "default": "",
                "desc": "Colormap, normalization, border, and missing-value config.",
            },
        ],
        "example": """use plotato::{ChoroplethConfig, GeoProjection, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let geojson = r#"{"type":"Feature","properties":{"v":50.0},"geometry":{"type":"Polygon","coordinates":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}"#;
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson);
    ax.choropleth_geojson(geojson, "v", &ChoroplethConfig::default())?;
    fig.save("geojson.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::geo_raster": {
        "notes": "Reprojects a 2D geographic scalar raster onto any of the 51 built-in projections via native pure-Rust inverse-projection scanlines with transparent outside-limb and nodata masking across SVG, PDF, CPU PNG, and WGPU. Cross-language equivalents: Python ax.geo_raster(), Julia geo_raster!, C99 plotato_add_geo_raster.",
        "params": [
            {
                "name": "values",
                "type": "impl AsRef<[f64]>",
                "default": "",
                "desc": "Row-major 2D scalar raster of length nrows * ncols.",
            },
            {
                "name": "nrows",
                "type": "usize",
                "default": "",
                "desc": "Source raster row count (latitude axis).",
            },
            {
                "name": "ncols",
                "type": "usize",
                "default": "",
                "desc": "Source raster column count (longitude axis).",
            },
            {
                "name": "extent",
                "type": "GeoRasterExtent",
                "default": "",
                "desc": "Geographic bounds (lon_min, lon_max, lat_min, lat_max).",
            },
            {
                "name": "cfg",
                "type": "&GeoRasterConfig",
                "default": "",
                "desc": "Colormap, vmin/vmax, resampling kernel, nodata, output resolution, and opacity.",
            },
        ],
        "example": """use plotato::{GeoProjection, GeoRasterConfig, GeoRasterExtent, PlotatoError, Side, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson);
    let data = vec![1.0, 2.0, 3.0, 4.0];
    let (vmin, vmax) = ax.geo_raster(&data, 2, 2, GeoRasterExtent::global(), &GeoRasterConfig::default())?;
    ax.colorbar(Side::Bottom, "Viridis", vmin, vmax, Some("Value"));
    fig.save("geo_raster.svg")
}""",
        "returns": "Result<(f64, f64), PlotatoError> with the normalized (vmin, vmax) bounds.",
    },
    "AxesHandle::great_circle": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) with optional directional arrows and endpoint markers. Returns the geodesic distance in kilometers. Cross-language equivalents: Python ax.great_circle(), Julia great_circle!, C99 plotato_add_great_circle.",
        "params": [
            {
                "name": "lon0",
                "type": "f64",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "f64",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "f64",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "f64",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "cfg",
                "type": "&GreatCircleConfig",
                "default": "",
                "desc": "Sampling count, stroke style, directional arrow count, endpoint markers, and label.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, GreatCircleConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Dark);
    let km = ax.great_circle(139.69, 35.69, -122.42, 37.77, &GreatCircleConfig::default())?;
    ax.title(&format!("Route: {km:.0} km"));
    fig.save("route.svg")
}""",
        "returns": "Result<f64, PlotatoError> containing the great-circle distance in kilometers.",
    },
    "AxesHandle::tissot": {
        "notes": "Draws Tissot's indicatrix spherical circles of true geodesic radius radius_km centered at each (lons[i], lats[i]). Automatically splits circles crossing the cut meridian and skips back-hemisphere circles on orthographic globes. Cross-language equivalents: Python ax.tissot(), Julia tissot!, C99 plotato_add_tissot.",
        "params": [
            {
                "name": "lons",
                "type": "&[f64]",
                "default": "",
                "desc": "Center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "&[f64]",
                "default": "",
                "desc": "Center latitudes in degrees North matching lons.",
            },
            {
                "name": "radius_km",
                "type": "f64",
                "default": "",
                "desc": "True geodesic radius in kilometers.",
            },
            {
                "name": "cfg",
                "type": "&TissotConfig",
                "default": "",
                "desc": "Vertex count, fill/edge colors, stroke width, alpha, and hatch pattern.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, PlotatoError, TissotConfig, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Mollweide).basemap(BasemapPreset::Blueprint);
    ax.tissot(&[-120.0, 0.0, 120.0], &[-30.0, 0.0, 45.0], 600.0, &TissotConfig::default())?;
    fig.save("tissot.svg")
}""",
        "returns": "Result<usize, PlotatoError> with the number of projected polygon patches emitted.",
    },
    "AxesHandle::north_arrow": {
        "notes": "Adds a two-tone cartographic compass North arrow inside a borderless 1:1 inset overlay that adapts contrast to light or dark basemaps. Cross-language equivalents: Python ax.north_arrow(), Julia north_arrow!, C99 plotato_add_north_arrow.",
        "params": [
            {
                "name": "cfg",
                "type": "&NorthArrowConfig",
                "default": "",
                "desc": "Axes-fraction center (x, y), size, cardinal label, colors, font size, and edgewidth.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, NorthArrowConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Physical);
    ax.north_arrow(&NorthArrowConfig::default())?;
    fig.save("north_arrow.svg")
}""",
        "returns": "Result<&mut Self, PlotatoError>.",
    },
    "AxesHandle::geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored in axes-fraction coordinates and returns the chosen length in cfg.unit (Km or Miles). Cross-language equivalents: Python ax.geo_scalebar(), Julia geo_scalebar!, C99 plotato_add_geo_scalebar.",
        "params": [
            {
                "name": "cfg",
                "type": "&GeoScalebarConfig",
                "default": "",
                "desc": "Anchor (x, y), width/height fractions, unit (Km/Miles), optional explicit length, segment count, and ref_lat.",
            },
        ],
        "example": """use plotato::{BasemapPreset, GeoProjection, GeoScalebarConfig, PlotatoError, subplots};

fn main() -> Result<(), PlotatoError> {
    let mut fig = subplots(1, 1);
    let mut ax = fig.axes(0);
    ax.geo(GeoProjection::Robinson).basemap(BasemapPreset::Voyager);
    let _km = ax.geo_scalebar(&GeoScalebarConfig::default())?;
    fig.save("scalebar.svg")
}""",
        "returns": "Result<f64, PlotatoError> containing the chosen scalebar length.",
    },
    "Plotato.basemap!": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or aliases to ax. Accepts String or Symbol. Cross-language equivalents: Python ax.basemap(), Rust AxesHandle::basemap, C99 plotato_set_basemap.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "preset",
                "type": "Union{AbstractString, Symbol}",
                "default": "",
                "desc": 'Basemap preset name or alias (such as :physical or "voyager").',
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :physical)
format!(ax; title="Physical basemap")
savefig(fig, "basemap.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.choropleth!": {
        "notes": "Draws a global country choropleth across all 177 bundled Natural Earth 110m countries using parallel (codes, values) vectors or a country dictionary (ISO-A3, ISO-A2, names, or aliases). Cross-language equivalents: Python ax.choropleth(..., country=True), Rust AxesHandle::choropleth_countries, C99 plotato_add_country_choropleth.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "codes",
                "type": "AbstractVector{<:AbstractString} | AbstractDict",
                "default": "",
                "desc": "Country codes/names vector paired with values, or a Dict mapping codes/names to values.",
            },
            {
                "name": "values",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Numeric values matching codes (omit when passing a Dict).",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill color for unmatched countries.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.6))
basemap!(ax, "minimal")
choropleth!(ax, Dict("USA" => 42.0, "FRA" => 68.0, "JPN" => 91.0); colormap="Viridis")
savefig(fig, "choropleth.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.choropleth_geojson!": {
        "notes": "Parses a GeoJSON document in pure Rust and draws a choropleth keyed by value_property. Cross-language equivalents: Python ax.choropleth(geojson, prop), Rust AxesHandle::choropleth_geojson, C99 plotato_add_geojson_choropleth.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "geojson",
                "type": "AbstractString",
                "default": "",
                "desc": "GeoJSON FeatureCollection, Feature, Polygon, or MultiPolygon string.",
            },
            {
                "name": "value_property",
                "type": "Union{AbstractString, Symbol}",
                "default": "",
                "desc": "Property name holding numeric scalar values.",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill color for features missing value_property.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
basemap!(ax, :voyager)
geojson = \"\"\"{"type":"Feature","properties":{"score":50},"geometry":{"type":"Polygon","coordinates":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}\"\"\"
choropleth_geojson!(ax, geojson, :score; colormap="Plasma")
savefig(fig, "geojson.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.geo_raster!": {
        "notes": "Reprojects a 2D geographic scalar matrix onto ax's map projection (all 51 projections) via native pure-Rust inverse-projection scanlines with transparent outside-limb and nodata masking. Cross-language equivalents: Python ax.geo_raster(), Rust AxesHandle::geo_raster, C99 plotato_add_geo_raster.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target geographic subplot handle.",
            },
            {
                "name": "data",
                "type": "AbstractMatrix{<:Real}",
                "default": "",
                "desc": "2D scalar raster matrix (row 1 = lat_max north-up).",
            },
            {
                "name": "extent",
                "type": "NTuple{4, Real}",
                "default": "(-180.0, 180.0, -90.0, 90.0)",
                "desc": "Geographic bounds (lon_min, lon_max, lat_min, lat_max).",
            },
            {
                "name": "colormap",
                "type": "Union{Nothing, AbstractString}",
                "default": '"Viridis"',
                "desc": "Colormap name.",
            },
            {
                "name": "vmin",
                "type": "Real",
                "default": "NaN",
                "desc": "Lower normalization bound (NaN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "Real",
                "default": "NaN",
                "desc": "Upper normalization bound (NaN auto-scales).",
            },
            {
                "name": "interp",
                "type": "AbstractString",
                "default": '"bilinear"',
                "desc": "Resampling kernel ('bilinear' or 'nearest').",
            },
            {
                "name": "nodata",
                "type": "Real",
                "default": "NaN",
                "desc": "Optional nodata sentinel value.",
            },
            {
                "name": "out_shape",
                "type": "NTuple{2, Integer}",
                "default": "(256, 512)",
                "desc": "Output projected raster dimensions (out_rows, out_cols).",
            },
            {
                "name": "alpha",
                "type": "Real",
                "default": "1.0",
                "desc": "Global opacity in [0, 1].",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
geo!(ax, "robinson")
grid = [cosd(lat) * cosd(lon) for lat in range(89, -89; length=36), lon in range(-179, 179; length=72)]
geo_raster!(ax, grid; extent=(-180.0, 180.0, -90.0, 90.0), colormap="Viridis")
series_colorbar!(ax; label="Field")
savefig(fig, "geo_raster.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.great_circle!": {
        "notes": "Draws an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) with optional directional arrowheads and legend label. Cross-language equivalents: Python ax.great_circle(), Rust AxesHandle::great_circle, C99 plotato_add_great_circle.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "lon0",
                "type": "Real",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "Real",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "Real",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "Real",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional stroke color.",
            },
            {
                "name": "linewidth",
                "type": "Real",
                "default": "1.8",
                "desc": "Stroke width in points.",
            },
            {
                "name": "n_arrows",
                "type": "Integer",
                "default": "1",
                "desc": "Number of directional arrowheads (0 disables).",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional legend label.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.6, 3.4))
basemap!(ax, :dark)
great_circle!(ax, 139.69, 35.69, -122.42, 37.77; color="#e87d4b", n_arrows=2, label="Tokyo -> SF")
savefig(fig, "great_circle.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.tissot!": {
        "notes": "Draws Tissot's indicatrix spherical circles of radius radius_km centered at each (lons[i], lats[i]). Cross-language equivalents: Python ax.tissot(), Rust AxesHandle::tissot, C99 plotato_add_tissot.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "lons",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "AbstractVector{<:Real}",
                "default": "",
                "desc": "Center latitudes in degrees North matching lons.",
            },
            {
                "name": "radius_km",
                "type": "Real",
                "default": "500.0",
                "desc": "True geodesic radius in kilometers.",
            },
            {
                "name": "color",
                "type": "Union{Nothing, AbstractString}",
                "default": "nothing",
                "desc": "Optional fill and edge color.",
            },
            {
                "name": "alpha",
                "type": "Real",
                "default": "0.35",
                "desc": "Fill opacity in [0, 1].",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.4, 3.4))
basemap!(ax, :blueprint)
tissot!(ax, [-120.0, 0.0, 120.0], [-30.0, 0.0, 45.0]; radius_km=600.0, color="#28b7b4", alpha=0.35)
savefig(fig, "tissot.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.north_arrow!": {
        "notes": "Adds a crisp two-tone cartographic compass North arrow overlay at axes-fraction coordinates (x, y). Cross-language equivalents: Python ax.north_arrow(), Rust AxesHandle::north_arrow, C99 plotato_add_north_arrow.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "Real",
                "default": "0.92",
                "desc": "Horizontal center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y",
                "type": "Real",
                "default": "0.86",
                "desc": "Vertical center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "size",
                "type": "Real",
                "default": "0.10",
                "desc": "Overall compass size in axes-fraction units.",
            },
            {
                "name": "label",
                "type": "Union{Nothing, AbstractString}",
                "default": '"N"',
                "desc": "Cardinal label above the compass arrow.",
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :physical)
north_arrow!(ax; x=0.92, y=0.86, size=0.10, label="N")
savefig(fig, "north_arrow.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "Plotato.geo_scalebar!": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar anchored at axes-fraction coordinates (x, y). Pass length_km <= 0.0 to auto-select a rounded distance step. Cross-language equivalents: Python ax.geo_scalebar(), Rust AxesHandle::geo_scalebar, C99 plotato_add_geo_scalebar.",
        "params": [
            {
                "name": "ax",
                "type": "Axes",
                "default": "",
                "desc": "Target subplot handle.",
            },
            {
                "name": "x",
                "type": "Real",
                "default": "0.08",
                "desc": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y",
                "type": "Real",
                "default": "0.08",
                "desc": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "length_km",
                "type": "Real",
                "default": "0.0",
                "desc": "Explicit bar length in kilometers (<= 0.0 auto-selects a clean step).",
            },
            {
                "name": "units",
                "type": "Union{AbstractString, Symbol}",
                "default": '"km"',
                "desc": 'Display unit: "km" or "mi".',
            },
        ],
        "example": """using Plotato

fig, ax = subplots(1, 1; figsize=(5.2, 3.4))
basemap!(ax, :voyager)
geo_scalebar!(ax; x=0.08, y=0.08, length_km=0.0, units="km")
savefig(fig, "geo_scalebar.svg")""",
        "returns": "Axes handle ax for chaining.",
    },
    "plotato_set_basemap": {
        "notes": "Applies one of 6 curated cartographic basemap presets ('physical', 'dark', 'minimal', 'voyager', 'ocean', 'blueprint') or aliases to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.basemap(), Rust AxesHandle::basemap, Julia basemap!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "preset",
                "type": "const char *",
                "default": "",
                "desc": "NUL-terminated preset name or alias.",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "physical");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_country_choropleth": {
        "notes": "Adds a global country choropleth over all 177 bundled Natural Earth 110m countries to subplot ax_idx. Pass NAN for vmin/vmax to auto-scale from finite values. Cross-language equivalents: Python ax.choropleth(..., country=True), Rust AxesHandle::choropleth_countries, Julia choropleth!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "codes",
                "type": "const char *const *",
                "default": "",
                "desc": "Array of n ISO-A3, ISO-A2, canonical country name, or alias strings.",
            },
            {
                "name": "values",
                "type": "const double *",
                "default": "",
                "desc": "Array of n numeric values matching codes.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of country entries.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL or empty defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill color for unmatched countries (NULL for theme default).",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
const char *codes[3] = {"USA", "FRA", "JPN"};
const double vals[3] = {42.0, 68.0, 91.0};
plotato_add_country_choropleth(fig, 0, codes, vals, 3, "Viridis", NAN, NAN, NULL);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geojson_choropleth": {
        "notes": "Parses a UTF-8 GeoJSON document in pure Rust and adds a choropleth keyed by value_property to subplot ax_idx. Cross-language equivalents: Python ax.choropleth(geojson, prop), Rust AxesHandle::choropleth_geojson, Julia choropleth_geojson!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "geojson",
                "type": "const char *",
                "default": "",
                "desc": "NUL-terminated UTF-8 GeoJSON string.",
            },
            {
                "name": "value_property",
                "type": "const char *",
                "default": "",
                "desc": "Feature property name containing numeric values.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL or empty defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "missing_color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill color for features missing value_property.",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

const char *gj = "{\\"type\\":\\"Feature\\",\\"properties\\":{\\"v\\":50},\\"geometry\\":{\\"type\\":\\"Polygon\\",\\"coordinates\\":[[[-10,35],[20,35],[20,55],[-10,55],[-10,35]]]}}";
PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_add_geojson_choropleth(fig, 0, gj, "v", "Plasma", NAN, NAN, NULL);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geo_raster": {
        "notes": "Reprojects a 2D geographic scalar raster onto subplot ax_idx's map projection (all 51 projections) via inverse-projection scanlines with transparent outside-limb and nodata masking. Cross-language equivalents: Python ax.geo_raster(), Rust AxesHandle::geo_raster, Julia geo_raster!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "values",
                "type": "const double *",
                "default": "",
                "desc": "Row-major 2D scalar raster of length nrows * ncols.",
            },
            {
                "name": "nrows",
                "type": "size_t",
                "default": "",
                "desc": "Source raster row count.",
            },
            {
                "name": "ncols",
                "type": "size_t",
                "default": "",
                "desc": "Source raster column count.",
            },
            {
                "name": "lon_min",
                "type": "double",
                "default": "-180.0",
                "desc": "Minimum source longitude in degrees.",
            },
            {
                "name": "lon_max",
                "type": "double",
                "default": "180.0",
                "desc": "Maximum source longitude in degrees.",
            },
            {
                "name": "lat_min",
                "type": "double",
                "default": "-90.0",
                "desc": "Minimum source latitude in degrees.",
            },
            {
                "name": "lat_max",
                "type": "double",
                "default": "90.0",
                "desc": "Maximum source latitude in degrees.",
            },
            {
                "name": "colormap",
                "type": "const char *",
                "default": "NULL",
                "desc": "Colormap name (NULL defaults to 'Viridis').",
            },
            {
                "name": "vmin",
                "type": "double",
                "default": "NAN",
                "desc": "Lower normalization bound (NAN auto-scales).",
            },
            {
                "name": "vmax",
                "type": "double",
                "default": "NAN",
                "desc": "Upper normalization bound (NAN auto-scales).",
            },
            {
                "name": "interp",
                "type": "const char *",
                "default": '"bilinear"',
                "desc": "Resampling kernel ('bilinear' or 'nearest').",
            },
            {
                "name": "nodata",
                "type": "double",
                "default": "NAN",
                "desc": "Optional sentinel nodata value (NAN disables).",
            },
            {
                "name": "out_rows",
                "type": "size_t",
                "default": "256",
                "desc": "Output projected raster height (0 defaults to 256).",
            },
            {
                "name": "out_cols",
                "type": "size_t",
                "default": "512",
                "desc": "Output projected raster width (0 defaults to 512).",
            },
            {
                "name": "alpha",
                "type": "double",
                "default": "1.0",
                "desc": "Global opacity in [0, 1].",
            },
        ],
        "example": """#include <math.h>
#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_axes_geo(fig, 0, "robinson", NAN, NAN);
const double vals[4] = {1.0, 2.0, 3.0, 4.0};
plotato_add_geo_raster(fig, 0, vals, 2, 2, -180.0, 180.0, -90.0, 90.0, "Viridis", NAN, NAN, "bilinear", NAN, 128, 256, 1.0);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_great_circle": {
        "notes": "Adds an antimeridian-safe spherical great-circle geodesic between (lon0, lat0) and (lon1, lat1) to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.great_circle(), Rust AxesHandle::great_circle, Julia great_circle!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "lon0",
                "type": "double",
                "default": "",
                "desc": "Origin longitude in degrees East.",
            },
            {
                "name": "lat0",
                "type": "double",
                "default": "",
                "desc": "Origin latitude in degrees North.",
            },
            {
                "name": "lon1",
                "type": "double",
                "default": "",
                "desc": "Destination longitude in degrees East.",
            },
            {
                "name": "lat1",
                "type": "double",
                "default": "",
                "desc": "Destination latitude in degrees North.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional CSS/hex stroke color (NULL for theme cycle).",
            },
            {
                "name": "linewidth",
                "type": "double",
                "default": "1.8",
                "desc": "Stroke width in points (<= 0.0 uses default 1.8).",
            },
            {
                "name": "n_arrows",
                "type": "size_t",
                "default": "1",
                "desc": "Number of directional arrowheads along the route.",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional legend label (or NULL).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "dark");
plotato_add_great_circle(fig, 0, 139.69, 35.69, -122.42, 37.77, "#e87d4b", 1.8, 2, "Tokyo -> SF");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_tissot": {
        "notes": "Adds Tissot's indicatrix spherical circles of radius radius_km centered at (lons[i], lats[i]) to subplot ax_idx via the C99 ABI. Cross-language equivalents: Python ax.tissot(), Rust AxesHandle::tissot, Julia tissot!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "lons",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n center longitudes in degrees East.",
            },
            {
                "name": "lats",
                "type": "const double *",
                "default": "",
                "desc": "Pointer to n center latitudes in degrees North.",
            },
            {
                "name": "n",
                "type": "size_t",
                "default": "",
                "desc": "Number of indicatrix centers.",
            },
            {
                "name": "radius_km",
                "type": "double",
                "default": "500.0",
                "desc": "True spherical geodesic radius in kilometers.",
            },
            {
                "name": "color",
                "type": "const char *",
                "default": "NULL",
                "desc": "Optional fill/edge color (NULL for theme cycle).",
            },
            {
                "name": "alpha",
                "type": "double",
                "default": "0.38",
                "desc": "Fill opacity in [0, 1] (NaN or < 0 uses default).",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
const double lons[3] = {-120.0, 0.0, 120.0};
const double lats[3] = {-30.0, 0.0, 45.0};
plotato_set_basemap(fig, 0, "blueprint");
plotato_add_tissot(fig, 0, lons, lats, 3, 600.0, "#28b7b4", 0.35);
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_north_arrow": {
        "notes": "Adds a two-tone cartographic compass North arrow overlay at axes-fraction coordinates (x_frac, y_frac) on subplot ax_idx. Cross-language equivalents: Python ax.north_arrow(), Rust AxesHandle::north_arrow, Julia north_arrow!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x_frac",
                "type": "double",
                "default": "0.92",
                "desc": "Horizontal center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y_frac",
                "type": "double",
                "default": "0.86",
                "desc": "Vertical center in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "size_frac",
                "type": "double",
                "default": "0.11",
                "desc": "Overall compass size in axes-fraction units (0.0 uses default).",
            },
            {
                "name": "label",
                "type": "const char *",
                "default": '"N"',
                "desc": "Optional cardinal label string (NULL keeps 'N').",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "physical");
plotato_add_north_arrow(fig, 0, 0.92, 0.86, 0.10, "N");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "plotato_add_geo_scalebar": {
        "notes": "Adds a latitude-aware alternating cartographic geodesic scalebar overlay anchored at axes-fraction coordinates (x_frac, y_frac) on subplot ax_idx. Pass length_km <= 0.0 or NAN to auto-select a rounded cartographic step. Cross-language equivalents: Python ax.geo_scalebar(), Rust AxesHandle::geo_scalebar, Julia geo_scalebar!.",
        "params": [
            {
                "name": "fig",
                "type": "PlotatoFigure *",
                "default": "",
                "desc": "Figure handle created by plotato_figure_new().",
            },
            {
                "name": "ax_idx",
                "type": "uint32_t",
                "default": "",
                "desc": "Zero-based subplot index.",
            },
            {
                "name": "x_frac",
                "type": "double",
                "default": "0.06",
                "desc": "Bottom-left horizontal anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "y_frac",
                "type": "double",
                "default": "0.06",
                "desc": "Bottom-left vertical anchor in axes-fraction coordinates [0, 1].",
            },
            {
                "name": "length_km",
                "type": "double",
                "default": "0.0",
                "desc": "Explicit bar length in kilometers (<= 0.0 or NAN auto-selects).",
            },
            {
                "name": "units",
                "type": "const char *",
                "default": '"km"',
                "desc": "Display unit: 'km'/'kilometers' or 'mi'/'miles' (NULL defaults to 'km').",
            },
        ],
        "example": """#include "plotato.h"

PlotatoFigure *fig = plotato_figure_new(1, 1, 5.4, 3.4, 150.0);
plotato_set_basemap(fig, 0, "voyager");
plotato_add_geo_scalebar(fig, 0, 0.08, 0.08, 0.0, "km");
PlotatoBuffer svg = plotato_render_svg(fig);
plotato_free_buffer(svg);
plotato_figure_free(fig);""",
        "returns": "int32_t status code (0 on success, non-zero on error).",
    },
    "ax.broken_axis": {
        "notes": "Converts an empty Cartesian subplot slot into an embedded BrokenAxes without disturbing sibling subplots, parent grid ratios, or figure guides. Pass dimensionless slot fractions (e.g. wspace=0.06) or percentages (e.g. '6%') for the break gap.",
        "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(figsize=(7.2, 3.4))
bax = ax.broken_axis(xlims=[(0, 10), (90, 100)], wspace=0.06)
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Embedded broken X-axis")
bax.legend(loc="ul")
fig.save("broken_axis.svg")""",
        "returns": "BrokenAxes wrapper owning the slot-local broken sub-axes.",
    },
    "ax.broken_axes": {
        "notes": "Alias for ax.broken_axis(). Embeds a slot-local broken or split-scale axes grid inside an empty Cartesian subplot.",
        "example": """import numpy as np
import plotato as plt

fig, ax = plt.subplots(figsize=(7.2, 3.4))
bax = ax.broken_axes(xlims=[(0, 10), (90, 100)], wspace=0.06)
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Embedded broken X-axis")
bax.legend(loc="ul")
fig.save("broken_axes.svg")""",
        "returns": "BrokenAxes wrapper owning the slot-local broken sub-axes.",
    },
    "plt.broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
    },
    "plotato.sci_proj.broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
    },
    "broken_axes": {
        "notes": "Creates a standalone figure with broken or split-scale X and/or Y segments, automatic boundary interpolation, diagonal break slashes, and deduplicated legends.",
        "example": """import numpy as np
import plotato as plt

bax = plt.broken_axes(xlims=[(0, 10), (90, 100)], figsize=(7.6, 3.4))
x = np.array([0.0, 4.0, 10.0, 90.0, 96.0, 100.0])
y = np.array([0.5, 2.2, 1.4, 3.8, 5.1, 4.4])
bax.plot(x, y, marker="o", label="Signal")
bax.format(xlabel="Time ($t$)", ylabel="Response ($y$)", title="Broken X-axis")
bax.legend(loc="ul")
bax.save("broken_axes.svg")""",
        "returns": "BrokenAxes figure-level wrapper.",
    },
}
