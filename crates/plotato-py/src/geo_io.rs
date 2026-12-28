#[allow(unused_imports)]
use crate::{errors, figure, numpy_extract, parse};
#[allow(unused_imports)]
use numpy::{PyArray2, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
#[allow(unused_imports)]
use plotato_style::{
    ColorCycle, Colormap, CvdType, FontWeight, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset,
    check_palette_cvd, perceptual_delta_e, simulate_cvd_hex, simulate_cvd_rgb,
    simulate_cvd_rgb_f64, simulate_cvd_rgba_buffer, wcag_contrast_ratio,
    wcag_contrast_ratio_rgba_f64,
};
#[allow(unused_imports)]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[allow(unused_imports)]
use pyo3::types::{PyBytes, PyDict, PyList};

/// Return ``(iso_a3, iso_a2, name)`` tuples for all bundled Natural Earth 110m countries.
///
/// Returns
/// -------
/// list of (str, str, str)
///     Country ISO-A3, ISO-A2, and display name triples.
#[pyfunction]
pub(crate) fn builtin_countries() -> Vec<(String, String, String)> {
    plotato_geo::world_countries()
        .iter()
        .map(|c| (c.iso_a3.clone(), c.iso_a2.clone(), c.name.clone()))
        .collect()
}

/// Convert a TopoJSON document string into a GeoJSON ``FeatureCollection`` JSON string.
///
/// Parameters
/// ----------
/// topojson : str
///     UTF-8 TopoJSON payload.
/// object_name : str, optional
///     Specific named object inside ``objects`` to convert (defaults to first object).
///
/// Returns
/// -------
/// str
///     Converted GeoJSON string.
#[pyfunction]
#[pyo3(signature = (topojson, object_name = None))]
pub(crate) fn topojson_to_geojson(topojson: &str, object_name: Option<&str>) -> PyResult<String> {
    plotato_geo::topojson_to_geojson(topojson, object_name).map_err(PyValueError::new_err)
}

/// List the named geometry object keys present in a TopoJSON document.
///
/// Parameters
/// ----------
/// topojson : str
///     UTF-8 TopoJSON payload.
///
/// Returns
/// -------
/// list of str
///     Object names found under ``objects``.
#[pyfunction]
pub(crate) fn topojson_object_names(topojson: &str) -> PyResult<Vec<String>> {
    plotato_geo::topojson_object_names(topojson).map_err(PyValueError::new_err)
}

/// Decode a single Well-Known Binary (WKB/EWKB) geometry byte buffer into GeoJSON.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw WKB or EWKB geometry bytes.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON geometry object.
#[pyfunction]
pub(crate) fn parse_wkb_geojson(data: &[u8]) -> PyResult<String> {
    let val = plotato_geo::parse_wkb_to_geojson_value(data).map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Decode a sequence of WKB/EWKB geometry buffers into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// items : list of bytes
///     Sequence of raw WKB/EWKB buffers.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
pub(crate) fn parse_wkb_batch_geojson(items: Vec<Vec<u8>>) -> PyResult<String> {
    let slices: Vec<&[u8]> = items.iter().map(Vec::as_slice).collect();
    let val = plotato_geo::parse_wkb_batch_to_geojson_collection(&slices, None)
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Read an ESRI Shapefile (``.shp`` plus sibling ``.dbf``/``.prj``) into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// path : str
///     Filesystem path to the ``.shp`` file.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string reprojected to WGS84 when ``.prj`` is recognized.
#[pyfunction]
pub(crate) fn read_shapefile(py: Python<'_>, path: &str) -> PyResult<String> {
    let path_owned = path.to_string();
    let val = py
        .detach(|| plotato_geo::read_shapefile_file(std::path::Path::new(&path_owned)))
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Parse an in-memory ESRI Shapefile from raw ``.shp`` (and optional ``.dbf``/``.prj``) buffers.
///
/// Parameters
/// ----------
/// shp : bytes
///     Raw ``.shp`` geometry bytes.
/// dbf : bytes, optional
///     Optional ``.dbf`` attribute table bytes.
/// prj : str, optional
///     Optional WKT projection definition from ``.prj``.
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (shp, dbf = None, prj = None))]
pub(crate) fn read_shapefile_bytes(
    py: Python<'_>,
    shp: &[u8],
    dbf: Option<&[u8]>,
    prj: Option<&str>,
) -> PyResult<String> {
    let shp_owned = shp.to_vec();
    let dbf_owned = dbf.map(|b| b.to_vec());
    let prj_owned = prj.map(ToString::to_string);
    let val = py
        .detach(|| {
            plotato_geo::read_shapefile_bytes(
                &shp_owned,
                dbf_owned.as_deref(),
                prj_owned.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Read a vector layer from an OGC GeoPackage (``.gpkg``) file into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// path : str
///     Path to the ``.gpkg`` SQLite file.
/// layer : str, optional
///     Specific feature table name (defaults to the first vector layer).
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (path, layer = None))]
pub(crate) fn read_geopackage(py: Python<'_>, path: &str, layer: Option<&str>) -> PyResult<String> {
    let path_owned = path.to_string();
    let layer_owned = layer.map(ToString::to_string);
    let val = py
        .detach(|| {
            plotato_geo::read_geopackage_file(
                std::path::Path::new(&path_owned),
                layer_owned.as_deref(),
            )
        })
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// Parse a vector layer from in-memory OGC GeoPackage bytes into a GeoJSON ``FeatureCollection``.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw ``.gpkg`` file bytes.
/// layer : str, optional
///     Specific feature table name (defaults to the first vector layer).
///
/// Returns
/// -------
/// str
///     Serialized GeoJSON ``FeatureCollection`` string.
#[pyfunction]
#[pyo3(signature = (data, layer = None))]
pub(crate) fn read_geopackage_bytes(
    py: Python<'_>,
    data: &[u8],
    layer: Option<&str>,
) -> PyResult<String> {
    let data_owned = data.to_vec();
    let layer_owned = layer.map(ToString::to_string);
    let val = py
        .detach(|| plotato_geo::read_geopackage_bytes(&data_owned, layer_owned.as_deref()))
        .map_err(PyValueError::new_err)?;
    serde_json::to_string(&val).map_err(|e| PyRuntimeError::new_err(e.to_string()))
}

/// List all vector feature layer names contained in a GeoPackage (``.gpkg``) file.
///
/// Parameters
/// ----------
/// path : str
///     Path to the ``.gpkg`` file.
///
/// Returns
/// -------
/// list of str
///     Layer table names registered in ``gpkg_contents``.
#[pyfunction]
pub(crate) fn list_geopackage_layers(py: Python<'_>, path: &str) -> PyResult<Vec<String>> {
    let path_owned = path.to_string();
    py.detach(|| {
        let bytes = std::fs::read(std::path::Path::new(&path_owned))
            .map_err(|e| format!("failed to read GeoPackage '{path_owned}': {e}"))?;
        plotato_geo::list_geopackage_layers(&bytes)
    })
    .map_err(PyValueError::new_err)
}

/// List all vector feature layer names contained in an in-memory GeoPackage buffer.
///
/// Parameters
/// ----------
/// data : bytes
///     Raw ``.gpkg`` file bytes.
///
/// Returns
/// -------
/// list of str
///     Layer table names registered in ``gpkg_contents``.
#[pyfunction]
pub(crate) fn list_geopackage_layers_bytes(py: Python<'_>, data: &[u8]) -> PyResult<Vec<String>> {
    let data_owned = data.to_vec();
    py.detach(|| plotato_geo::list_geopackage_layers(&data_owned))
        .map_err(PyValueError::new_err)
}

/// Read a GeoTIFF raster file in pure Rust and return pixel data plus georeferencing metadata.
///
/// Parameters
/// ----------
/// path : str
///     Path to the GeoTIFF (``.tif`` / ``.tiff``) file.
/// band : int, optional
///     Optional 1-based band index for multi-band scalar GeoTIFFs.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``data``, ``width``, ``height``, ``bands``, ``extent``,
///     ``affine``, ``crs``, ``nodata``, and ``is_rgba``.
#[pyfunction]
#[pyo3(signature = (path, band = None))]
pub(crate) fn read_geotiff_rust(
    py: Python<'_>,
    path: &str,
    band: Option<usize>,
) -> PyResult<Py<PyAny>> {
    let raster = plotato_geo::read_geotiff_file(std::path::Path::new(path), band)
        .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("width", raster.width)?;
    d.set_item("height", raster.height)?;
    d.set_item("bands", raster.bands)?;
    d.set_item(
        "extent",
        (
            raster.extent.lon_min,
            raster.extent.lon_max,
            raster.extent.lat_min,
            raster.extent.lat_max,
        ),
    )?;
    d.set_item("affine", raster.affine.map(|a| a.to_vec()))?;
    d.set_item("is_rotated", raster.is_rotated)?;
    d.set_item("crs", raster.crs)?;
    d.set_item("source_crs", raster.source_crs.map(|c| c.canonical_name()))?;
    d.set_item("is_geographic", raster.is_geographic)?;
    d.set_item("nodata", raster.nodata)?;
    d.set_item("compression", raster.compression)?;
    match raster.data {
        plotato_geo::GeoTiffData::Scalar(vals) => {
            let nd = numpy::ndarray::Array2::from_shape_vec((raster.height, raster.width), vals)
                .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            d.set_item("is_rgba", false)?;
            d.set_item("data", numpy::PyArray2::from_owned_array(py, nd))?;
        }
        plotato_geo::GeoTiffData::Rgba(bytes) => {
            let nd =
                numpy::ndarray::Array3::from_shape_vec((raster.height, raster.width, 4), bytes)
                    .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
            d.set_item("is_rgba", true)?;
            d.set_item("data", PyArray3::from_owned_array(py, nd))?;
        }
    }
    Ok(d.into_any().unbind())
}

/// Encode a 2D float scalar array into single-band float32 GeoTIFF bytes.
///
/// Parameters
/// ----------
/// data : array-like of shape (nrows, ncols)
///     2D raster values.
/// extent : tuple of (float, float, float, float)
///     Geographic bounds ``(lon_min, lon_max, lat_min, lat_max)``.
/// epsg : int, default 4326
///     EPSG code written to GeoKeyDirectoryTag.
/// nodata : float, optional
///     Optional GDAL NoData sentinel value.
/// deflate : bool, default True
///     Enable lossless Deflate compression when True.
///
/// Returns
/// -------
/// bytes
///     Encoded GeoTIFF file bytes.
#[pyfunction]
#[pyo3(signature = (data, extent, epsg = 4326, nodata = None, deflate = true))]
pub(crate) fn encode_geotiff_f32_rust<'py>(
    py: Python<'py>,
    data: &Bound<'_, PyAny>,
    extent: (f64, f64, f64, f64),
    epsg: u16,
    nodata: Option<f64>,
    deflate: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    let (vals, nrows, ncols) = numpy_extract::extract_2d_f64(data)?;
    let f32_vals: Vec<f32> = vals.into_iter().map(|v| v as f32).collect();
    let ext = plotato_geo::GeoRasterExtent::new(extent.0, extent.1, extent.2, extent.3);
    let bytes =
        plotato_geo::encode_geotiff_f32_bytes(&f32_vals, ncols, nrows, ext, epsg, nodata, deflate)
            .map_err(PyValueError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Encode an RGBA8 uint8 image array into lossless publication TIFF bytes with DPI tags.
///
/// Parameters
/// ----------
/// rgba : numpy.ndarray of shape (H, W, 4)
///     Straight RGBA8 pixel buffer.
/// dpi : float, default 300.0
///     Output print resolution written to XResolution/YResolution tags.
/// compression : {'lzw', 'deflate', 'none'}, optional
///     TIFF compression algorithm (defaults to lossless LZW).
/// include_alpha : bool, default False
///     Preserve the alpha channel when True, or write opaque RGB when False.
///
/// Returns
/// -------
/// bytes
///     Encoded TIFF image bytes.
#[pyfunction]
#[pyo3(signature = (rgba, dpi = 300.0, compression = None, include_alpha = false))]
pub(crate) fn encode_rgba_tiff_rust<'py>(
    py: Python<'py>,
    rgba: PyReadonlyArray3<'py, u8>,
    dpi: f64,
    compression: Option<&str>,
    include_alpha: bool,
) -> PyResult<Bound<'py, PyBytes>> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PyValueError::new_err("dpi must be positive and finite"));
    }
    let comp = figure::export_compose::parse_tiff_compression(compression)?;
    let view = rgba.as_array();
    let shape = view.shape();
    if shape.len() != 3 || shape[2] != 4 {
        return Err(PyValueError::new_err(format!(
            "expected RGBA array of shape (height, width, 4), got {shape:?}"
        )));
    }
    let height = shape[0];
    let width = shape[1];
    let owned = view.as_standard_layout().into_owned();
    let pixels = owned.into_raw_vec_and_offset().0;
    let opts = plotato_geo::TiffEncodeOptions {
        dpi,
        compression: comp,
        include_alpha,
    };
    let bytes = py
        .detach(|| plotato_geo::encode_rgba_tiff_bytes(&pixels, width, height, opts))
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyBytes::new(py, &bytes))
}

/// Return the default local cache directory path for downloaded Natural Earth layers.
///
/// Returns
/// -------
/// str
///     Filesystem path to the default Natural Earth cache directory.
#[pyfunction]
pub(crate) fn default_natural_earth_cache_dir() -> String {
    plotato_geo::default_natural_earth_cache_dir()
        .to_string_lossy()
        .into_owned()
}

/// Persist a Natural Earth GeoJSON/TopoJSON layer payload into the local cache directory.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}
///     Natural Earth scale resolution.
/// layer : str
///     Layer name (e.g. ``"countries"``, ``"coastlines"``, ``"borders"``).
/// payload : str
///     UTF-8 layer JSON content to store.
/// cache_dir : str, optional
///     Custom cache root directory (defaults to ``default_natural_earth_cache_dir()``).
///
/// Returns
/// -------
/// str
///     Path to the written cache file.
#[pyfunction]
#[pyo3(signature = (resolution, layer, payload, cache_dir = None))]
pub(crate) fn store_natural_earth_cache(
    resolution: &str,
    layer: &str,
    payload: &str,
    cache_dir: Option<&str>,
) -> PyResult<String> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let lyr = plotato_geo::NaturalEarthLayer::from_name(layer).map_err(PyValueError::new_err)?;
    let path = plotato_geo::store_natural_earth_cache(
        res,
        lyr,
        payload,
        cache_dir.map(std::path::Path::new),
    )
    .map_err(PyValueError::new_err)?;
    Ok(path.to_string_lossy().into_owned())
}

/// Load Natural Earth country polygons at the requested resolution and return summary metadata.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}, default '110m'
///     Requested Natural Earth resolution.
/// cache_dir : str, optional
///     Optional local cache directory to inspect before falling back to bundled 110m data.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``requested``, ``resolved``, ``from_cache``, ``used_fallback``,
///     ``cache_path``, and ``countries``.
#[pyfunction]
#[pyo3(signature = (resolution = "110m", cache_dir = None))]
pub(crate) fn load_natural_earth_countries_info(
    py: Python<'_>,
    resolution: &str,
    cache_dir: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let loaded =
        plotato_geo::load_natural_earth_countries(res, cache_dir.map(std::path::Path::new))
            .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("requested", loaded.requested.as_str())?;
    d.set_item("resolved", loaded.resolved.as_str())?;
    d.set_item("from_cache", loaded.from_cache)?;
    d.set_item("used_fallback", loaded.used_fallback)?;
    d.set_item(
        "cache_path",
        loaded.cache_path.map(|p| p.to_string_lossy().into_owned()),
    )?;
    let rows: Vec<(String, String, String, usize)> = loaded
        .countries
        .iter()
        .map(|c| {
            (
                c.iso_a3.clone(),
                c.iso_a2.clone(),
                c.name.clone(),
                c.rings.len(),
            )
        })
        .collect();
    d.set_item("countries", rows)?;
    Ok(d.into_any().unbind())
}

/// Load Natural Earth polyline features (coastlines, borders, rivers) and return metadata plus polylines.
///
/// Parameters
/// ----------
/// resolution : {'110m', '50m', '10m'}, default '110m'
///     Requested Natural Earth scale resolution.
/// layer : str, default 'coastlines'
///     Line layer name (``"coastlines"``, ``"borders"``, ``"rivers"``).
/// cache_dir : str, optional
///     Optional local cache directory.
///
/// Returns
/// -------
/// dict
///     Dictionary containing ``requested``, ``resolved``, ``from_cache``, ``used_fallback``, and ``lines``.
#[pyfunction]
#[pyo3(signature = (resolution = "110m", layer = "coastlines", cache_dir = None))]
pub(crate) fn load_natural_earth_lines_info(
    py: Python<'_>,
    resolution: &str,
    layer: &str,
    cache_dir: Option<&str>,
) -> PyResult<Py<PyAny>> {
    let res = plotato_geo::NaturalEarthResolution::from_name(resolution)
        .map_err(PyValueError::new_err)?;
    let lyr = plotato_geo::NaturalEarthLayer::from_name(layer).map_err(PyValueError::new_err)?;
    let loaded =
        plotato_geo::load_natural_earth_lines(res, lyr, cache_dir.map(std::path::Path::new))
            .map_err(PyValueError::new_err)?;
    let d = PyDict::new(py);
    d.set_item("requested", loaded.requested.as_str())?;
    d.set_item("resolved", loaded.resolved.as_str())?;
    d.set_item("from_cache", loaded.from_cache)?;
    d.set_item("used_fallback", loaded.used_fallback)?;
    d.set_item(
        "cache_path",
        loaded.cache_path.map(|p| p.to_string_lossy().into_owned()),
    )?;
    d.set_item("lines", loaded.lines)?;
    Ok(d.into_any().unbind())
}
