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

/// Compute spherical great-circle Haversine distance in kilometers between two WGS84 points.
///
/// Parameters
/// ----------
/// lon0, lat0 : float
///     Starting longitude and latitude in degrees.
/// lon1, lat1 : float
///     Ending longitude and latitude in degrees.
///
/// Returns
/// -------
/// float
///     Geodesic distance in kilometers.
#[pyfunction]
pub(crate) fn haversine_km(lon0: f64, lat0: f64, lon1: f64, lat1: f64) -> f64 {
    plotato_geo::haversine_km(lon0, lat0, lon1, lat1)
}

/// Wrap a longitude angle in degrees into the canonical ``[-180, 180]`` range.
///
/// Parameters
/// ----------
/// lon_deg : float
///     Input longitude in degrees.
///
/// Returns
/// -------
/// float
///     Normalized longitude in ``[-180, 180]``.
#[pyfunction]
pub(crate) fn normalize_lon_180(lon_deg: f64) -> f64 {
    plotato_geo::normalize_lon_180(lon_deg)
}

/// Append a cyclic wrap-around longitude column to a 2D global grid to eliminate the 360-degree seam.
///
/// Parameters
/// ----------
/// z : array-like of shape (nrows, ncols)
///     2D global data grid.
/// lons : array-like of shape (ncols,)
///     1D longitude coordinates in degrees.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(z_cyclic, lons_cyclic)`` with one extra wrapped column when needed.
#[pyfunction]
pub(crate) fn add_cyclic_2d_rs(
    py: Python<'_>,
    z: &Bound<'_, PyAny>,
    lons: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let (z_flat, nrows, ncols) = numpy_extract::extract_2d_f64(z)?;
    let lon_vec = numpy_extract::extract_1d_f64(lons)?;
    let (z_out, lon_out, new_ncols) = plotato_geo::add_cyclic_2d(&z_flat, nrows, ncols, &lon_vec)
        .map_err(PyValueError::new_err)?;
    let arr_z = numpy::ndarray::Array2::from_shape_vec((nrows, new_ncols), z_out)
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    let py_z = numpy::PyArray2::from_owned_array(py, arr_z)
        .into_any()
        .unbind();
    let py_lon = numpy::PyArray1::from_vec(py, lon_out).into_any().unbind();
    Ok((py_z, py_lon))
}

/// Split a geographic polygon ring across the antimeridian relative to ``center_lon``.
///
/// Parameters
/// ----------
/// ring : list of (float, float)
///     Polygon vertex sequence in ``(lon_deg, lat_deg)`` coordinates.
/// center_lon : float, default 0.0
///     Central meridian of the target projection in degrees.
/// geodesic : bool, default False
///     If True, interpolate crossings along spherical geodesics.
///
/// Returns
/// -------
/// list of list of (float, float)
///     One or more antimeridian-clean polygon rings.
#[pyfunction]
#[pyo3(signature = (ring, center_lon = 0.0, geodesic = false))]
pub(crate) fn split_antimeridian_polygon_rs(
    ring: Vec<(f64, f64)>,
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    if geodesic {
        plotato_geo::split_polygon_geodesic(&ring, center_lon)
    } else {
        plotato_geo::split_polygon_antimeridian(&ring, center_lon)
    }
}

/// Split a geographic polyline across the antimeridian relative to ``center_lon``.
///
/// Parameters
/// ----------
/// pts : list of (float, float)
///     Polyline vertex sequence in ``(lon_deg, lat_deg)`` coordinates.
/// center_lon : float, default 0.0
///     Central meridian of the target projection in degrees.
/// geodesic : bool, default False
///     If True, split along spherical great-circle arcs.
///
/// Returns
/// -------
/// list of list of (float, float)
///     Continuous polyline segments free of dateline wrap jumps.
#[pyfunction]
#[pyo3(signature = (pts, center_lon = 0.0, geodesic = false))]
pub(crate) fn split_antimeridian_polyline_rs(
    pts: Vec<(f64, f64)>,
    center_lon: f64,
    geodesic: bool,
) -> Vec<Vec<(f64, f64)>> {
    if geodesic {
        plotato_geo::split_polyline_geodesic(&pts, center_lon)
    } else {
        plotato_geo::split_polyline_antimeridian(&pts, center_lon)
    }
}

/// Convert geographic ``(lon_deg, lat_deg)`` coordinates to a HEALPix pixel index.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// lon_deg, lat_deg : float
///     Spherical longitude and latitude in degrees.
/// nest : bool, default False
///     Use NESTED indexing when True, RING indexing when False.
///
/// Returns
/// -------
/// int
///     Zero-based HEALPix pixel index.
#[pyfunction]
#[pyo3(signature = (nside, lon_deg, lat_deg, nest = false))]
pub(crate) fn healpix_ang2pix(nside: u32, lon_deg: f64, lat_deg: f64, nest: bool) -> PyResult<u64> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::ang2pix(nside, lon_deg, lat_deg, order).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix parameters: nside={nside}, lon={lon_deg}, lat={lat_deg}"
        ))
    })
}

/// Convert a HEALPix pixel index to its center ``(lon_deg, lat_deg)`` coordinates.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     Zero-based HEALPix pixel index.
/// nest : bool, default False
///     Interpret ``ipix`` as NESTED when True, RING when False.
///
/// Returns
/// -------
/// tuple of (float, float)
///     Pixel center ``(lon_deg, lat_deg)`` in degrees.
#[pyfunction]
#[pyo3(signature = (nside, ipix, nest = false))]
pub(crate) fn healpix_pix2ang(nside: u32, ipix: u64, nest: bool) -> PyResult<(f64, f64)> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::pix2ang(nside, ipix, order).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Convert a HEALPix pixel index from RING ordering to NESTED ordering.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     RING-ordered pixel index.
///
/// Returns
/// -------
/// int
///     Equivalent NESTED-ordered pixel index.
#[pyfunction]
pub(crate) fn healpix_ring2nest(nside: u32, ipix: u64) -> PyResult<u64> {
    plotato_geo::ring2nest(nside, ipix).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix ring pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Convert a HEALPix pixel index from NESTED ordering to RING ordering.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     NESTED-ordered pixel index.
///
/// Returns
/// -------
/// int
///     Equivalent RING-ordered pixel index.
#[pyfunction]
pub(crate) fn healpix_nest2ring(nside: u32, ipix: u64) -> PyResult<u64> {
    plotato_geo::nest2ring(nside, ipix).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix nested pixel: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Compute the spherical diamond boundary vertices of a HEALPix pixel.
///
/// Parameters
/// ----------
/// nside : int
///     HEALPix resolution parameter (power of two).
/// ipix : int
///     Zero-based pixel index.
/// nest : bool, default False
///     Interpret ``ipix`` as NESTED when True, RING when False.
/// step : int, default 1
///     Subdivision samples per pixel edge.
///
/// Returns
/// -------
/// list of (float, float)
///     Ordered boundary vertices in ``(lon_deg, lat_deg)`` degrees.
#[pyfunction]
#[pyo3(signature = (nside, ipix, nest = false, step = 1))]
pub(crate) fn healpix_boundaries(
    nside: u32,
    ipix: u64,
    nest: bool,
    step: usize,
) -> PyResult<Vec<(f64, f64)>> {
    let order = if nest {
        plotato_geo::HealpixOrder::Nested
    } else {
        plotato_geo::HealpixOrder::Ring
    };
    plotato_geo::pix_boundaries(nside, ipix, order, step).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "invalid HEALPix boundary request: nside={nside}, ipix={ipix}"
        ))
    })
}

/// Generate a spherical hexagonal ring around ``(center_lon, center_lat)`` with geodesic radius ``radius_km``.
///
/// Parameters
/// ----------
/// center_lon, center_lat : float
///     Hexagon center coordinates in degrees.
/// radius_km : float
///     Center-to-vertex geodesic radius in kilometers.
/// rotation_deg : float, default 0.0
///     Azimuthal orientation offset in degrees.
///
/// Returns
/// -------
/// list of (float, float)
///     Six polygon vertices in ``(lon_deg, lat_deg)`` coordinates.
#[pyfunction]
#[pyo3(signature = (center_lon, center_lat, radius_km, rotation_deg = 0.0))]
pub(crate) fn h3_hex_ring(
    center_lon: f64,
    center_lat: f64,
    radius_km: f64,
    rotation_deg: f64,
) -> Vec<(f64, f64)> {
    plotato_geo::h3_hex_ring(center_lon, center_lat, radius_km, rotation_deg)
}

/// Parse an EPSG, PROJ, or WKT CRS string into a canonical built-in CRS identifier if supported.
///
/// Parameters
/// ----------
/// crs_str : str
///     Input CRS specifier (e.g. ``"EPSG:3857"``, ``"EPSG:32632"``).
///
/// Returns
/// -------
/// str or None
///     Canonical CRS name if recognized by the pure-Rust CRS engine, else ``None``.
#[pyfunction]
pub(crate) fn parse_input_crs(crs_str: &str) -> Option<String> {
    plotato_geo::InputCrs::parse(crs_str).map(|c| c.canonical_name())
}

/// Reproject 1D projected ``(xs, ys)`` coordinate arrays from ``crs_str`` to WGS84 ``(lon, lat)`` degrees.
///
/// Parameters
/// ----------
/// crs_str : str
///     Source CRS specifier supported by ``parse_input_crs``.
/// xs, ys : array-like
///     1D projected coordinates of equal length.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(lons, lats)`` float64 arrays in WGS84 degrees.
#[pyfunction]
pub(crate) fn reproject_coords_to_wgs84(
    py: Python<'_>,
    crs_str: &str,
    xs: &Bound<'_, PyAny>,
    ys: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let crs = plotato_geo::InputCrs::parse(crs_str).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported built-in CRS {crs_str:?}; install `pyproj` for exotic projected CRSs"
        ))
    })?;
    let xv = numpy_extract::extract_1d_f64(xs)?;
    let yv = numpy_extract::extract_1d_f64(ys)?;
    if xv.len() != yv.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "xs and ys must have identical lengths, got {} and {}",
            xv.len(),
            yv.len()
        )));
    }
    let (lons, lats) = crs.transform_points_to_wgs84(&xv, &yv);
    let lon_arr = numpy::PyArray1::from_vec(py, lons).into_any().unbind();
    let lat_arr = numpy::PyArray1::from_vec(py, lats).into_any().unbind();
    Ok((lon_arr, lat_arr))
}

/// Reproject 1D WGS84 ``(lons, lats)`` degree arrays into the projected CRS ``crs_str``.
///
/// Parameters
/// ----------
/// crs_str : str
///     Target CRS specifier supported by ``parse_input_crs``.
/// lons, lats : array-like
///     1D WGS84 longitude and latitude arrays of equal length.
///
/// Returns
/// -------
/// tuple of numpy.ndarray
///     ``(xs, ys)`` float64 arrays in the target CRS units.
#[pyfunction]
pub(crate) fn reproject_coords_from_wgs84(
    py: Python<'_>,
    crs_str: &str,
    lons: &Bound<'_, PyAny>,
    lats: &Bound<'_, PyAny>,
) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
    let crs = plotato_geo::InputCrs::parse(crs_str).ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unsupported built-in CRS {crs_str:?}; install `pyproj` for exotic projected CRSs"
        ))
    })?;
    let lonv = numpy_extract::extract_1d_f64(lons)?;
    let latv = numpy_extract::extract_1d_f64(lats)?;
    if lonv.len() != latv.len() {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "lons and lats must have identical lengths, got {} and {}",
            lonv.len(),
            latv.len()
        )));
    }
    let (xs, ys) = crs.transform_points_from_wgs84(&lonv, &latv);
    let x_arr = numpy::PyArray1::from_vec(py, xs).into_any().unbind();
    let y_arr = numpy::PyArray1::from_vec(py, ys).into_any().unbind();
    Ok((x_arr, y_arr))
}
