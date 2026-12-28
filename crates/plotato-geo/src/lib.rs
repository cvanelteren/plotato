//! Pure-Rust geographic map projections, bundled world coastlines, countries, borders, rivers, lakes, GeoJSON, graticules, and 3D globe geometry.

pub(crate) mod bytes;
pub mod clip;
pub mod coastlines;
pub mod countries;
pub mod crs;
pub mod cyclic;
pub mod extra_proj;
pub mod features;
pub mod geo_marks;
pub mod geodesic;
pub mod geojson;
pub mod geopackage;
pub mod geotiff;
pub mod globe;
pub mod hillshade;
pub mod innerborders;
pub mod lakes;
pub mod mesh;
pub mod natural_earth;
pub mod orthographic_clip;
pub mod projections;
pub mod raster;
pub mod satellite;
pub mod shapefile;
pub mod tiff_encode;
pub mod topojson;
pub mod vectors;
pub mod wcs;
pub mod wkb;

pub use clip::{
    antimeridian_crossing_lat, detect_enclosed_pole, prepare_polygon_for_projection,
    projection_has_meridian_cut, spherical_point_in_polygon, split_polygon_antimeridian,
    split_polygon_geodesic, split_polyline_antimeridian, split_polyline_geodesic,
    strip_artificial_pole_cut,
};
pub use coastlines::world_coastlines;
pub use countries::{CountryRecord, find_country, world_countries};
pub use crs::InputCrs;
pub use cyclic::{
    CyclicGridBand, QuadLonStrip, add_cyclic_1d, add_cyclic_2d, is_open_cyclic_lon,
    normalize_lon_180, normalize_lon_360, normalize_lon_relative, prepare_geo_grid_1d,
    prepare_geo_quadmesh_strips, try_extract_rectilinear_1d,
};
pub use features::{world_borders, world_rivers};
pub use geodesic::{
    EARTH_MEAN_RADIUS_KM, destination_point, geodesic_arc, haversine_km, initial_bearing_deg,
    tissot_circle,
};
pub use geojson::{GeoJsonFeature, parse_geojson_features};
pub use geopackage::{list_geopackage_layers, read_geopackage_bytes, read_geopackage_file};
pub use geotiff::{
    GeoTiffData, GeoTiffRaster, MultiBandGeoTiff, encode_geotiff_f32_bytes, read_geotiff_bytes,
    read_geotiff_file, read_geotiff_multiband_bytes, read_geotiff_multiband_file,
};
pub use globe::{
    GlobeMesh, build_globe_mesh, land_mask_equirectangular, lonlat_to_sphere3d, point_in_land,
};
pub use hillshade::{
    BlendMode, DirectionalLight, LightSource, TerrainGradient, blend_rgba, compute_hillshade,
    horn_gradient,
};
pub use innerborders::world_innerborders;
pub use lakes::world_lakes;
pub use mesh::{
    HealpixOrder, ang2pix, ang2pix_nest, ang2pix_ring, centers_to_corners_2d, h3_hex_ring,
    healpix_cell_polygons, nest2ring, npix_to_nside, nside_is_valid, nside_to_npix, pix_boundaries,
    pix2ang, pix2ang_nest, pix2ang_ring, project_curvilinear_quad, project_spherical_cell,
    projected_polygon_area, quad_is_valid_projected, rasterize_healpix_map, ring2nest,
    tri_mesh_to_cells,
};
pub use natural_earth::{
    NaturalEarthCountriesResult, NaturalEarthLayer, NaturalEarthLinesResult,
    NaturalEarthResolution, default_natural_earth_cache_dir, load_natural_earth_countries,
    load_natural_earth_lines, natural_earth_cache_path, store_natural_earth_cache,
};
pub use orthographic_clip::{
    ClippedOrthoPoly, OrthoBasis, globe_disc_bounds, has_non_meridian_seam, map_globe_3d_unit,
    orthographic_clip_polygon, orthographic_clip_polygon_arcs_with_basis,
    orthographic_clip_polygon_with_basis, orthographic_clip_polyline,
    orthographic_clip_polyline_with_basis, project_seam_safe_polygon_rings,
};
pub use projections::{
    GeoLabelSide, GeoLabelSides, GeoProjection, GeoTickLabel, PreparedLat, PreparedProjection,
    format_geo_tick_label, geo_tick_labels, geo_tick_labels_with_options, geo_tick_priority,
    graticule_lines, graticule_lines_shifted, graticule_lines_with_explicit,
    inverse_project_lonlat, inverse_project_lonlat_shifted, minor_graticule_lines_with_explicit,
    project_lonlat, project_lonlat_shifted, project_polyline_lonlat,
    project_polyline_lonlat_shifted, project_polyline_prepared, projection_boundary,
    projection_bounds, projection_extent_boundary, projection_extent_bounds,
    resolve_effective_lat_sides, resolve_effective_lon_sides, resolve_geo_graticule_step,
    unproject_xy,
};
pub use raster::{
    GeoRasterExtent, RasterInterp, ReprojectedRaster, ReprojectedRgbaRaster, reproject_rgba_raster,
    reproject_rgba_raster_crs, reproject_rgba_raster_shifted, reproject_scalar_raster,
    reproject_scalar_raster_crs, reproject_scalar_raster_shifted, source_raster_wgs84_bounds,
};
pub use satellite::{
    StretchMode, compose_rgb_rgba8, compute_ndvi, compute_normalized_difference,
    scale_band_reflectance,
};
pub use shapefile::{parse_shapefile_features, read_shapefile_bytes, read_shapefile_file};
pub use tiff_encode::{
    TiffCompression, TiffEncodeOptions, encode_rgb_tiff_bytes, encode_rgba_tiff_bytes,
};
pub use topojson::{
    parse_geo_features_auto, parse_topojson_features, topojson_object_names, topojson_to_geojson,
    topojson_to_geojson_value,
};
pub use vectors::{projection_tangent_basis, transform_vector, transform_vectors};
pub use wcs::{
    CelestialFrame, WcsBeamSpec, WcsGridOverlay, WcsOverlaySpec, WcsProjection, WcsScalebarSpec,
    WcsSip, WcsSpec, WcsSpineTick, WcsTickFormat, compute_wcs_grid, compute_wcs_overlay_grid,
    format_angular_length, format_dec_sexagesimal, format_deg_coord, format_ra_sexagesimal,
    transform_celestial_frame,
};
pub use wkb::{parse_wkb_batch_to_geojson_collection, parse_wkb_rings, parse_wkb_to_geojson_value};
