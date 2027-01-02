//! Plotato core: typed scene graph (`FigureSpec`), scales, ticks, statistical transforms, and 3D camera.

#[doc(hidden)]
pub mod axes_chrome;
pub mod backend;
pub mod bio;
pub mod bivariate;
pub mod camera;
pub mod card;
pub mod carto;
pub mod cartogram;
pub mod categorical;
pub mod chem;
pub mod circular;
pub mod colorbar_math;
pub mod compose;
pub mod cube;
pub mod datashade;
pub mod depth3d;
pub mod display_list;
pub mod distributions;
pub mod dynamical;
pub mod flow;
pub mod geo_inset;
pub mod geo_plots;
pub mod geo_vectors;
pub mod hillshade;
pub mod isosurface;
pub mod label_placement;
pub mod marks;
pub mod norm;
pub mod patch;
pub mod polar_marks;
pub mod raster3d;
pub mod reactive;
#[doc(hidden)]
pub mod render_math;
pub mod scale;
pub mod scene3d;
pub mod sci_proj;
pub mod spec;
pub mod stat_plots;
pub mod stats;
pub mod streaming;
pub mod svg;
pub mod ternary;
pub mod ticks;

pub use backend::{BackendKind, RenderBackend, RenderOptions, RenderOutput};
pub use bivariate::{
    BivariateBinning, BivariateChoroplethConfig, BivariateChoroplethResult, BivariateLegendShape,
    BivariatePalette, add_bivariate_legend_inset, apply_bivariate_choropleth,
    apply_country_bivariate_choropleth, apply_geojson_bivariate_choropleth, compute_bivariate_bins,
};
pub use camera::Camera3D;
pub use card::{CardSpec, add_curved_arrow, add_rounded_rect, apply_card, rounded_rect_points};
pub use carto::{
    GeoScalebarConfig, GreatCircleConfig, NorthArrowConfig, ScalebarUnit, TissotConfig,
    apply_geo_scalebar, apply_great_circle, apply_north_arrow, apply_tissot,
};
pub use cartogram::{
    CartogramConfig, CartogramKind, CartogramResult, DorlingCircle, apply_cartogram,
    apply_country_cartogram, apply_geojson_cartogram, solve_contiguous_cartogram,
    solve_dorling_layout,
};
pub use categorical::{
    BeeswarmConfig, GroupedBoxConfig, GroupedSeriesLayout, GroupedViolinConfig, apply_beeswarm,
    apply_beeswarm_with_theme, apply_grouped_boxplot, apply_grouped_violin,
    compute_beeswarm_offsets, compute_beeswarm_offsets_elliptical, compute_dodged_positions,
};
pub use circular::{
    ChordConfig, ChordLayout, ChordSector, ParallelCoordsConfig, ParallelCoordsLayout, RadarConfig,
    RadarLayout, apply_chord, apply_parallel_coords, apply_radar,
};
pub use colorbar_math::{
    ColorbarBodyGeom, clean_sorted_boundaries, colorbar_continuous_stop_pairs,
    colorbar_discrete_bins, colorbar_gradient_stops, colorbar_outward_len, colorbar_tick_side,
    colorbar_value_to_frac, legend_tuple_is_homogeneous, polar_log_lo, polar_r_to_radius,
    sample_cmap_clamped, swatch_kind_tag,
};
pub use compose::{
    ComposeNode, ComposeOptions, MAX_COMPOSED_GRID_DIM, compose_grid, compose_h, compose_specs,
    compose_v,
};
pub use datashade::{
    DatashadeAgg, DatashadeConfig, DatashadeGrid, DatashadeHow, DatashadeResult, DatashadeRgba,
    FixedPointJob, MAX_DATASHADE_DIM, MIN_DATASHADE_DIM, PointBinner, aggregate_categorical_points,
    aggregate_lines, aggregate_points, apply_datashade_categorical, apply_datashade_categorical_at,
    apply_datashade_categorical_at_protected, apply_datashade_lines, apply_datashade_lines_at,
    apply_datashade_lines_at_protected, apply_datashade_points, apply_datashade_points_at,
    apply_datashade_points_at_protected, prune_unused_datashade_colormaps,
    prune_unused_datashade_colormaps_with_protected, shade_grid, shade_grid_with_options,
    try_shade_grid,
};
pub use display_list::{
    CoordSpace, DisplayList, DisplayListBuilder, DisplayRect, FillStyle, LineJoin, PaintCmd,
    PathFillRule, PathSeg, StrokeStyle, TextStyle,
};
pub use distributions::{RaincloudConfig, RidgelineConfig, apply_raincloud, apply_ridgeline};
pub use dynamical::{
    BifurcationConfig, FixedPoint, FixedPointsConfig, StabilityKind, TrajectoryConfig,
    apply_bifurcation, apply_fixed_points, apply_trajectory,
};
pub use flow::{
    CurvedQuiverConfig, CurvedQuiverResult, CurvedQuiverTrajectory, IntegratorKind, SankeyAlign,
    SankeyConfig, SankeyFlow, SankeyLayout, SankeyNodeLayout, SankeyRibbonLayout, TreemapConfig,
    TreemapRect, apply_curved_quiver, apply_sankey, apply_treemap, bilinear_sample,
    compute_curved_quiver, compute_sankey_layout, squarify_treemap,
};
pub use geo_inset::{GeoInsetZoomConfig, apply_geo_inset_zoom, sample_geo_roi_polygon};
pub use geo_plots::{
    ChoroplethConfig, GeoMeshConfig, GeoRasterConfig, HealpixConfig, apply_choropleth,
    apply_country_choropleth, apply_curvilinear_quadmesh, apply_geo_mesh, apply_geo_mesh_rings,
    apply_geo_raster, apply_geo_rgba_raster, apply_geo_trimesh, apply_geojson_choropleth,
    apply_healpix,
};
pub use geo_vectors::{
    BarbDecomposition, BarbFlip, BarbGeometry, BarbIncrements, GeoStreamline, StreamArrowAnchor,
    build_barb_geometry, compute_geo_streamlines, decompose_wind_barb, resolve_barb_flip,
    resolve_barb_scalar_bounds, resolve_stream_segment_linewidth, sample_regular_grid_2d,
    stream_arrow_anchors,
};
pub use hillshade::{
    DrapeTerrainConfig, HillshadeConfig, apply_drape_terrain, apply_hillshade, shade_elevation_rgba,
};
pub use label_placement::{
    LabelPlacementConfig, LabelPlacementInput, PlacedLabel, apply_adjust_text,
    apply_adjust_text_with_bounds, collect_axes_obstacles, place_labels_2d,
};
pub use norm::ColorNorm;
pub use patch::{
    apply_json_patch, apply_json_patch_spec, apply_json_patch_str,
    json_patch_candidate_with_entry_ids, parse_json_pointer,
};
pub use plotato_geo::{
    BlendMode, CyclicGridBand, DirectionalLight, GeoRasterExtent, GeoTiffData, GeoTiffRaster,
    HealpixOrder, InputCrs, LightSource, NaturalEarthCountriesResult, NaturalEarthLayer,
    NaturalEarthLinesResult, NaturalEarthResolution, QuadLonStrip, RasterInterp, ReprojectedRaster,
    ReprojectedRgbaRaster, TerrainGradient, TiffCompression, TiffEncodeOptions, add_cyclic_1d,
    add_cyclic_2d, ang2pix, ang2pix_nest, ang2pix_ring, antimeridian_crossing_lat, blend_rgba,
    centers_to_corners_2d, compute_hillshade, default_natural_earth_cache_dir,
    detect_enclosed_pole, encode_geotiff_f32_bytes, encode_rgba_tiff_bytes, h3_hex_ring,
    healpix_cell_polygons, horn_gradient, is_open_cyclic_lon, load_natural_earth_countries,
    load_natural_earth_lines, natural_earth_cache_path, nest2ring, normalize_lon_180,
    normalize_lon_360, normalize_lon_relative, npix_to_nside, nside_is_valid, nside_to_npix,
    parse_geo_features_auto, parse_topojson_features, parse_wkb_batch_to_geojson_collection,
    parse_wkb_rings, parse_wkb_to_geojson_value, pix_boundaries, pix2ang, pix2ang_nest,
    pix2ang_ring, prepare_geo_grid_1d, prepare_geo_quadmesh_strips, prepare_polygon_for_projection,
    project_curvilinear_quad, project_spherical_cell, projected_polygon_area,
    projection_has_meridian_cut, projection_tangent_basis, quad_is_valid_projected,
    rasterize_healpix_map, read_geotiff_bytes, read_geotiff_file, reproject_rgba_raster,
    reproject_rgba_raster_crs, reproject_rgba_raster_shifted, reproject_scalar_raster,
    reproject_scalar_raster_crs, reproject_scalar_raster_shifted, ring2nest,
    source_raster_wgs84_bounds, spherical_point_in_polygon, split_polygon_antimeridian,
    split_polygon_geodesic, split_polyline_antimeridian, split_polyline_geodesic,
    store_natural_earth_cache, strip_artificial_pole_cut, topojson_object_names,
    topojson_to_geojson, topojson_to_geojson_value, transform_vector, transform_vectors,
    tri_mesh_to_cells, try_extract_rectilinear_1d,
};
pub use plotato_style::{
    HYPSOMETRIC_COLORMAP_NAMES, JOURNAL_PRESET_NAMES, JournalPreset, MM_PER_INCH,
    is_hypsometric_colormap,
};
pub use reactive::{
    ParamValue, ReactiveEffect, ReactiveRuntime, UpdateTier, eval_easing, resolve_axis_link_peers,
    resolve_camera_link_peers, series_alpha, set_series_alpha,
};
pub use scale::{ScaleKind, scale_forward, scale_inverse, scale_normalize};
pub use scene3d::{
    Frame3D, SceneContent, SceneLines, SceneMesh, ScenePoints, SceneVolume, TRANSFER_TABLE_LEN,
    TransferTable,
};
pub use spec::*;
pub use stat_plots::{
    BlandAltmanConfig, ForestConfig, ForestEntry, QqPlotConfig, VolcanoConfig, apply_bland_altman,
    apply_forest, apply_qqplot, apply_volcano, norm_pdf, norm_ppf,
};
pub use stats::{
    BoxStats, ContourLevel, HexCell, HistogramResult, Streamline, ViolinStats, compute_box_stats,
    compute_contours, compute_dodged_offsets, compute_hexbin, compute_histogram, compute_kde,
    compute_streamlines, compute_streamlines_xy, compute_tricontour_filled_bands,
    compute_tricontours, compute_violin_stats, delaunay_triangulate,
};
pub use streaming::{
    AutoscaleY, AxesStreamState, DEFAULT_STREAM_MAX_POINTS, DEFAULT_Y_HYSTERESIS,
    DEFAULT_Y_PAD_FRAC, DownsampleMethod, RegistrySyncReport, RingBuffer, StreamChannel,
    StreamChannelConfig, StreamChannelDelta, StreamConfig, StreamDeltaBatch, StreamFrameDelta,
    StreamRegistry, StreamSeries, StreamSyncReport, StreamWindowBounds, YRangeTracker,
    downsample_ring_into, parse_stream_color,
};
pub use svg::{
    MAX_SVG_BYTES, MAX_SVG_DEPTH, MAX_SVG_ELEMENTS, ParsedSvg, SvgAnchor, SvgAnchorSpace, SvgNode,
    SvgOptions, SvgPlacement, compile_svg_to_display_list, parse_and_sanitize_svg,
};
pub use ternary::{
    SQRT3_OVER_2, TernaryConfig, add_ternary_vertex_label, apply_ternary_frame,
    barycentric_to_cartesian, barycentric_to_cartesian_slice, cartesian_to_barycentric,
    cartesian_to_barycentric_slice, is_dark_theme,
};
pub use ticks::{
    FormatterSpec, LocatorSpec, Tick, TickResult, compute_discrete_ticks, compute_ticks,
    compute_ticks_with_spec, format_tick, format_tick_with_spec, round_sigfig,
};

use thiserror::Error;

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid figure specification: {0}")]
    InvalidSpec(String),
    #[error("mismatched data lengths: {0}")]
    DataLengthMismatch(String),
    #[error("serialization error: {0}")]
    Serde(#[from] serde_json::Error),
    #[error("style error: {0}")]
    Style(#[from] plotato_style::StyleError),
}
