//! Internal `FigureHandle` helpers, standalone PyO3 math/layout helpers, and compose extractors.

mod compose_layout;
mod geometry;
mod handle_helpers;

pub(in crate::figure) mod prelude {
    pub(crate) use crate::numpy_extract::{
        borrow_1d_f64, borrow_1d_u32, extract_1d_f64, extract_1d_or_2d_flat_f64, extract_2d_f64,
        extract_mesh_indices, extract_mesh_vertices, extract_points_2d, extract_scalar_or_1d_f64,
    };
    pub(crate) use crate::parse::{
        GeoProjectionExtra, parse_abc_location, parse_aspect, parse_backend_kind, parse_color_norm,
        parse_color_spec, parse_cycle, parse_font_weight, parse_formatter_spec,
        parse_geo_projection_with_extra, parse_guide_target, parse_hatch, parse_interpolation,
        parse_legend_entries, parse_legend_location, parse_line_cap, parse_linestyle,
        parse_locator_spec, parse_marker, parse_scale_kind, parse_share_mode, parse_side,
        parse_spines, parse_step_mode, parse_text_align, parse_text_valign, parse_theme_override,
        parse_tick_direction,
    };
    pub(crate) use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1};
    pub(crate) use plotato_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesConfig, AxesProjection, AxesSpec, BackendKind,
        BasemapPreset, BeeswarmConfig, BifurcationConfig, BivariateBinning,
        BivariateChoroplethConfig, BivariateLegendShape, BivariatePalette, BlandAltmanConfig,
        BlendMode, BoxGroupData, Camera3D, CardSpec, CartogramConfig, CartogramKind,
        CelestialFrame, ChordConfig, ChoroplethConfig, ColorNorm, ColorbarExtend, ColorbarInset,
        ColorbarInsetLoc, ComposeNode, ComposeOptions, CurvedQuiverConfig, DatashadeAgg,
        DatashadeConfig, DatashadeHow, DirectionalLight, DrapeTerrainConfig, FigureSpec,
        FixedPoint, FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec,
        GeoInsetZoomConfig, GeoProjection, GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig,
        GreatCircleConfig, GridCell, GridSpec, GroupedBoxConfig, GroupedViolinConfig, GuideAlign,
        GuideSpec, GuideTarget, HillshadeConfig, InputCrs, InsetSpec, IntegratorKind, LightSource,
        NaturalEarthResolution, NorthArrowConfig, PanelSpec, ParallelCoordsConfig, PatchSpec,
        QqPlotConfig, RadarConfig, RaincloudConfig, RasterInterp, RidgelineConfig, SankeyAlign,
        SankeyConfig, SankeyFlow, ScalebarUnit, SecondaryAxisSpec, SeriesSpec, ShareMode, Side,
        SpineOffset, StabilityKind, StepMode, TernaryConfig, TickLoc, TissotConfig,
        TrajectoryConfig, TreemapConfig, TwinKind, ViolinGroupData, VolcanoConfig, WcsBeamSpec,
        WcsOverlaySpec, WcsScalebarSpec, WcsSip, WcsSpec, WcsTickFormat, add_curved_arrow,
        add_rounded_rect, apply_beeswarm_with_theme, apply_bifurcation, apply_bivariate_choropleth,
        apply_bland_altman, apply_card, apply_cartogram, apply_chord,
        apply_country_bivariate_choropleth, apply_country_cartogram, apply_country_choropleth,
        apply_curved_quiver, apply_datashade_categorical_at_protected,
        apply_datashade_lines_at_protected, apply_datashade_points_at_protected,
        apply_drape_terrain, apply_fixed_points, apply_forest, apply_geo_inset_zoom,
        apply_geo_raster, apply_geo_rgba_raster, apply_geo_scalebar,
        apply_geojson_bivariate_choropleth, apply_geojson_cartogram, apply_geojson_choropleth,
        apply_great_circle, apply_grouped_boxplot, apply_grouped_violin, apply_hillshade,
        apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud,
        apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory,
        apply_treemap, apply_volcano, barycentric_to_cartesian as core_barycentric_to_cartesian,
        barycentric_to_cartesian_slice, cartesian_to_barycentric as core_cartesian_to_barycentric,
        cartesian_to_barycentric_slice, compose_grid as core_compose_grid,
        compose_specs as core_compose_specs,
        compute_beeswarm_offsets as core_compute_beeswarm_offsets,
        compute_beeswarm_offsets_elliptical as core_compute_beeswarm_offsets_elliptical,
        compute_curved_quiver as core_compute_curved_quiver,
        compute_dodged_offsets as core_compute_dodged_offsets,
        compute_dodged_positions as core_compute_dodged_positions, compute_hexbin,
        compute_sankey_layout as core_compute_sankey_layout, is_dark_theme,
        prune_unused_datashade_colormaps_with_protected, squarify_treemap as core_squarify_treemap,
    };
    pub(crate) use plotato_style::{
        Color, ColorCycle, HatchPattern, LineStyle, MarkerShape, Theme, inches_to_pt,
    };
    pub(crate) use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyValueError};
    pub(crate) use pyo3::prelude::*;
    pub(crate) use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PySequence};
    pub(crate) use std::collections::HashMap;
}

pub(in crate::figure) use compose_layout::{
    build_compose_options, extract_compose_node, parse_integrator_kind, parse_sankey_align,
};
pub use compose_layout::{py_compute_curved_quiver, py_compute_sankey_layout, py_squarify_treemap};
pub(in crate::figure) use geometry::{
    auto_contour_levels, build_choropleth_config, configure_figure_grid,
    ensure_non_negative_finite, ensure_positive_finite, extract_grouped_1d, extract_grouped_2d,
    extract_vertex_colors, set_projection_center_lon,
};
pub use geometry::{
    py_barycentric_to_cartesian, py_cartesian_to_barycentric, py_compute_beeswarm_offsets,
    py_compute_beeswarm_offsets_elliptical, py_compute_dodged_offsets, py_compute_dodged_positions,
};
