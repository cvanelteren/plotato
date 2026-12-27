//! Ergonomic native Rust plotting facade for Plotato.
//!
//! # Example
//! ```no_run
//! use plotato::{LegendLocation, Side, subplots};
//!
//! let time: Vec<f64> = (0..60).map(|i| i as f64 * 0.1).collect();
//! let voltage: Vec<f64> = time.iter().map(|t| (-0.25 * t).exp() * (2.4 * t).sin()).collect();
//! let sample_t = [0.4, 1.2, 2.3, 3.6, 4.9];
//! let sample_v = [0.74, 0.19, -0.38, 0.27, -0.18];
//!
//! let mut fig = subplots(1, 2);
//! fig.suptitle("Damped RLC Response");
//! fig.axes(0)
//!     .plot(&time, &voltage, Some("Model"))
//!     .scatter(&sample_t, &sample_v, Some("Measurements"))
//!     .title("Transient Decay")
//!     .xlabel("Time ($t$, s)")
//!     .ylabel("Voltage ($V$, mV)")
//!     .legend(LegendLocation::UpperRight);
//!
//! let mut field = Vec::with_capacity(16);
//! for row in 0..4 {
//!     for col in 0..4 {
//!         let x = (col as f64 - 1.5) * 0.6;
//!         let y = (row as f64 - 1.5) * 0.6;
//!         field.push((-(x * x + y * y)).exp());
//!     }
//! }
//! fig.axes(1)
//!     .heatmap(&field, 4, 4, "Viridis")
//!     .title("Spatial Mode")
//!     .colorbar(Side::Right, "Viridis", 0.0, 1.0, Some("Intensity ($I$)"));
//! fig.save("output.svg").unwrap();
//! ```

pub mod animation;
mod axes;
mod error;
mod figure;
pub mod grammar;
mod group;
mod index;
pub mod interactive;
pub mod layers;
#[cfg(feature = "polars")]
mod polars_ext;
pub mod recipe;
pub mod sci;
pub mod streaming;

pub use animation::{
    AnimationBackend, AnimationConfig, AnimationFormat, encode_apng, encode_gif,
    export_animation_ffmpeg, export_animation_ffmpeg_with_bin, export_rgba_frames_ffmpeg_with_bin,
    render_animation_frames, save_animation,
};
pub use axes::{AxesHandle, BarbsConfig, QuiverConfig, StreamPlotConfig};
pub use error::PlotatoError;
pub use figure::{ComposeNodeExt, Figure, embed_html_runtime_js, subplots};
pub use grammar::Grammar;
pub use group::AxesGroup;
pub use index::AxesIndex;
pub use interactive::SliderBuilder;
#[cfg(feature = "polars")]
pub use polars_ext::series_to_f64;
pub use recipe::{PlotRecipe, RecipeContext};
pub use sci::*;
pub use streaming::{StreamAxesHandle, StreamPlot};

pub use chrono;
pub use plotato_core::{
    AbcConfig, AbcLocation, AnnotationSpec, AutoscaleY, AxesConfig, AxesProjection, AxesSpec,
    AxesStreamState, AxisChannel, AxisLinkSpec, BackendKind, BarbDecomposition, BarbFlip,
    BarbGeometry, BarbIncrements, BasemapPreset, BasemapStyle, BeeswarmConfig, BifurcationConfig,
    BindingEvaluator, BivariateBinning, BivariateChoroplethConfig, BivariateChoroplethResult,
    BivariateLegendShape, BivariatePalette, BlandAltmanConfig, BlendMode, BoxGroupData, BrushMode,
    Camera3D, CameraLinkSpec, CardSpec, CartogramConfig, CartogramKind, CartogramResult,
    CelestialFrame, ChordConfig, ChordLayout, ChordSector, ChoroplethConfig, ColorNorm,
    ColorbarExtend, ColorbarInset, ColorbarInsetLoc, ComposeNode, ComposeOptions, ControlBinding,
    ControlDock, ControlSpec, CoordSpace, CoreError, CurvedQuiverConfig, CurvedQuiverResult,
    CurvedQuiverTrajectory, CyclicGridBand, DEFAULT_STREAM_MAX_POINTS, DEFAULT_Y_HYSTERESIS,
    DEFAULT_Y_PAD_FRAC, DatashadeAgg, DatashadeConfig, DatashadeGrid, DatashadeHow,
    DatashadeResult, DatashadeRgba, DirectionalLight, DisplayList, DisplayListBuilder, DisplayRect,
    DorlingCircle, DownsampleMethod, DrapeTerrainConfig, DropdownOption,
    FIGURE_SPEC_SCHEMA_VERSION, FIGURE_SPEC_VERSION, FigureSpec, FillStyle, FixedPoint,
    FixedPointsConfig, ForestConfig, ForestEntry, FormatterSpec, GeoInsetZoomConfig, GeoMeshConfig,
    GeoProjection, GeoRasterConfig, GeoRasterExtent, GeoScalebarConfig, GeoStreamline,
    GreatCircleConfig, GridCell, GridSpec, GroupedBoxConfig, GroupedSeriesLayout,
    GroupedViolinConfig, GuideAlign, GuideSpec, GuideTarget, HealpixConfig, HealpixOrder,
    HillshadeConfig, InputCrs, InsetSpec, IntegratorKind, InteractiveLayoutSpec, InteractiveSpec,
    Interpolation, KeyframeAxesDelta, KeyframeEasing, KeyframeSeriesDelta, KeyframeStop,
    KeyframeTrackSpec, LabelPlacementConfig, LabelPlacementInput, LegendEntry, LegendLocation,
    LegendSwatchKind, LightSource, LineJoin, LocatorSpec, LoopMode, NorthArrowConfig, PaintCmd,
    PanelSpec, ParallelCoordsConfig, ParallelCoordsLayout, ParamValue, PatchSpec, PatchTemplateOp,
    PatchTemplateValue, PlacedLabel, PlaybackSpec, PolarConfig, QqPlotConfig, QuadLonStrip,
    RadarConfig, RadarLayout, RaincloudConfig, RasterInterp, ReactiveEffect, ReactiveRuntime,
    RegistrySyncReport, RenderBackend, RenderOptions, RenderOutput, ReprojectedRaster,
    ReprojectedRgbaRaster, RidgelineConfig, RingBuffer, SQRT3_OVER_2, SankeyAlign, SankeyConfig,
    SankeyFlow, SankeyLayout, SankeyNodeLayout, SankeyRibbonLayout, ScaleKind, ScalebarUnit,
    SecondaryAxisSpec, SelectionBrushSpec, SeriesSpec, ShareMode, Side, SpecValidationIssue,
    SpecValidationReport, SpineOffset, StabilityKind, StepMode, StreamArrowAnchor, StreamChannel,
    StreamChannelConfig, StreamChannelDelta, StreamConfig, StreamDeltaBatch, StreamFrameDelta,
    StreamRegistry, StreamSeries, StreamSyncReport, StreamWindowBounds, StrokeStyle, TernaryConfig,
    TerrainGradient, TextMode, TextStyle, ThemeOverride, TickLoc, TissotConfig, TrajectoryConfig,
    TreemapConfig, TreemapRect, TwinKind, UpdateTier, ViolinGroupData, ViolinSide, VolcanoConfig,
    WcsSpec, YRangeTracker, add_bivariate_legend_inset, add_curved_arrow, add_cyclic_1d,
    add_cyclic_2d, add_rounded_rect, aggregate_categorical_points, aggregate_lines,
    aggregate_points, ang2pix, ang2pix_nest, ang2pix_ring, antimeridian_crossing_lat,
    apply_adjust_text, apply_adjust_text_with_bounds, apply_beeswarm, apply_beeswarm_with_theme,
    apply_bifurcation, apply_bivariate_choropleth, apply_bland_altman, apply_card, apply_cartogram,
    apply_chord, apply_choropleth, apply_country_bivariate_choropleth, apply_country_cartogram,
    apply_country_choropleth, apply_curved_quiver, apply_curvilinear_quadmesh,
    apply_datashade_categorical, apply_datashade_categorical_at, apply_datashade_lines,
    apply_datashade_lines_at, apply_datashade_points, apply_datashade_points_at,
    apply_drape_terrain, apply_fixed_points, apply_forest, apply_geo_inset_zoom, apply_geo_mesh,
    apply_geo_mesh_rings, apply_geo_raster, apply_geo_rgba_raster, apply_geo_scalebar,
    apply_geo_trimesh, apply_geojson_bivariate_choropleth, apply_geojson_cartogram,
    apply_geojson_choropleth, apply_great_circle, apply_grouped_boxplot, apply_grouped_violin,
    apply_healpix, apply_hillshade, apply_json_patch, apply_json_patch_spec, apply_json_patch_str,
    apply_north_arrow, apply_parallel_coords, apply_qqplot, apply_radar, apply_raincloud,
    apply_ridgeline, apply_sankey, apply_ternary_frame, apply_tissot, apply_trajectory,
    apply_treemap, apply_volcano, barycentric_to_cartesian, barycentric_to_cartesian_slice,
    bilinear_sample, blend_rgba, build_barb_geometry, cartesian_to_barycentric,
    cartesian_to_barycentric_slice, centers_to_corners_2d, collect_axes_obstacles, compose_grid,
    compose_h, compose_specs, compose_v, compute_beeswarm_offsets,
    compute_beeswarm_offsets_elliptical, compute_bivariate_bins, compute_curved_quiver,
    compute_dodged_positions, compute_geo_streamlines, compute_hillshade, compute_sankey_layout,
    decompose_wind_barb, detect_enclosed_pole, downsample_ring_into, figure_spec_json_schema,
    h3_hex_ring, healpix_cell_polygons, horn_gradient, is_dark_theme, is_open_cyclic_lon,
    nest2ring, norm_pdf, norm_ppf, normalize_lon_180, normalize_lon_360, normalize_lon_relative,
    npix_to_nside, nside_is_valid, nside_to_npix, parse_json_pointer, parse_stream_color,
    pix_boundaries, pix2ang, pix2ang_nest, pix2ang_ring, place_labels_2d, prepare_geo_grid_1d,
    prepare_geo_quadmesh_strips, prepare_polygon_for_projection, project_curvilinear_quad,
    project_spherical_cell, projected_polygon_area, projection_has_meridian_cut,
    projection_tangent_basis, quad_is_valid_projected, rasterize_healpix_map,
    reproject_rgba_raster, reproject_rgba_raster_crs, reproject_rgba_raster_shifted,
    reproject_scalar_raster, reproject_scalar_raster_crs, reproject_scalar_raster_shifted,
    resolve_barb_flip, ring2nest, rounded_rect_points, sample_geo_roi_polygon,
    shade_elevation_rgba, shade_grid, shade_grid_with_options, solve_contiguous_cartogram,
    solve_dorling_layout, source_raster_wgs84_bounds, spherical_point_in_polygon,
    split_polygon_antimeridian, split_polygon_geodesic, split_polyline_antimeridian,
    split_polyline_geodesic, squarify_treemap, strip_artificial_pole_cut, transform_vector,
    transform_vectors, tri_mesh_to_cells, try_extract_rectilinear_1d, try_shade_grid,
    validate_figure_spec_json,
};
pub use plotato_export_pdf::{PdfBackend, PdfError};
pub use plotato_export_svg::{SvgBackend, SvgError};
pub use plotato_export_typst::{TypstBackend, TypstError, TypstExportOptions};
pub use plotato_grammar::{
    Aes, ArrowArray, ArrowArrayStream, ArrowSchema, AxisScaleSpec, ColorScaleSpec, Column,
    FacetScales, FacetSpec, GeomSpec, GrammarBuilder, GrammarError, GrammarSpec, JsonColumn,
    LabelsSpec, LayerSpec, Position, ScaleSpec, SmoothMethod, SmoothResult, Table, ThemeSpec,
    compile_grammar, compile_grammar_json, compute_smooth,
};
pub use plotato_layout::{
    CheckFinding, CheckOptions, CheckReport, CheckSeverity, DEFAULT_MIN_CONTRAST,
    DEFAULT_MIN_CVD_DELTA_E, DEFAULT_MIN_FONT_PT, DEFAULT_MIN_SERIES_CONTRAST, JournalQaSpec,
    LayoutError, LayoutResult, LintError, QaIssue, QaOptions, QaReport, QaSeverity, Rect,
    check_figure, check_figure_with, list_journal_qa_presets, resolve_journal_qa_spec,
    solve_layout,
};
pub use plotato_render_wgpu::{CpuRasterBackend, RgbaImage, WgpuError};
#[cfg(feature = "wgpu")]
pub use plotato_render_wgpu::{WgpuFastBackend, WgpuQualityBackend};
pub use plotato_style::{
    Color, ColorCycle, Colormap, CvdPairConflict, CvdType, FontWeight, HYPSOMETRIC_COLORMAP_NAMES,
    HatchPattern, JOURNAL_PRESET_NAMES, JournalPreset, LineStyle, MM_PER_INCH, MarkerShape,
    PaletteDef, PaletteKind, PaletteMetrics, SpineVisibility, StyleError, TextAlign, Theme,
    TickDirection, all_palettes, check_palette_cvd, curated_palette_names, is_hypsometric_colormap,
    lookup_palette, parse_color, parse_color_with_cycle, perceptual_delta_e, register_font_bytes,
    register_font_dir, register_font_file, registered_font_paths, simulate_cvd_hex,
    simulate_cvd_rgb, simulate_cvd_rgb_f64, simulate_cvd_rgba_buffer, try_simulate_cvd_hex,
    try_simulate_cvd_rgb, try_simulate_cvd_rgb_f64, try_simulate_cvd_rgba_buffer,
    wcag_contrast_ratio, wcag_contrast_ratio_f64, wcag_contrast_ratio_rgba_f64,
};
pub use plotato_wasm::{EmbedHtmlOptions, HtmlBackend, WasmError};
#[cfg(feature = "polars")]
pub use polars_core;

#[cfg(test)]
mod tests {
    use super::*;

    fn build_multi_subplot_figure() -> Figure {
        let mut fig = subplots(2, 2);
        fig.suptitle("Multi-Subplot Facade Verification")
            .size_in(7.5, 5.5)
            .dpi(120.0)
            .abc("(a)");

        // Subplot 0: Line + Scatter + Legend + explicit limits
        fig.axes(0)
            .plot(
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                &[0.4, 1.9, 1.3, 2.8, 2.5],
                Some("Model"),
            )
            .scatter(&[0.5, 1.5, 2.5, 3.5], &[1.1, 1.6, 2.2, 2.7], Some("Data"))
            .title("Signal & Samples")
            .xlabel("Time (s)")
            .ylabel("Amplitude")
            .xlim(0.0, 4.0)
            .ylim(0.0, 3.5)
            .grid(true)
            .legend(LegendLocation::UpperLeft);

        // Subplot 1: Bar chart
        fig.axes(1)
            .bar(&[0.0, 1.0, 2.0, 3.0], &[2.5, 4.2, 3.1, 5.0], Some("Bars"))
            .title("Bar Comparison")
            .xlabel("Category")
            .ylabel("Count");

        // Subplot 2: Heatmap + Colorbar
        let z = vec![
            0.0, 1.0, 2.0, 3.0, //
            1.0, 2.5, 3.5, 4.0, //
            2.0, 3.5, 5.0, 6.0, //
        ];
        fig.axes(2)
            .heatmap(&z, 3, 4, "Viridis")
            .title("2D Field")
            .xlabel("Col")
            .ylabel("Row")
            .colorbar(Side::Right, "Viridis", 0.0, 6.0, Some("Value"));

        // Subplot 3: Log-scale curve
        fig.axes(3)
            .plot(
                &[1.0, 10.0, 100.0, 1000.0],
                &[1.0, 4.0, 25.0, 120.0],
                Some("Scaling"),
            )
            .xscale(ScaleKind::Log { base: 10.0 })
            .yscale(ScaleKind::Log { base: 10.0 })
            .title("Log-Log Scaling")
            .xlabel("N")
            .ylabel("Cost")
            .legend(LegendLocation::LowerRight);

        fig
    }

    #[test]
    fn multi_subplot_exports_svg_png_pdf_html_typst() {
        let fig = build_multi_subplot_figure();

        // SVG
        let svg = fig.to_svg().expect("to_svg should succeed");
        assert!(svg.starts_with("<svg xmlns=\"http://www.w3.org/2000/svg\""));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert!(svg.contains("Multi-Subplot Facade Verification"));
        assert!(svg.contains("(a)"));

        // PNG (GPU + CPU)
        let png = fig.to_png(100.0).expect("to_png should succeed");
        assert!(png.len() > 200);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        let png_cpu = fig.to_png_cpu(100.0).expect("to_png_cpu should succeed");
        assert!(png_cpu.len() > 200);
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");

        let rgba_cpu = fig.to_rgba_cpu(100.0).expect("to_rgba_cpu should succeed");
        assert!(rgba_cpu.width > 0 && rgba_cpu.height > 0);
        assert_eq!(
            rgba_cpu.pixels.len(),
            (rgba_cpu.width * rgba_cpu.height * 4) as usize
        );

        // PDF
        let pdf = fig.to_pdf().expect("to_pdf should succeed");
        assert!(pdf.len() > 200);
        assert!(pdf.starts_with(b"%PDF-"));

        // Interactive HTML
        let html = fig.to_html().expect("to_html should succeed");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("<svg "));

        // Typst
        let typst = fig.to_typst().expect("to_typst should succeed");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("#mp_label("));
        assert!(typst.contains("Multi-Subplot Facade Verification"));
    }

    #[test]
    fn save_auto_dispatches_all_supported_extensions() {
        let fig = build_multi_subplot_figure();
        let unique = format!(
            "plotato_facade_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let dir = std::env::temp_dir().join(unique);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let svg_path = dir.join("plot.svg");
        let png_path = dir.join("plot.png");
        let pdf_path = dir.join("plot.pdf");
        let html_path = dir.join("plot.html");
        let typ_path = dir.join("plot.typ");

        fig.save(&svg_path).expect("save .svg");
        fig.save(&png_path).expect("save .png");
        fig.save(&pdf_path).expect("save .pdf");
        fig.save(&html_path).expect("save .html");
        fig.save(&typ_path).expect("save .typ");

        assert!(
            std::fs::read_to_string(&svg_path)
                .unwrap()
                .starts_with("<svg ")
        );
        assert_eq!(
            &std::fs::read(&png_path).unwrap()[..8],
            b"\x89PNG\r\n\x1a\n"
        );
        assert!(std::fs::read(&pdf_path).unwrap().starts_with(b"%PDF-"));
        assert!(
            std::fs::read_to_string(&html_path)
                .unwrap()
                .starts_with("<!doctype html>")
        );
        assert!(
            std::fs::read_to_string(&typ_path)
                .unwrap()
                .contains("#set page(")
        );

        // Unsupported extension returns UnsupportedFormat
        let bad_path = dir.join("plot.bmp");
        assert!(matches!(
            fig.save(&bad_path),
            Err(PlotatoError::UnsupportedFormat(_))
        ));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn json_round_trip_and_try_axes_bounds_check() {
        let mut fig = subplots(1, 2);
        assert!(matches!(fig.try_axes(5), Err(PlotatoError::InvalidAxes(5))));
        fig.try_axes(1)
            .unwrap()
            .plot(&[0.0, 1.0], &[2.0, 3.0], Some("Line"))
            .title("Right");

        let json = fig.to_json().expect("to_json");
        let restored = Figure::from_json(&json).expect("from_json");
        assert_eq!(fig, restored);
    }

    #[test]
    fn ternary_and_card_export_across_all_backends() {
        let mut fig = subplots(1, 2);
        fig.size_in(9.0, 4.2);

        fig.axes(0)
            .ternary(TernaryConfig {
                scale: 100.0,
                nticks: 5,
                tlabel: Some("Clay (%)".to_string()),
                llabel: Some("Silt (%)".to_string()),
                rlabel: Some("Sand (%)".to_string()),
                ..TernaryConfig::default()
            })
            .ternary_scatter(
                &[70.0, 35.0, 20.0, 45.0],
                &[20.0, 45.0, 60.0, 25.0],
                &[10.0, 20.0, 20.0, 30.0],
            )
            .ternary_plot(
                &[80.0, 20.0, 20.0, 80.0],
                &[10.0, 70.0, 10.0, 10.0],
                &[10.0, 10.0, 70.0, 10.0],
            )
            .title("Soil Simplex");

        let mut custom_card = CardSpec::new(0.45, 0.55, 0.48, 0.36);
        custom_card.title = Some("Telemetry".to_string());
        custom_card.subtitle = Some("Batch #12".to_string());
        custom_card.body = Some("All five native renderers draw identical cards.".to_string());
        custom_card.footer = Some("p < 0.001".to_string());
        custom_card.accent = Some(Color::from_srgb_u8(0x2b, 0x5b, 0x84));

        fig.axes(1)
            .xlim(0.0, 1.0)
            .ylim(0.0, 1.0)
            .rounded_rect(0.06, 0.12, 0.28, 0.22, 0.04)
            .curved_arrow((0.34, 0.25), (0.45, 0.65), 0.2)
            .card(0.06, 0.52, 0.32, 0.32, "Summary", "Simple card callout")
            .card_spec(custom_card)
            .title("Cards & Geometry");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("<svg"));
        assert!(svg.contains("Clay (%)"));
        assert!(svg.contains("Silt (%)"));
        assert!(svg.contains("Sand (%)"));
        assert!(svg.contains("Telemetry"));
        assert!(svg.contains("Summary"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Telemetry"));
        assert!(typst.contains("Clay (%)"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Telemetry"));
    }

    #[test]
    fn unified_1d_2d_indexing_bracket_access_and_group_broadcasting() {
        let mut fig = subplots(2, 3);

        // 1D flat and 2D (row, col) selectors resolve to the exact same axes
        fig.axes(0).title("TL");
        fig.axes((0, 2)).title("TR");
        fig.axes((1, 0)).title("BL");
        fig.try_axes((1, 2)).expect("valid (1, 2)").title("BR");

        assert_eq!(fig[0].config.title.as_deref(), Some("TL"));
        assert_eq!(fig[(0, 2)].config.title.as_deref(), Some("TR"));
        assert_eq!(fig[3].config.title.as_deref(), Some("BL"));
        assert_eq!(fig[(1, 2)].config.title.as_deref(), Some("BR"));

        // Mutable bracket access updates AxesSpec directly
        fig[(0, 1)].set_title("TM");
        assert_eq!(fig[1].config.title.as_deref(), Some("TM"));

        // Out-of-bounds returns typed errors
        assert!(matches!(
            fig.try_axes((2, 0)),
            Err(PlotatoError::InvalidAxesCell { row: 2, col: 0 })
        ));
        assert!(matches!(
            fig.try_axes((0, 3)),
            Err(PlotatoError::InvalidAxesCell { row: 0, col: 3 })
        ));

        // Row, column, slice, and all_axes broadcasting
        assert_eq!(fig.row(1).len(), 3);
        fig.row(1).xlabel("Time (s)");
        assert_eq!(fig[(0, 0)].config.xlabel, None);
        assert_eq!(fig[(1, 0)].config.xlabel.as_deref(), Some("Time (s)"));
        assert_eq!(fig[(1, 2)].config.xlabel.as_deref(), Some("Time (s)"));

        assert_eq!(fig.col(0).len(), 2);
        fig.col(0).ylabel("Amplitude");
        assert_eq!(fig[(0, 0)].config.ylabel.as_deref(), Some("Amplitude"));
        assert_eq!(fig[(1, 0)].config.ylabel.as_deref(), Some("Amplitude"));
        assert_eq!(fig[(0, 1)].config.ylabel, None);

        fig.axes_slice(0..2).xlim(-1.0, 1.0);
        assert_eq!(fig[0].config.xlim, Some((-1.0, 1.0)));
        assert_eq!(fig[1].config.xlim, Some((-1.0, 1.0)));
        assert_eq!(fig[2].config.xlim, None);

        fig.all_axes().grid(true);
        for i in 0..6 {
            assert_eq!(fig[i].config.grid_x, Some(true));
            assert_eq!(fig[i].config.grid_y, Some(true));
        }

        // Spanning mosaic cell resolves from every covered (row, col) and positional usize
        let mut mosaic_spec = FigureSpec::subplots(2, 2);
        mosaic_spec.axes.remove(1);
        mosaic_spec.axes[0].cell.colspan = 2;
        let mut mosaic = Figure::from_spec(mosaic_spec);
        mosaic.axes((0, 1)).title("Top Span");
        assert_eq!(mosaic[(0, 0)].config.title.as_deref(), Some("Top Span"));
        assert_eq!(mosaic[(0, 1)].config.title.as_deref(), Some("Top Span"));
        assert_eq!(mosaic.row(0).len(), 1);

        // Positional usize indexing works cleanly on mosaic figures with removed cells
        mosaic.axes(1).title("Bottom Left Mosaic");
        mosaic.axes(2).title("Bottom Right Mosaic");
        assert_eq!(mosaic[1].id, 2);
        assert_eq!(
            mosaic[1].config.title.as_deref(),
            Some("Bottom Left Mosaic")
        );
        assert_eq!(mosaic[2].id, 3);
        assert_eq!(
            mosaic[2].config.title.as_deref(),
            Some("Bottom Right Mosaic")
        );
        assert!(matches!(
            mosaic.try_axes(3),
            Err(PlotatoError::InvalidAxes(3))
        ));

        // Explicit ID lookup resolves by axes id (and rejects removed id 1)
        assert!(matches!(
            mosaic.try_axes_by_id(1),
            Err(PlotatoError::InvalidAxes(1))
        ));
        mosaic.axes_by_id(2).xlabel("By ID");
        assert_eq!(mosaic[1].config.xlabel.as_deref(), Some("By ID"));
    }

    #[test]
    fn categorical_beeswarm_grouped_box_and_grouped_violin_export() {
        let mut fig = subplots(1, 3);
        fig.size_in(10.5, 3.6);

        let g0 = [1.0, 1.05, 1.1, 1.12, 1.4, 1.9, 2.1];
        let g1 = [2.0, 2.02, 2.04, 2.1, 2.5, 2.7];
        fig.axes(0)
            .beeswarm(&[("Ctrl", &g0), ("Drug", &g1)], &BeeswarmConfig::default())
            .title("Beeswarm");

        let cats = ["Q1", "Q2", "Q3"];
        let b_a0 = [1.0, 1.5, 2.0, 2.5, 3.0];
        let b_a1 = [1.8, 2.2, 2.7, 3.1, 3.6];
        let b_a2 = [2.4, 2.9, 3.3, 3.8, 4.2];
        let b_b0 = [1.4, 1.9, 2.3, 2.8, 3.4];
        let b_b1 = [2.1, 2.6, 3.0, 3.5, 4.0];
        let b_b2 = [2.7, 3.1, 3.6, 4.1, 4.6];
        let h_a: [&[f64]; 3] = [&b_a0, &b_a1, &b_a2];
        let h_b: [&[f64]; 3] = [&b_b0, &b_b1, &b_b2];

        fig.axes(1)
            .grouped_boxplot(
                &cats,
                &[("Run A", &h_a), ("Run B", &h_b)],
                &GroupedBoxConfig::default(),
            )
            .title("Grouped Box")
            .legend(LegendLocation::UpperLeft);

        fig.axes(2)
            .grouped_violin(
                &cats,
                &[("Run A", &h_a), ("Run B", &h_b)],
                &GroupedViolinConfig::default(),
            )
            .title("Grouped Violin")
            .legend(LegendLocation::UpperLeft);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("Beeswarm"));
        assert!(svg.contains("Grouped Box"));
        assert!(svg.contains("Grouped Violin"));
        assert!(svg.contains("Run A"));
        assert!(svg.contains("Ctrl"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
    }

    #[test]
    fn flow_and_vector_plots_export_svg_pdf_typst_html() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.0, 4.0);

        // 0: Squarified treemap
        fig.axes(0)
            .treemap_config(
                &["Compute", "Storage", "Network", "Cache"],
                [48.0, 26.0, 16.0, 10.0],
                TreemapConfig {
                    show_values: true,
                    ..TreemapConfig::default()
                },
            )
            .title("Treemap");

        // 1: Layered Sankey
        let flows = vec![
            SankeyFlow::new("Budget", "Engineering", 6.0),
            SankeyFlow::new("Budget", "Research", 4.0),
            SankeyFlow::new("Engineering", "Core", 4.0),
            SankeyFlow::new("Engineering", "Tooling", 2.0),
            SankeyFlow::new("Research", "Core", 2.5),
            SankeyFlow::new("Research", "Lab", 1.5),
        ];
        fig.axes(1)
            .sankey_config(
                &flows,
                SankeyConfig {
                    show_flow_labels: true,
                    show_values: true,
                    ..SankeyConfig::default()
                },
            )
            .title("Sankey");

        // 2: Curved quiver vortex
        let n = 10usize;
        let xg: Vec<f64> = (0..n)
            .map(|i| -2.0 + 4.0 * (i as f64) / ((n - 1) as f64))
            .collect();
        let yg = xg.clone();
        let mut u = vec![0.0; n * n];
        let mut v = vec![0.0; n * n];
        for r in 0..n {
            for c in 0..n {
                u[r * n + c] = -yg[r];
                v[r * n + c] = xg[c];
            }
        }
        fig.axes(2)
            .curved_quiver_config(
                &xg,
                &yg,
                &u,
                &v,
                CurvedQuiverConfig {
                    grains: Some((6, 6)),
                    colormap: Some("Viridis".to_string()),
                    ..CurvedQuiverConfig::default()
                },
            )
            .title("Curved Quiver");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Compute"));
        assert!(svg.contains("Budget"));
        assert!(svg.contains("Curved Quiver"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Compute"));
        assert!(typst.contains("Budget"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Compute"));
        assert!(html.contains("Budget"));
    }

    #[test]
    fn figure_to_embed_html_and_to_html_roundtrip() {
        let mut fig = subplots(1, 1);
        fig.suptitle("Embed Facade Check");
        fig.axes(0)
            .plot(&[0.0, 1.0, 2.0], &[1.0, 3.0, 2.0], Some("Signal"))
            .legend(LegendLocation::UpperLeft);

        let full = fig.to_html().expect("to_html");
        assert!(full.starts_with("<!doctype html>"));
        assert!(full.contains("class=\"plotato-embed\""));

        let embed = fig.to_embed_html().expect("to_embed_html");
        assert!(
            embed
                .trim_start()
                .starts_with("<div class=\"plotato-embed\"")
        );
        assert!(!embed.to_ascii_lowercase().contains("<!doctype"));
        assert!(!embed.to_ascii_lowercase().contains("<html"));
        assert!(embed.contains("data-mp-action=\"download-png\""));
    }

    #[test]
    fn raincloud_and_ridgeline_export_svg_pdf_typst_html_and_cpu_png() {
        let mut fig = subplots(1, 2);
        fig.size_in(10.0, 4.2);

        let g0: Vec<f64> = (0..48)
            .map(|i| -1.2 + 2.4 * (i as f64 / 47.0) + ((i * 5) % 4) as f64 * 0.08)
            .collect();
        let g1: Vec<f64> = (0..48)
            .map(|i| 0.4 + 2.8 * (i as f64 / 47.0) + ((i * 7) % 5) as f64 * 0.07)
            .collect();
        let g2: Vec<f64> = (0..48)
            .map(|i| 1.8 + 2.2 * (i as f64 / 47.0) - ((i * 3) % 4) as f64 * 0.09)
            .collect();
        let groups: [(&str, &[f64]); 3] = [("Baseline", &g0), ("Dose A", &g1), ("Dose B", &g2)];

        fig.axes(0)
            .raincloud(
                &groups,
                &RaincloudConfig {
                    horizontal: true,
                    show_means: true,
                    ..RaincloudConfig::default()
                },
            )
            .title("Raincloud Distribution")
            .xlabel("Response");

        fig.axes(1)
            .ridgeline(
                &groups,
                &RidgelineConfig {
                    overlap: 1.5,
                    show_medians: true,
                    colormap: Some("Viridis".to_string()),
                    ..RidgelineConfig::default()
                },
            )
            .title("Ridgeline Density")
            .xlabel("Response");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Raincloud Distribution"));
        assert!(svg.contains("Ridgeline Density"));
        assert!(svg.contains("Baseline"));
        assert!(svg.contains("Dose B"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 500);

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Raincloud Distribution"));
        assert!(typst.contains("Ridgeline Density"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Raincloud Distribution"));

        let png = fig.to_png_cpu(110.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 500);
    }

    #[test]
    fn stat_pub_plots_export_svg_pdf_typst_html_and_png_cpu() {
        let mut fig = subplots(2, 2);
        fig.size_in(10.0, 8.0)
            .suptitle("Statistical Publication Suite")
            .share(ShareMode::None);

        // 0: Volcano
        let fc = [-2.5, -1.6, -0.4, 0.1, 0.7, 1.8, 3.2];
        let pv = [1e-6, 0.008, 0.02, 0.7, 0.2, 0.003, 1e-8];
        let genes = ["TP53", "BRCA1", "ACTB", "GAPDH", "MYC", "EGFR", "HER2"];
        fig.axes(0)
            .volcano(&fc, &pv, Some(&genes), &VolcanoConfig::default())
            .title("Volcano Plot")
            .legend(LegendLocation::UpperLeft);

        // 1: Forest
        let entries = vec![
            ForestEntry::new("Alpha 2021", 1.35, 1.05, 1.72).with_weight(14.0),
            ForestEntry::new("Beta 2022", 1.18, 0.94, 1.48).with_weight(25.0),
            ForestEntry::new("Gamma 2023", 1.56, 1.15, 2.10).with_weight(10.0),
        ];
        fig.axes(1)
            .forest(
                &entries,
                &ForestConfig {
                    null_value: 1.0,
                    show_pooled: true,
                    ..ForestConfig::default()
                },
            )
            .title("Meta-Analysis Forest");

        // 2: Q-Q Plot
        let samples: Vec<f64> = (0..32)
            .map(|i| {
                let p = (i as f64 + 0.5) / 32.0;
                1.5 * norm_ppf(p) + 0.4
            })
            .collect();
        fig.axes(2)
            .qqplot(&samples, &QqPlotConfig::default())
            .title("Normal Q-Q");

        // 3: Bland-Altman
        let m1 = [10.1, 12.4, 14.8, 17.2, 19.5, 21.8, 24.0, 26.3];
        let m2 = [9.7, 12.1, 14.3, 16.5, 19.0, 21.4, 23.2, 25.7];
        fig.axes(3)
            .bland_altman(&m1, &m2, &BlandAltmanConfig::default())
            .title("Bland-Altman");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("HER2"));
        assert!(svg.contains("Alpha 2021"));
        assert!(svg.contains("Theoretical Quantiles"));
        assert!(svg.contains("Mean:"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Volcano Plot"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Meta-Analysis Forest"));

        let png_cpu = fig.to_png_cpu(100.0).expect("to_png_cpu");
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn circular_and_multidim_plots_export_svg_pdf_typst_html_png_cpu() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.5, 4.2);

        // 0: Native Chord Diagram
        let chord_mat = [
            0.0, 5.0, 2.0, 1.0, //
            3.0, 0.0, 4.0, 2.0, //
            1.0, 6.0, 0.0, 3.0, //
            2.0, 1.0, 3.0, 0.0, //
        ];
        fig.axes(0)
            .chord(
                &chord_mat,
                4,
                &["North", "East", "South", "West"],
                &ChordConfig::default(),
            )
            .title("Trade Flows");

        // 1: Parallel Coordinates (curved)
        let cols = ["Sepal L", "Sepal W", "Petal L", "Petal W"];
        let r0 = [5.1, 3.5, 1.4, 0.2];
        let r1 = [4.9, 3.0, 1.4, 0.2];
        let r2 = [7.0, 3.2, 4.7, 1.4];
        let r3 = [6.3, 3.3, 6.0, 2.5];
        let rows: [&[f64]; 4] = [&r0, &r1, &r2, &r3];
        fig.axes(1)
            .parallel_coords(
                &cols,
                &rows,
                &[0, 0, 1, 2],
                &["Setosa", "Versicolor", "Virginica"],
                &ParallelCoordsConfig {
                    curved: true,
                    ..ParallelCoordsConfig::default()
                },
            )
            .title("Iris Parallel")
            .legend(LegendLocation::UpperRight);

        // 2: Radar / Spider Chart
        let s_a = [0.9, 0.75, 0.85, 0.65, 0.8];
        let s_b = [0.65, 0.92, 0.7, 0.9, 0.72];
        fig.axes(2)
            .radar(
                &["Acc", "Speed", "Mem", "Robust", "Scale"],
                &[("Model A", &s_a), ("Model B", &s_b)],
                &RadarConfig::default(),
            )
            .title("Model Profile")
            .legend(LegendLocation::UpperRight);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("North"));
        assert!(svg.contains("Sepal L"));
        assert!(svg.contains("Setosa"));
        assert!(svg.contains("Speed"));
        assert!(svg.contains("Model A"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("North"));
        assert!(typst.contains("Model A"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Trade Flows"));

        let png_cpu = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert!(png_cpu.len() > 200);
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn dynamical_systems_primitives_export_all_backends() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.0, 4.0)
            .suptitle("Dynamical Systems Suite")
            .share(ShareMode::None);

        // 0: Fixed points (all 4 stability kinds + labels + legend)
        let pts = vec![
            FixedPoint::new(-1.0, 0.0, StabilityKind::Stable).with_label("Sink"),
            FixedPoint::new(0.0, 0.0, StabilityKind::Unstable).with_label("Source"),
            FixedPoint::new(1.0, 0.0, StabilityKind::Saddle).with_label("Saddle"),
            FixedPoint::new(2.0, 0.5, StabilityKind::Bifurcation).with_label("Fold"),
        ];
        fig.axes(0)
            .fixed_points(
                &pts,
                &FixedPointsConfig {
                    show_legend: true,
                    ..FixedPointsConfig::default()
                },
            )
            .title("Equilibria")
            .legend(LegendLocation::UpperLeft);

        // 1: Pitchfork / transcritical bifurcation diagram
        let r: Vec<f64> = (-20..=20).map(|i| i as f64 * 0.1).collect();
        let y0 = vec![0.0; r.len()];
        let st0: Vec<bool> = r.iter().map(|&rv| rv < 0.0).collect();
        let r_pos: Vec<f64> = (0..=20).map(|i| i as f64 * 0.1).collect();
        let y_pos: Vec<f64> = r_pos.iter().map(|&rv| rv.sqrt()).collect();
        let y_neg: Vec<f64> = r_pos.iter().map(|&rv| -rv.sqrt()).collect();
        let st_pos = vec![true; r_pos.len()];

        fig.axes(1)
            .bifurcation(&r, &y0, &st0, &BifurcationConfig::default())
            .bifurcation(
                &r_pos,
                &y_pos,
                &st_pos,
                &BifurcationConfig {
                    stable_label: None,
                    unstable_label: None,
                    ..BifurcationConfig::default()
                },
            )
            .bifurcation(
                &r_pos,
                &y_neg,
                &st_pos,
                &BifurcationConfig {
                    stable_label: None,
                    unstable_label: None,
                    ..BifurcationConfig::default()
                },
            )
            .title("Pitchfork Bifurcation")
            .legend(LegendLocation::UpperLeft);

        // 2: Phase-space spiral trajectory with directional arrowheads & endpoints
        let t: Vec<f64> = (0..120).map(|i| i as f64 * 0.08).collect();
        let tx: Vec<f64> = t.iter().map(|&tv| (-0.15 * tv).exp() * tv.cos()).collect();
        let ty: Vec<f64> = t.iter().map(|&tv| (-0.15 * tv).exp() * tv.sin()).collect();
        fig.axes(2)
            .trajectory(
                &tx,
                &ty,
                &TrajectoryConfig {
                    n_arrows: 4,
                    start_marker: true,
                    end_marker: true,
                    label: Some("Spiral".to_string()),
                    ..TrajectoryConfig::default()
                },
            )
            .title("Phase Trajectory")
            .legend(LegendLocation::UpperRight);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Sink"));
        assert!(svg.contains("Saddle"));
        assert!(svg.contains("Fold"));
        assert!(svg.contains("Pitchfork Bifurcation"));
        assert!(svg.contains("Spiral"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        assert!(typst.contains("Equilibria"));
        assert!(typst.contains("Pitchfork Bifurcation"));

        let html = fig.to_html().expect("to_html");
        assert!(html.starts_with("<!doctype html>"));
        assert!(html.contains("Phase Trajectory"));

        let png_cpu = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert!(png_cpu.len() > 200);
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
    }

    // ── Wave 4B UltraPlot Ergonomics & Chrono Tests ──────────────────────────

    #[test]
    fn subaxes_twinx_twiny_panel_and_inset_render_cleanly() {
        let mut fig = subplots(1, 2);
        fig.size_in(9.5, 4.2).share(ShareMode::None);

        // Subplot 0: host + twinx + twiny + extra twinx
        {
            let mut ax0 = fig.axes(0);
            ax0.plot(
                &[0.0, 1.0, 2.0, 3.0],
                &[1.0, 2.5, 2.0, 3.2],
                Some("Primary"),
            )
            .xlabel("X")
            .ylabel("Primary Y")
            .title("Twins & Inset");

            let tx_id = {
                let mut tx = ax0.twinx();
                tx.plot(
                    &[0.0, 1.0, 2.0, 3.0],
                    &[100.0, 220.0, 180.0, 310.0],
                    Some("Right Y"),
                )
                .ylabel("Secondary Y");
                tx.id()
            };
            let ty_id = {
                let mut ty = ax0.twiny();
                ty.plot(
                    &[10.0, 20.0, 30.0, 40.0],
                    &[1.2, 2.1, 2.8, 3.0],
                    Some("Top X"),
                )
                .xlabel("Secondary X");
                ty.id()
            };
            let extra_tx_id = {
                let mut tx2 = ax0.twinx();
                tx2.plot(
                    &[0.0, 1.0, 2.0, 3.0],
                    &[0.1, 0.4, 0.3, 0.9],
                    Some("Extra Twin"),
                );
                tx2.id()
            };
            let inset_id = {
                let mut ins = ax0.inset([0.55, 0.55, 0.38, 0.35], true);
                ins.plot(&[1.0, 1.5, 2.0], &[2.5, 2.25, 2.0], None)
                    .xlim(1.0, 2.0)
                    .ylim(1.8, 2.7);
                ins.id()
            };

            assert_ne!(tx_id, ty_id);
            assert_ne!(tx_id, extra_tx_id);
            assert_ne!(inset_id, extra_tx_id);
        }

        // Subplot 1: host + top and right marginal panels
        {
            let mut ax1 = fig.axes(1);
            ax1.scatter(
                &[0.2, 0.8, 1.4, 2.1, 2.7],
                &[1.1, 2.0, 1.7, 2.9, 2.4],
                Some("Obs"),
            )
            .title("Marginal Panels");

            let top_panel_id = {
                let mut p_top = ax1.panel(Side::Top, 0.55);
                p_top.histogram(&[0.2, 0.8, 1.4, 2.1, 2.7], 4, None);
                p_top.id()
            };
            let right_panel_id = {
                let mut p_right = ax1.panel(Side::Right, 0.55);
                p_right.barh(&[1.0, 2.0, 3.0], &[2.0, 5.0, 3.0], None);
                p_right.id()
            };
            assert_ne!(top_panel_id, right_panel_id);
        }

        assert!(fig.spec().axes[0].twin_x.is_some());
        assert!(fig.spec().axes[0].twin_y.is_some());
        assert_eq!(fig.spec().axes[0].extra_twins.len(), 1);
        assert_eq!(fig.spec().axes[0].insets.len(), 1);
        assert!(fig.spec().axes[0].insets[0].indicate_zoom);
        assert_eq!(fig.spec().axes[1].panels.len(), 2);
        fig.spec().validate().expect("figure spec must validate");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Secondary Y"));
        assert!(svg.contains("Secondary X"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn figure_layout_controls_labels_theme_override_and_spanning_guides() {
        let mut fig = subplots(2, 2);
        fig.size_in(8.0, 6.0)
            .share_x(ShareMode::Col)
            .share_y(ShareMode::Row)
            .wspace(14.0)
            .hspace(12.0)
            .width_ratios([2.0, 1.0])
            .height_ratios([1.0, 1.5])
            .left_labels(["Row A", "Row B"])
            .right_labels(["R1", "R2"])
            .top_labels(["Col 1", "Col 2"])
            .bottom_labels(["B1", "B2"])
            .theme_override(ThemeOverride {
                font_size: Some(9.5),
                axes_grid: Some(true),
                ..ThemeOverride::default()
            });

        assert_eq!(fig.spec().grid.share_x, ShareMode::Col);
        assert_eq!(fig.spec().grid.share_y, ShareMode::Row);
        assert_eq!(fig.spec().grid.wspace_pt, Some(14.0));
        assert_eq!(fig.spec().grid.hspace_pt, Some(12.0));
        assert_eq!(fig.spec().grid.width_ratios, vec![2.0, 1.0]);
        assert_eq!(fig.spec().grid.height_ratios, vec![1.0, 1.5]);
        assert_eq!(fig.spec().grid.left_labels, vec!["Row A", "Row B"]);
        assert_eq!(fig.spec().grid.right_labels, vec!["R1", "R2"]);
        assert_eq!(fig.spec().grid.top_labels, vec!["Col 1", "Col 2"]);
        assert_eq!(fig.spec().grid.bottom_labels, vec!["B1", "B2"]);
        assert_eq!(
            fig.spec()
                .theme_override
                .as_ref()
                .and_then(|ov| ov.font_size),
            Some(9.5)
        );

        // Verify `space` sets both wspace and hspace together
        fig.space(16.0);
        assert_eq!(fig.spec().grid.wspace_pt, Some(16.0));
        assert_eq!(fig.spec().grid.hspace_pt, Some(16.0));

        for i in 0..4 {
            fig.axes(i).plot(
                &[0.0, 1.0, 2.0],
                &[i as f64, i as f64 + 1.0, i as f64 + 0.5],
                Some("Curve"),
            );
        }

        fig.legend(Side::Bottom)
            .legend_span(0, 0, 0, 1, Side::Top)
            .colorbar(Side::Right, "Viridis", 0.0, 10.0, Some("Global"))
            .colorbar_span(
                1,
                1,
                0,
                1,
                Side::Right,
                "Plasma",
                -1.0,
                1.0,
                Some("Bottom Row"),
            );

        assert_eq!(fig.spec().guides.len(), 4);
        fig.spec()
            .validate()
            .expect("spanning guides must validate");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("Row A"));
        assert!(svg.contains("Col 1"));
        assert!(svg.contains("Global"));
        assert!(svg.contains("Bottom Row"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn core_ultraplot_series_errorbar_contour_step_barh_box_violin() {
        let mut fig = subplots(2, 3);
        fig.size_in(11.0, 7.0).share(ShareMode::None);

        // 0: errorbar
        fig.axes(0)
            .errorbar(
                &[1.0, 2.0, 3.0, 4.0],
                &[2.0, 3.1, 2.8, 4.2],
                &[0.2, 0.35, 0.25, 0.4],
                Some("Measurements"),
            )
            .title("Errorbar")
            .legend(LegendLocation::UpperLeft);

        // 1: contour + contourf with ColorbarExtend::Both
        let xs: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
        let ys: [f64; 4] = [0.0, 1.0, 2.0, 3.0];
        let mut zs = Vec::with_capacity(16);
        for &y in &ys {
            for &x in &xs {
                zs.push((x - 1.5).powi(2) + (y - 1.5).powi(2));
            }
        }
        fig.axes(1)
            .contourf(
                &xs,
                &ys,
                &zs,
                4,
                4,
                &[0.5, 1.5, 2.5, 3.5],
                "Viridis",
                ColorbarExtend::Both,
            )
            .contour(&xs, &ys, &zs, 4, 4, &[1.0, 2.0, 3.0], "Inferno")
            .title("Contours");

        // 2: step
        fig.axes(2)
            .step(
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                &[1.0, 3.0, 2.0, 4.0, 3.5],
                StepMode::Post,
                Some("Step Post"),
            )
            .step(
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                &[0.5, 2.0, 1.5, 3.0, 2.5],
                StepMode::Mid,
                Some("Step Mid"),
            )
            .title("Step")
            .legend(LegendLocation::UpperLeft);

        // 3: barh
        fig.axes(3)
            .barh(&[1.0, 2.0, 3.0], &[4.2, 2.8, 5.5], Some("Horizontal"))
            .yticks([1.0, 2.0, 3.0])
            .yticklabels(["Alpha", "Beta", "Gamma"])
            .title("Barh");

        // 4: boxplot_values
        let g1 = [1.0, 1.5, 2.0, 2.2, 2.5, 3.1, 4.5];
        let g2 = [2.0, 2.4, 2.9, 3.2, 3.8, 4.1];
        fig.axes(4)
            .boxplot_values(&[&g1, &g2], &["Ctrl", "Treat"])
            .title("Boxplot");

        // 5: violin_values
        fig.axes(5)
            .violin_values(&[&g1, &g2], &["Ctrl", "Treat"])
            .title("Violin");

        fig.spec().validate().expect("all series must validate");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Errorbar"));
        assert!(svg.contains("Contours"));
        assert!(svg.contains("Alpha"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn formatting_ticks_spines_annotations_and_group_broadcasting() {
        let mut fig = subplots(1, 2);
        fig.size_in(9.0, 4.0).share(ShareMode::None);

        fig.axes(0)
            .plot(
                &[0.0, 1.0, 2.0, 3.0, 4.0],
                &[0.0, 2.0, 1.5, 3.5, 2.5],
                Some("Curve"),
            )
            .xticks([0.0, 2.0, 4.0])
            .xticklabels(["Zero", "Two", "Four"])
            .yticks([0.0, 2.0, 4.0])
            .yticklabels(["Low", "Mid", "High"])
            .text(1.5, 2.8, "Peak Region")
            .annotate("Local Max", (3.0, 3.5), (1.8, 3.8))
            .title("Annotated");

        fig.axes(1)
            .plot(&[0.0, 1.0, 2.0, 3.0], &[1.0, 2.0, 3.0, 4.0], None)
            .title("Broadcast Target");

        fig.all_axes()
            .xlocator(LocatorSpec::MaxN { nbins: 5 })
            .ylocator(LocatorSpec::Multiple {
                base: 1.0,
                offset: 0.0,
            })
            .xformatter(FormatterSpec::Simple {
                precision: Some(1),
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new(),
            })
            .yformatter(FormatterSpec::Percent {
                xmax: 10.0,
                decimals: Some(0),
                symbol: "%".to_string(),
            })
            .invert_x()
            .invert_y()
            .spines(false, false, true, true)
            .aspect(1.0)
            .axhline(2.0, Some("#cc3311"), 1.2)
            .axvline(1.5, Some("C0"), 1.0);

        for i in 0..2 {
            let cfg = &fig[i].config;
            assert!(cfg.invert_x);
            assert!(cfg.invert_y);
            assert_eq!(cfg.aspect, Some(1.0));
            assert_eq!(
                cfg.spines,
                Some(SpineVisibility {
                    top: false,
                    right: false,
                    bottom: true,
                    left: true,
                })
            );
            assert!(cfg.x_locator.is_some());
            assert!(cfg.y_locator.is_some());
            assert!(cfg.x_formatter.is_some());
            assert!(cfg.y_formatter.is_some());
            assert!(
                fig[i]
                    .patches
                    .iter()
                    .any(|p| matches!(p, PatchSpec::HLine { y, .. } if (*y - 2.0).abs() < 1e-9))
            );
            assert!(
                fig[i]
                    .patches
                    .iter()
                    .any(|p| matches!(p, PatchSpec::VLine { x, .. } if (*x - 1.5).abs() < 1e-9))
            );
        }

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("Peak Region"));
        assert!(svg.contains("Local Max"));
        assert!(svg.contains("Four"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn polar_geo_and_3d_projections_render_cleanly() {
        let mut fig = subplots(1, 3);
        fig.size_in(12.0, 4.0).share(ShareMode::None);

        // 0: Polar
        let theta: Vec<f64> = (0..36)
            .map(|i| i as f64 * std::f64::consts::TAU / 35.0)
            .collect();
        let r: Vec<f64> = theta.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
        fig.axes(0)
            .polar(PolarConfig {
                theta0_deg: 90.0,
                theta_dir: -1.0,
                ..PolarConfig::default()
            })
            .plot(&theta, &r, Some("Rose"))
            .title("Polar");

        // 1: Geo
        fig.axes(1)
            .geo(GeoProjection::Robinson)
            .scatter(&[-74.0, 0.0, 139.7], &[40.7, 51.5, 35.7], Some("Cities"))
            .title("Robinson Geo");

        // 2: 3D surface + plot3d + scatter3d (auto-enabling 3D projection)
        let gx: [f64; 3] = [-1.0, 0.0, 1.0];
        let gy: [f64; 3] = [-1.0, 0.0, 1.0];
        let mut gz = Vec::with_capacity(9);
        for &y in &gy {
            for &x in &gx {
                gz.push((x * x + y * y).cos());
            }
        }
        fig.axes(2)
            .surface3d(&gx, &gy, &gz, 3, 3, "Viridis")
            .plot3d(
                &[-1.0, 0.0, 1.0],
                &[0.0, 0.0, 0.0],
                &[0.5, 1.0, 0.5],
                Some("Ridge"),
            )
            .scatter3d(&[0.0], &[0.0], &[1.0], Some("Peak"))
            .title("3D Surface");

        assert!(matches!(fig[0].projection, AxesProjection::Polar));
        assert!(matches!(fig[1].projection, AxesProjection::Geo { .. }));
        assert!(matches!(fig[2].projection, AxesProjection::ThreeD(_)));

        // Explicit camera override via projection_3d
        let cam = Camera3D {
            azim_deg: 45.0,
            elev_deg: 30.0,
            ..Camera3D::default()
        };
        fig.axes(2).projection_3d(cam.clone());
        assert_eq!(fig[2].projection, AxesProjection::ThreeD(cam));

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Polar"));
        assert!(svg.contains("Robinson Geo"));
        assert!(svg.contains("3D Surface"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn heatmap_with_validates_dimensions_and_renders() {
        let mut fig = subplots(1, 1);

        // Length mismatch returns CoreError::DataLengthMismatch
        {
            let mut ax = fig.axes(0);
            let err = ax.heatmap_with(
                &[1.0, 2.0, 3.0],
                2,
                2,
                "Viridis",
                Some(0.0),
                Some(4.0),
                Some([0.0, 2.0, 0.0, 2.0]),
                true,
                Interpolation::Bilinear,
            );
            assert!(matches!(
                err,
                Err(PlotatoError::Core(CoreError::DataLengthMismatch(_)))
            ));
        }

        // Valid data succeeds and preserves all options
        fig.axes(0)
            .heatmap_with(
                &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                2,
                3,
                "Plasma",
                Some(0.0),
                Some(5.0),
                Some([-1.0, 2.0, 0.0, 2.0]),
                true,
                Interpolation::Bilinear,
            )
            .expect("valid heatmap_with should succeed")
            .title("Bilinear Heatmap")
            .colorbar(Side::Right, "Plasma", 0.0, 5.0, Some("Z"));

        match &fig[0].series[0] {
            SeriesSpec::Image {
                nrows,
                ncols,
                vmin,
                vmax,
                extent,
                origin_lower,
                interpolation,
                colormap,
                ..
            } => {
                assert_eq!((*nrows, *ncols), (2, 3));
                assert_eq!((*vmin, *vmax), (Some(0.0), Some(5.0)));
                assert_eq!(*extent, Some([-1.0, 2.0, 0.0, 2.0]));
                assert!(*origin_lower);
                assert_eq!(*interpolation, Interpolation::Bilinear);
                assert_eq!(colormap, "Plasma");
            }
            other => panic!("expected Image series, got {other:?}"),
        }

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("Bilinear Heatmap"));
        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn chrono_dates_and_datetimes_export_svg_and_cpu_png() {
        use chrono::{FixedOffset, NaiveDate, TimeZone, Utc};

        let mut fig = subplots(1, 2);
        fig.size_in(10.0, 4.0).share(ShareMode::None);

        // 0: NaiveDate series + xlim_dates + xdate_format
        let dates = [
            NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
            NaiveDate::from_ymd_opt(2026, 1, 15).unwrap(),
            NaiveDate::from_ymd_opt(2026, 2, 1).unwrap(),
            NaiveDate::from_ymd_opt(2026, 2, 15).unwrap(),
        ];
        fig.axes(0)
            .plot_dates(&dates, &[12.0, 15.5, 14.2, 18.0], Some("Daily Avg"))
            .xlim_dates(
                NaiveDate::from_ymd_opt(2026, 1, 1).unwrap(),
                NaiveDate::from_ymd_opt(2026, 2, 20).unwrap(),
            )
            .xdate_format("%Y-%m-%d", 0)
            .title("NaiveDate Series")
            .ylabel("Temp (C)")
            .legend(LegendLocation::UpperLeft);

        // 1: DateTime<FixedOffset> + DateTime<Utc> + group xdate_format
        let cet = FixedOffset::east_opt(3600).unwrap();
        let times = [
            cet.with_ymd_and_hms(2026, 6, 1, 8, 0, 0).unwrap(),
            cet.with_ymd_and_hms(2026, 6, 1, 12, 0, 0).unwrap(),
            cet.with_ymd_and_hms(2026, 6, 1, 16, 0, 0).unwrap(),
            cet.with_ymd_and_hms(2026, 6, 1, 20, 0, 0).unwrap(),
        ];
        let utc_times = [
            Utc.with_ymd_and_hms(2026, 6, 1, 9, 0, 0).unwrap(),
            Utc.with_ymd_and_hms(2026, 6, 1, 15, 0, 0).unwrap(),
        ];
        fig.axes(1)
            .plot_datetimes(&times, &[20.0, 26.5, 24.0, 19.5], Some("CET"))
            .plot_datetimes(&utc_times, &[22.0, 25.0], Some("UTC"))
            .title("DateTime Series")
            .legend(LegendLocation::UpperRight);

        fig.col(1).xdate_format("%H:%M", 3600);

        assert_eq!(fig[0].config.xscale, ScaleKind::DateTime);
        assert_eq!(fig[1].config.xscale, ScaleKind::DateTime);
        assert_eq!(
            fig[0].config.x_formatter,
            Some(FormatterSpec::DateTime {
                format: Some("%Y-%m-%d".to_string()),
                tz_offset_secs: 0,
            })
        );
        assert_eq!(
            fig[1].config.x_formatter,
            Some(FormatterSpec::DateTime {
                format: Some("%H:%M".to_string()),
                tz_offset_secs: 3600,
            })
        );

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("2026-"));
        assert!(svg.contains(":00"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn facade_xbounds_ybounds_inbounds_and_font_registration() {
        let mut fig = subplots(1, 2);
        fig.size_in(8.0, 3.6).share(ShareMode::None);

        // Subplot 0: Tufte spine clipping with xbounds/ybounds preserving xlim/ylim
        fig.axes(0)
            .plot(&[0.0, 5.0, 10.0], &[0.0, 50.0, 100.0], Some("Full"))
            .xlim(0.0, 10.0)
            .ylim(0.0, 100.0)
            .xticks(vec![0.0, 2.0, 5.0, 8.0, 10.0])
            .yticks(vec![0.0, 20.0, 50.0, 80.0, 100.0])
            .xbounds(2.0, 8.0)
            .ybounds(20.0, 80.0)
            .title("Tufte Spines");

        // Subplot 1: 1D inbounds auto-scaling
        fig.axes(1)
            .plot(
                &[0.0, 2.0, 3.0, 4.0, 10.0],
                &[-500.0, 10.0, 15.0, 20.0, 500.0],
                Some("Slice"),
            )
            .xlim(2.0, 4.0)
            .inbounds(true)
            .title("Inbounds");

        assert_eq!(fig[0].config.x_bounds, Some((2.0, 8.0)));
        assert_eq!(fig[0].config.y_bounds, Some((20.0, 80.0)));
        assert!(fig[1].config.inbounds);

        let layout = solve_layout(fig.spec()).expect("solve_layout");
        assert_eq!(layout.axes[0].x_bounds, (0.0, 10.0));
        assert_eq!(layout.axes[0].y_bounds, (0.0, 100.0));
        assert_eq!(layout.axes[0].spine_x_bounds, Some((2.0, 8.0)));
        assert_eq!(layout.axes[0].spine_y_bounds, Some((20.0, 80.0)));
        assert_eq!(layout.axes[0].x_ticks.major.len(), 3);
        assert_eq!(layout.axes[0].y_ticks.major.len(), 3);

        // Inbounds subplot auto-scales Y strictly to visible [10, 20] (+ 5% margin -> [9.5, 20.5])
        assert!((layout.axes[1].y_bounds.0 - 9.5).abs() < 1e-9);
        assert!((layout.axes[1].y_bounds.1 - 20.5).abs() < 1e-9);

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.contains("<svg"));
        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // Re-exported font registration APIs
        assert!(register_font_file("/nonexistent/plotato_missing_font.ttf").is_err());
        assert_eq!(register_font_bytes("", Vec::new()), 0);
        let empty_dir =
            std::env::temp_dir().join(format!("plotato_facade_empty_fonts_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&empty_dir);
        assert_eq!(register_font_dir(&empty_dir).expect("empty font dir"), 0);
        let _ = std::fs::remove_dir_all(&empty_dir);
        let _paths = registered_font_paths();
    }

    #[test]
    fn geo_choropleth_geodesic_tissot_basemap_north_arrow_scalebar_export() {
        let mut fig = subplots(1, 2);
        fig.size_in(12.0, 4.8)
            .suptitle("Wave-7 Native Geo Suite")
            .share(ShareMode::None);

        // Subplot 0: Country choropleth + Great-circle route + North arrow + Scalebar + Basemap
        {
            let mut ax0 = fig.axes(0);
            ax0.geo(GeoProjection::Robinson)
                .basemap(BasemapPreset::Physical);
            let (vmin, vmax) = ax0
                .choropleth_countries(
                    &[
                        ("USA", 42.0),
                        ("FRA", 68.0),
                        ("DEU", 74.0),
                        ("JPN", 91.0),
                        ("BRA", 35.0),
                        ("AUS", 58.0),
                    ],
                    &ChoroplethConfig {
                        colormap: "Viridis".to_string(),
                        ..ChoroplethConfig::default()
                    },
                )
                .expect("choropleth_countries should succeed");
            assert_eq!((vmin, vmax), (35.0, 91.0));

            let dist_km = ax0
                .great_circle(
                    -74.006,
                    40.7128,
                    139.6917,
                    35.6895,
                    &GreatCircleConfig {
                        arrows: 2,
                        label: Some("NYC -> Tokyo".to_string()),
                        ..GreatCircleConfig::default()
                    },
                )
                .expect("great_circle should succeed");
            assert!(dist_km > 10_000.0 && dist_km < 12_000.0);

            ax0.north_arrow(&NorthArrowConfig::default())
                .expect("north_arrow should succeed");
            let scale_len = ax0
                .geo_scalebar(&GeoScalebarConfig::default())
                .expect("geo_scalebar should succeed");
            assert!(scale_len > 0.0);

            ax0.title("Global Choropleth & Geodesic").colorbar(
                Side::Bottom,
                "Viridis",
                vmin,
                vmax,
                Some("Index"),
            );
        }

        // Subplot 1: Named basemap + GeoJSON choropleth + Tissot's indicatrices + Miles scalebar
        {
            let mut ax1 = fig.axes(1);
            ax1.geo(GeoProjection::Mollweide)
                .basemap_named("voyager")
                .expect("basemap_named should succeed");

            let geojson = r#"{
                "type": "FeatureCollection",
                "features": [
                    {
                        "type": "Feature",
                        "properties": {"metric": 10.0},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[-20, 35], [10, 35], [10, 55], [-20, 55], [-20, 35]]]
                        }
                    },
                    {
                        "type": "Feature",
                        "properties": {"metric": 50.0},
                        "geometry": {
                            "type": "Polygon",
                            "coordinates": [[[10, 35], [40, 35], [40, 55], [10, 55], [10, 35]]]
                        }
                    }
                ]
            }"#;
            let (gmin, gmax) = ax1
                .choropleth_geojson(
                    geojson,
                    "metric",
                    &ChoroplethConfig {
                        colormap: "Plasma".to_string(),
                        ..ChoroplethConfig::default()
                    },
                )
                .expect("choropleth_geojson should succeed");
            assert_eq!((gmin, gmax), (10.0, 50.0));

            let tissot_count = ax1
                .tissot(
                    &[-120.0, 0.0, 120.0],
                    &[-30.0, 0.0, 45.0],
                    600.0,
                    &TissotConfig::default(),
                )
                .expect("tissot should succeed");
            assert!(tissot_count >= 3);

            let mi_len = ax1
                .geo_scalebar(&GeoScalebarConfig {
                    unit: ScalebarUnit::Miles,
                    ..GeoScalebarConfig::default()
                })
                .expect("miles geo_scalebar should succeed");
            assert!(mi_len > 0.0);

            assert!(ax1.basemap_named("nonexistent_preset").is_err());
            ax1.title("GeoJSON & Tissot Indicatrices");
        }

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Global Choropleth"));
        assert!(svg.contains("GeoJSON"));
        assert!(svg.contains("km"));
        assert!(svg.contains("mi"));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(pdf.len() > 1000);

        let png_cpu = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png_cpu[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png_cpu.len() > 1000);
    }

    #[test]
    fn geo_bivariate_cartogram_inset_zoom_and_formats_export() {
        let mut fig = subplots(1, 2);
        fig.size_in(11.0, 4.8);

        // Subplot 0: Bivariate 3x3 country choropleth + diamond legend + Europe inset zoom
        {
            let mut ax0 = fig.axes(0);
            ax0.geo(GeoProjection::Robinson);
            let bres = ax0
                .bivariate_choropleth_countries(
                    &[
                        ("USA", 85.0, 90.0),
                        ("FRA", 75.0, 82.0),
                        ("DEU", 80.0, 86.0),
                        ("BRA", 42.0, 50.0),
                        ("IND", 22.0, 35.0),
                        ("CHN", 60.0, 68.0),
                        ("JPN", 88.0, 95.0),
                    ],
                    &BivariateChoroplethConfig {
                        n_bins: 3,
                        palette: BivariatePalette::StevensBluePink,
                        legend_shape: BivariateLegendShape::Diamond,
                        x_label: "Income".to_string(),
                        y_label: "Education".to_string(),
                        ..BivariateChoroplethConfig::default()
                    },
                )
                .expect("bivariate_choropleth_countries");
            assert_eq!(bres.n_bins, 3);
            let inset_id = ax0
                .geo_inset_zoom(&GeoInsetZoomConfig {
                    title: Some("Europe".to_string()),
                    ..GeoInsetZoomConfig::new([-12.0, 30.0, 35.0, 62.0], [0.66, 0.04, 0.30, 0.34])
                })
                .expect("geo_inset_zoom");
            assert!(inset_id > 0);
            ax0.title("Bivariate Choropleth & Regional Zoom");
        }

        // Subplot 1: TopoJSON Dorling cartogram
        {
            let topo = r#"{
                "type": "Topology",
                "transform": {"scale": [0.1, 0.1], "translate": [0.0, 40.0]},
                "arcs": [
                    [[0, 0], [100, 0]],
                    [[100, 0], [0, 100]],
                    [[100, 100], [-100, 0], [0, -100]],
                    [[100, 0], [100, 0], [0, 100], [-100, 0]]
                ],
                "objects": {
                    "regions": {
                        "type": "GeometryCollection",
                        "geometries": [
                            {"type": "Polygon", "id": "W", "properties": {"pop": 40.0}, "arcs": [[0, 1, 2]]},
                            {"type": "Polygon", "id": "E", "properties": {"pop": 160.0}, "arcs": [[3, -2]]}
                        ]
                    }
                }
            }"#;
            let mut ax1 = fig.axes(1);
            let cres = ax1
                .cartogram_geojson(
                    topo,
                    "pop",
                    None,
                    None,
                    &CartogramConfig {
                        kind: CartogramKind::Dorling,
                        ..CartogramConfig::default()
                    },
                )
                .expect("cartogram_geojson on TopoJSON");
            assert_eq!(cres.circles.len(), 2);
            assert!(cres.max_overlap <= 1e-6);
            ax1.title("TopoJSON Dorling Cartogram");
        }

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(!svg.contains("NaN"));
        assert!(svg.contains("Income"));
        assert!(svg.contains("Education"));
        assert!(svg.contains("Europe"));
        assert!(svg.contains("<line "));

        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));

        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn logicle_scale_and_new_geo_projections_export_all_backends() {
        let mut fig = subplots(1, 2);
        fig.axes(0)
            .plot(
                &[-300.0, 0.0, 100.0, 10_000.0, 200_000.0],
                &[-100.0, 0.0, 500.0, 25_000.0, 150_000.0],
                Some("Cells"),
            )
            .xscale(ScaleKind::logicle_default())
            .yscale(ScaleKind::logicle_default())
            .xlabel("Fluorescence ($F$)")
            .ylabel("Side scatter ($S$)");
        fig.axes(1)
            .geo(GeoProjection::Spilhaus)
            .title("Spilhaus World Ocean");

        let svg = fig.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        let pdf = fig.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        let typst = fig.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        let html = fig.to_html().expect("to_html");
        assert!(html.contains("\"kind\":\"logicle\""));
        let png = fig.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn patchwork_compose_operators_and_grid_export() {
        let mut fig_a = subplots(1, 1);
        fig_a
            .axes(0)
            .plot(&[0.0, 1.0, 2.0], &[1.0, 2.0, 1.5], Some("Model"))
            .title("Panel A")
            .legend(LegendLocation::UpperRight);

        let mut fig_b = subplots(1, 1);
        fig_b
            .axes(0)
            .plot(&[0.0, 1.0, 2.0], &[2.0, 1.0, 2.5], Some("Model"))
            .title("Panel B")
            .legend(LegendLocation::UpperLeft);

        let mut fig_c = subplots(1, 1);
        fig_c
            .axes(0)
            .bar(&[0.0, 1.0, 2.0], &[3.0, 4.5, 2.0], Some("Bars"))
            .title("Panel C");

        let a_before = fig_a.to_svg().expect("a before");
        let plate = ((&fig_a | &fig_b) / &fig_c)
            .try_compose()
            .expect("try_compose");
        let a_after = fig_a.to_svg().expect("a after");
        assert_eq!(a_before, a_after, "composition must be non-destructive");

        // Rust `|` and `/` operators build a `ComposeNode` infallibly and never panic on grid cap
        let over_rows = &subplots(17, 1) | &subplots(19, 1);
        assert!(over_rows.try_compose().is_err());
        let over_cols = &subplots(1, 17) / &subplots(1, 19);
        assert!(over_cols.try_compose().is_err());

        assert_eq!(plate.spec().grid.nrows, 2);
        assert_eq!(plate.spec().grid.ncols, 2);
        assert_eq!(plate.spec().axes.len(), 3);
        assert_eq!(plate.spec().axes[2].cell.colspan, 2);

        let grid_plate = Figure::compose_grid(
            &[vec![Some(&fig_a), None, Some(&fig_b)], vec![Some(&fig_c)]],
            Some(&[2.0, 0.5, 1.0]),
            Some(&[1.0, 1.2]),
            &ComposeOptions::new()
                .with_abc("(a)")
                .with_suptitle("Composed Rust Plate")
                .with_collect_legends(Side::Bottom),
        )
        .expect("compose_grid");

        let svg = grid_plate.to_svg().expect("to_svg");
        assert!(svg.starts_with("<svg "));
        assert!(svg.contains("Composed Rust Plate"));
        assert!(svg.contains("(a)"));
        assert!(svg.contains("Panel A"));
        assert!(svg.contains("Panel C"));

        let pdf = grid_plate.to_pdf().expect("to_pdf");
        assert!(pdf.starts_with(b"%PDF-"));
        let typst = grid_plate.to_typst().expect("to_typst");
        assert!(typst.contains("#set page("));
        let png = grid_plate.to_png_cpu(96.0).expect("to_png_cpu");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn figure_check_and_cvd_png_facade() {
        let mut fig = subplots(1, 1);
        fig.journal_preset("nature", 1.0, None).unwrap();
        fig.axes(0)
            .plot(
                &[0.0, 1.0, 2.0, 3.0],
                &[0.5, 1.5, 1.2, 2.4],
                Some("Control"),
            )
            .plot(&[0.0, 1.0, 2.0, 3.0], &[0.8, 1.1, 1.9, 1.7], Some("Drug"))
            .title("Dose Response")
            .xlabel("Time (s)")
            .ylabel("Signal (mV)")
            .legend(LegendLocation::UpperLeft);

        let report = fig.check_with(&CheckOptions {
            journal: Some("nature".to_string()),
            ..CheckOptions::default()
        });
        assert!(report.ok, "findings: {:?}", report.findings);
        assert_eq!(report.score, 100);

        let report_default = fig.check();
        assert!(report_default.ok);

        assert!(
            fig.try_check_with(&CheckOptions {
                journal: Some("invalid_journal".to_string()),
                ..CheckOptions::default()
            })
            .is_err()
        );

        let png = fig
            .to_cvd_png(CvdType::Deuteranopia, 1.0, 96.0)
            .expect("to_cvd_png");
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png.len() > 200);

        assert!(fig.to_cvd_png(CvdType::Protanopia, -0.1, 96.0).is_err());
        assert!(fig.to_cvd_png(CvdType::Protanopia, 1.2, 96.0).is_err());
        assert!(fig.to_cvd_png(CvdType::Protanopia, f64::NAN, 96.0).is_err());
        assert!(fig.to_cvd_png(CvdType::Protanopia, 1.0, 0.0).is_err());

        // FigureSpec 1.0 round-trip & strict/journal facade helpers
        assert_eq!(fig.spec_version(), "1.0");
        let spec_json = fig.to_spec_json().expect("to_spec_json");
        let rt_fig = Figure::from_spec_json(&spec_json).expect("from_spec_json");
        assert_eq!(rt_fig.spec_version(), "1.0");
        assert!(Figure::spec_schema_json().contains("figure-spec-1.0"));

        let strict_rep = rt_fig.check_journal("nature", true).expect("check_journal");
        assert!(strict_rep.ok, "findings: {:?}", strict_rep.findings);
        assert!(strict_rep.strict);
        assert!(rt_fig.check_strict().ok);
    }
}
