use super::BUILTIN_THEME_NAMES;
use plotato::{BasemapPreset, GeoProjection};
use plotato_core::{
    AxesProjection, BarbFlip, BarbIncrements, Camera3D, FIGURE_SPEC_SCHEMA_VERSION, FigureSpec,
    SeriesSpec,
};
use plotato_grammar::{
    Aes, FacetScales, FacetSpec, GeomSpec, GrammarSpec, LabelsSpec, LayerSpec, SmoothMethod, Table,
    ThemeSpec, compile_grammar,
};
use plotato_layout::list_journal_qa_presets;
use plotato_style::{
    Color, ColorCycle, Colormap, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset, all_palettes,
};
use serde_json::{Value, json};

pub(super) fn topic_series() -> Value {
    json!({
        "topic": "series",
        "schema_version": FIGURE_SPEC_SCHEMA_VERSION,
        "encoding": "Externally-tagged serde enum: { \"<Variant>\": { ...fields } }",
        "variants": [
            {"name": "Line", "key_fields": ["x", "y", "label", "color", "linewidth", "linestyle", "dash_pattern", "dash_offset", "capstyle", "marker", "markersize", "markerfacecolor", "markeredgecolor", "markeredgewidth", "alpha", "step", "zorder", "bounds_override", "exclude_from_bounds"]},
            {"name": "Scatter", "key_fields": ["x", "y", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "marker", "edgecolor", "edgewidth", "alpha", "label", "zorder"]},
            {"name": "Bar", "key_fields": ["positions", "heights", "bottoms", "width", "horizontal", "color", "edgecolor", "edgewidth", "alpha", "label", "category_labels", "hatch", "zorder"]},
            {"name": "Histogram", "key_fields": ["values", "bins", "range", "density", "cumulative", "horizontal", "color", "edgecolor", "alpha", "label", "hatch", "zorder"]},
            {"name": "BoxPlot", "key_fields": ["groups", "positions", "width", "horizontal", "show_fliers", "show_means", "color", "edgecolor", "alpha", "label", "hatch", "zorder"]},
            {"name": "ViolinPlot", "key_fields": ["groups", "positions", "width", "horizontal", "side", "show_box", "show_median", "color", "edgecolor", "alpha", "label", "zorder"]},
            {"name": "FillBetween", "key_fields": ["x", "y1", "y2", "color", "alpha", "edgecolor", "edgewidth", "label", "hatch", "zorder"]},
            {"name": "ErrorBar", "key_fields": ["x", "y", "xerr", "yerr", "xerr_low", "yerr_low", "color", "ecolor", "linewidth", "elinewidth", "capsize", "capthick", "marker", "markersize", "alpha", "label", "zorder"]},
            {"name": "Image", "key_fields": ["data", "nrows", "ncols", "extent", "colormap", "vmin", "vmax", "origin_lower", "interpolation", "alpha", "label", "zorder"]},
            {"name": "GeoRaster", "key_fields": ["values", "rgba", "nrows", "ncols", "x_bounds", "y_bounds", "colormap", "vmin", "vmax", "interpolation", "alpha", "label", "zorder", "source_crs", "affine"]},
            {"name": "QuadMesh", "key_fields": ["x_edges", "y_edges", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"]},
            {"name": "GeoMesh", "key_fields": ["lons", "lats", "cell_offsets", "values", "colormap", "vmin", "vmax", "alpha", "edgecolor", "linewidth", "label", "zorder"]},
            {"name": "Contour", "key_fields": ["x", "y", "z", "nrows", "ncols", "levels", "filled", "extend", "colormap", "vmin", "vmax", "linewidth", "linestyles", "alpha", "label", "zorder"]},
            {"name": "Quiver", "key_fields": ["x", "y", "u", "v", "color", "scale", "linewidth", "head_length", "head_width", "alpha", "label", "zorder"]},
            {"name": "Surface3D", "key_fields": ["x", "y", "z", "nrows", "ncols", "colormap", "vmin", "vmax", "wireframe", "alpha", "label", "vertex_colors"]},
            {"name": "Scatter3D", "key_fields": ["x", "y", "z", "sizes", "color", "c_values", "colormap", "vmin", "vmax", "alpha", "label"]},
            {"name": "Line3D", "key_fields": ["x", "y", "z", "color", "linewidth", "alpha", "label"]},
            {"name": "Mesh3D", "key_fields": ["vertices", "indices", "vertex_colors", "face_color", "alpha", "label"]},
            {"name": "HexBin", "key_fields": ["x", "y", "gridsize", "colormap", "vmin", "vmax", "norm", "alpha", "label", "zorder"]},
            {"name": "Stem", "key_fields": ["x", "y", "baseline", "line_color", "marker_color", "linewidth", "markersize", "alpha", "label", "zorder"]},
            {"name": "Pie", "key_fields": ["values", "labels", "colors", "explode", "start_angle_deg", "show_pct", "alpha", "zorder"]},
            {"name": "StreamPlot", "key_fields": ["x", "y", "u", "v", "nrows", "ncols", "density", "color", "colormap", "linewidth", "arrow_size", "alpha", "label", "zorder", "vmin", "vmax", "linewidth_range", "linewidth_field"]},
            {"name": "Barbs", "key_fields": ["x", "y", "u", "v", "color", "length_pt", "linewidth", "alpha", "label", "zorder", "increments", "flip_barb", "c_values", "colormap", "vmin", "vmax"]},
            {"name": "TriColor", "key_fields": ["x", "y", "z", "triangles", "colormap", "vmin", "vmax", "edgecolor", "edgewidth", "alpha", "label", "zorder"]},
            {"name": "TriContour", "key_fields": ["x", "y", "z", "triangles", "levels", "filled", "colormap", "vmin", "vmax", "linewidth", "alpha", "label", "zorder"]},
            {
                "name": "Layer",
                "key_fields": ["kind", "positions", "indices", "normals", "color", "shading", "wireframe", "common"],
                "layer_kinds": [
                    {"kind": "mesh", "fields": ["positions", "indices", "normals", "color", "shading", "wireframe", "common"]},
                    {"kind": "points", "fields": ["positions", "color", "radius_pt", "radii_pt", "common"]},
                    {"kind": "volume", "fields": ["data", "map", "opacity", "mode", "quality", "common"]},
                    {"kind": "isosurface", "fields": ["data", "levels", "color", "shading", "common"]},
                    {"kind": "cube", "fields": ["data", "dims", "extent", "view", "map", "interpolation", "common"]}
                ],
                "notes": "Unified v0.8.0 3D and multidimensional layer specification (Mesh, Points, Volume3D, Isosurface3D, ImageCube). Large float/index arrays serialize as base64 little-endian f32/u32 or JSON number/null arrays."
            }
        ],
        "marker_shapes": [
            {"json": "None", "aliases": ["", "none"], "stroke_only": false},
            {"json": "Circle", "aliases": ["o", "circle"], "stroke_only": false},
            {"json": "Square", "aliases": ["s", "square"], "stroke_only": false},
            {"json": "TriangleUp", "aliases": ["^", "triangle_up"], "stroke_only": false},
            {"json": "TriangleDown", "aliases": ["v", "triangle_down"], "stroke_only": false},
            {"json": "TriangleRight", "aliases": [">", "triangle_right"], "stroke_only": false},
            {"json": "TriangleLeft", "aliases": ["<", "triangle_left"], "stroke_only": false},
            {"json": "Diamond", "aliases": ["D", "d", "diamond"], "stroke_only": false},
            {"json": "Plus", "aliases": ["+", "plus"], "stroke_only": true},
            {"json": "PlusFilled", "aliases": ["P", "plus_filled"], "stroke_only": false},
            {"json": "Cross", "aliases": ["x", "cross"], "stroke_only": true},
            {"json": "XFilled", "aliases": ["X", "x_filled"], "stroke_only": false},
            {"json": "Star", "aliases": ["*", "star"], "stroke_only": false},
            {"json": "Pentagon", "aliases": ["p", "pentagon"], "stroke_only": false},
            {"json": "Hexagon", "aliases": ["h", "H", "hexagon"], "stroke_only": false},
            {"json": "Octagon", "aliases": ["8", "octagon"], "stroke_only": false},
            {"json": "Point", "aliases": [".", "point"], "stroke_only": false},
            {"json": "Pixel", "aliases": [",", "pixel"], "stroke_only": false},
            {"json": "HalfCircleLeft", "aliases": ["half", "half_circle_left"], "stroke_only": false},
            {"json": "HLine", "aliases": ["_", "hline", "h_line", "h-line"], "stroke_only": true},
            {"json": "VLine", "aliases": ["|", "vline", "v_line", "v-line"], "stroke_only": true},
            {"json": "TriDown", "aliases": ["1", "tri_down"], "stroke_only": true},
            {"json": "TriUp", "aliases": ["2", "tri_up"], "stroke_only": true},
            {"json": "TriLeft", "aliases": ["3", "tri_left"], "stroke_only": true},
            {"json": "TriRight", "aliases": ["4", "tri_right"], "stroke_only": true}
        ],
        "color_format": {"r": 0.0, "g": 0.447, "b": 0.698, "a": 1.0}
    })
}

pub(super) fn topic_scales() -> Value {
    json!({
        "topic": "scales",
        "variants": [
            {"name": "Linear", "json": "Linear", "domain": "(-inf, +inf)"},
            {"name": "Log", "json": {"Log": {"base": 10.0}}, "domain": "(0, +inf)"},
            {"name": "Symlog", "json": {"Symlog": {"linthresh": 1.0, "linscale": 1.0, "base": 10.0}}, "domain": "(-inf, +inf)"},
            {"name": "Categorical", "json": {"Categorical": ["A", "B", "C"]}, "domain": "discrete"},
            {"name": "DateTime", "json": "DateTime", "domain": "Unix timestamps in UTC seconds"},
            {"name": "Logit", "json": "Logit", "domain": "(0, 1)"},
            {"name": "Power", "json": {"Power": {"gamma": 0.5, "inverse": false}}, "domain": "(-inf, +inf)"},
            {"name": "Inverse", "json": "Inverse", "domain": "(0, +inf)"},
            {"name": "SineLat", "json": "SineLat", "domain": "[-90, 90] deg"},
            {"name": "MercatorLat", "json": {"MercatorLat": {"thresh": 85.0}}, "domain": "(-thresh, +thresh) deg"},
            {"name": "Exp", "json": {"Exp": {"a": std::f64::consts::E, "b": 1.0, "c": 1.0, "inverse": false}}, "domain": "(-inf, +inf)"},
            {"name": "Cutoff", "json": {"Cutoff": {"thresholds": [10.0, 100.0], "scales": [1.0, 0.2, 1.0]}}, "domain": "piecewise"},
            {"name": "Asinh", "json": {"Asinh": {"linear_width": 1.0}}, "domain": "(-inf, +inf)"},
            {"name": "Logicle", "json": {"Logicle": {"t": 262144.0, "w": 0.5, "m": 4.5, "a": 0.0}}, "domain": "biexponential flow cytometry"}
        ]
    })
}

pub(super) fn topic_themes() -> Value {
    json!({
        "topic": "themes",
        "builtin_themes": BUILTIN_THEME_NAMES,
        "theme_aliases": {"default": "ultraplot", "minimal": "nature_minimal"},
        "builtin_color_cycles": ColorCycle::builtin_names(),
        "theme_override_fields": [
            "font_size", "title_size", "label_size", "tick_label_size", "axes_linewidth",
            "axes_edgecolor", "axes_facecolor", "figure_facecolor", "grid_color", "grid_alpha",
            "grid_linewidth", "grid_minor_alpha", "grid_linestyle", "title_weight", "title_color",
            "label_pad", "suptitle_size", "suptitle_weight", "suptitle_pad", "suptitle_color", "abc_size",
            "abc_weight", "abc_color", "line_width", "tick_major_size", "tick_minor_size",
            "tick_minor_visible", "tick_direction", "legend_frameon", "legend_font_size",
            "colorbar_width_pt", "colorbar_pad_em", "font_family", "spines_top", "spines_right",
            "spines_bottom", "spines_left", "axes_grid", "axes_grid_minor", "cycle",
            "cmap_sequential", "cmap_diverging"
        ]
    })
}

pub(super) fn topic_journals() -> Value {
    let presets: Vec<Value> = JournalPreset::available_names()
        .iter()
        .filter_map(|name| JournalPreset::from_name(name))
        .map(|p| {
            json!({
                "name": p.name,
                "display_name": p.display_name,
                "col1_mm": p.col1_mm,
                "col15_mm": p.col15_mm,
                "col2_mm": p.col2_mm,
                "font_family": p.font_family,
                "font_size_pt": p.font_size,
                "dpi": p.dpi
            })
        })
        .collect();

    let qa_presets = list_journal_qa_presets();

    json!({
        "topic": "journals",
        "presets": presets,
        "qa_presets": qa_presets,
        "lint_extra_journals": [
            {"name": "elsevier", "col1_mm": 90.0, "col15_mm": 140.0, "col2_mm": 190.0, "max_height_mm": 240.0, "min_font_pt": 6.0},
            {"name": "agu", "col1_mm": 95.0, "col15_mm": null, "col2_mm": 190.0, "max_height_mm": 230.0, "min_font_pt": 6.0},
            {"name": "a4", "col1_mm": 89.0, "col15_mm": 170.0, "col2_mm": 210.0, "max_height_mm": 297.0, "min_font_pt": 6.0},
            {"name": "single_col", "col1_mm": 89.0, "col15_mm": null, "col2_mm": 89.0, "max_height_mm": 230.0, "min_font_pt": 6.0},
            {"name": "double_col", "col1_mm": 180.0, "col15_mm": null, "col2_mm": 180.0, "max_height_mm": 240.0, "min_font_pt": 6.0}
        ]
    })
}

pub(super) fn topic_colormaps(limit: usize) -> Value {
    let all = Colormap::builtin_names();
    let sample: Vec<&str> = all.iter().copied().take(limit).collect();
    json!({
        "topic": "colormaps",
        "total": all.len(),
        "returned": sample.len(),
        "modifiers": {
            "_r": "Reverse colormap LUT (case-insensitive)",
            "_s": "180-degree cyclic shift (for cyclic colormaps like twilight_s, phase_s)"
        },
        "recommended_cvd_safe": [
            "Viridis", "Cividis", "Inferno", "Plasma", "Magma", "Fire", "BuRd", "PuOr", "twilight",
            "wada_sunset", "wada_fjord", "wada_terra", "editorial_earth", "editorial_slate",
            "editorial_diverging"
        ],
        "hypsometric_sea_level": HYPSOMETRIC_COLORMAP_NAMES,
        "names": sample
    })
}

pub(super) fn sample_palette_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((4.2, 3.0));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    ax.config.title = Some("Elevation Hypsometry".to_string());
    ax.config.xlabel = Some("East ($x$)".to_string());
    ax.config.ylabel = Some("North ($y$)".to_string());
    ax.series.push(SeriesSpec::Image {
        data: vec![-1200.0, -300.0, 200.0, 1800.0],
        nrows: 2,
        ncols: 2,
        extent: Some([0.0, 10.0, 0.0, 10.0]),
        colormap: "topo_hypsometric".to_string(),
        vmin: Some(-1500.0),
        vmax: Some(2500.0),
        origin_lower: true,
        interpolation: plotato_core::Interpolation::Bilinear,
        alpha: 1.0,
        label: Some("Elevation (m)".to_string()),
        zorder: 1,
    });
    spec
}

pub(super) fn topic_palettes() -> Value {
    let wada: Vec<Value> = all_palettes()
        .iter()
        .filter(|p| p.collection == "sanzo_wada")
        .map(|p| {
            let m = p.metrics();
            json!({
                "name": p.name,
                "display_name": p.display_name,
                "kind": p.kind.as_str(),
                "description": p.description,
                "hex_colors": p.hex_colors(),
                "colorblind_safe": m.colorblind_safe
            })
        })
        .collect();

    let editorial: Vec<Value> = all_palettes()
        .iter()
        .filter(|p| p.collection == "editorial")
        .map(|p| {
            let m = p.metrics();
            json!({
                "name": p.name,
                "display_name": p.display_name,
                "kind": p.kind.as_str(),
                "description": p.description,
                "hex_colors": p.hex_colors(),
                "colorblind_safe": m.colorblind_safe
            })
        })
        .collect();

    let hypsometric = vec![
        json!({
            "name": "topo_hypsometric",
            "sea_level_split_lut": "0..=127 bathymetry (< 0 m), 128..=255 land (>= 0 m)",
            "description": "Classic physical atlas hypsometric tint from abyssal navy through coastal sage and piedmont ochre to glacial white."
        }),
        json!({
            "name": "swiss_relief",
            "sea_level_split_lut": "0..=127 bathymetry (< 0 m), 128..=255 land (>= 0 m)",
            "description": "Imhof/Swiss pastel-natural relief palette calibrated to remain luminous under multi-directional hillshading."
        }),
        json!({
            "name": "ocean_bathy",
            "sea_level_split_lut": "0..=127 bathymetry (< 0 m), 128..=255 land (>= 0 m)",
            "description": "High-dynamic-range bathymetry emphasizing trenches, seamounts, and shelves beside restrained coastal topography."
        }),
        json!({
            "name": "etopo_editorial",
            "sea_level_split_lut": "0..=127 bathymetry (< 0 m), 128..=255 land (>= 0 m)",
            "description": "Balanced editorial ETOPO-inspired publication cartography palette across ocean basins, plains, and alpine peaks."
        }),
    ];

    let example_val = serde_json::to_value(sample_palette_spec()).unwrap_or_else(|_| json!({}));

    json!({
        "topic": "palettes",
        "usage": "Every wada_* and editorial_* palette works as both a discrete color cycle and a 256-entry colormap (with _r reversal). Pair split hypsometric colormaps with ColorNorm::SeaLevel { sea_level: 0.0 } for crisp 0 m shoreline transitions.",
        "counts": {
            "sanzo_wada": wada.len(),
            "editorial": editorial.len(),
            "hypsometric_sea_level": hypsometric.len()
        },
        "sanzo_wada": wada,
        "editorial": editorial,
        "hypsometric_sea_level": hypsometric,
        "builtin_themes": BUILTIN_THEME_NAMES,
        "example_figure_spec": example_val
    })
}

pub(super) fn sample_geo_mesh_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((6.0, 3.4));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    let mut proj = AxesProjection::geo(GeoProjection::Robinson);
    proj.apply_basemap(BasemapPreset::Physical);
    if let AxesProjection::Geo {
        ref mut show_labels,
        ref mut lon_step,
        ref mut lat_step,
        ref mut rotate_labels,
        ..
    } = proj
    {
        *show_labels = true;
        *lon_step = Some(60.0);
        *lat_step = Some(30.0);
        *rotate_labels = true;
    }
    ax.projection = proj;
    ax.config.title = Some("Spherical GeoMesh with Curved Graticules".to_string());
    ax.series.push(SeriesSpec::GeoMesh {
        lons: vec![-20.0, 20.0, 20.0, -20.0, 20.0, 60.0, 60.0, 20.0],
        lats: vec![10.0, 10.0, 45.0, 45.0, 10.0, 10.0, 45.0, 45.0],
        cell_offsets: vec![0, 4, 8],
        values: vec![288.5, 294.2],
        colormap: "wada_sunset".to_string(),
        vmin: Some(280.0),
        vmax: Some(305.0),
        alpha: 0.85,
        edgecolor: Some(Color::from_srgb_u8(0x22, 0x28, 0x31)),
        linewidth: Some(0.5),
        label: Some("Surface Temperature (K)".to_string()),
        zorder: 3,
    });
    spec
}

pub(super) fn sample_geo_barbs_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((5.5, 3.2));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    let mut proj = AxesProjection::geo(GeoProjection::PlateCarree);
    proj.apply_basemap(BasemapPreset::Ocean);
    if let AxesProjection::Geo {
        ref mut lonlim,
        ref mut latlim,
        ref mut show_labels,
        ..
    } = proj
    {
        *lonlim = Some((-80.0, 20.0));
        *latlim = Some((15.0, 65.0));
        *show_labels = true;
    }
    ax.projection = proj;
    ax.config.title = Some("North Atlantic WMO Wind Barbs".to_string());
    ax.series.push(SeriesSpec::Barbs {
        x: vec![-60.0, -40.0, -20.0, 0.0],
        y: vec![30.0, 40.0, 45.0, 50.0],
        u: vec![18.0, 28.0, 35.0, 22.0],
        v: vec![8.0, 12.0, -6.0, 10.0],
        color: Color::from_srgb_u8(0x16, 0x4a, 0x86),
        length_pt: 12.0,
        linewidth: 0.9,
        alpha: 0.95,
        label: Some("Wind (kt)".to_string()),
        zorder: 4,
        increments: Some(BarbIncrements::default()),
        flip_barb: Some(BarbFlip::Auto),
        c_values: Some(vec![19.7, 30.5, 35.5, 24.2]),
        colormap: Some("wada_fjord".to_string()),
        vmin: Some(0.0),
        vmax: Some(50.0),
    });
    spec
}

pub(super) fn sample_draped_relief_3d_spec() -> FigureSpec {
    let mut spec = FigureSpec::subplots(1, 1);
    spec.size_in = Some((4.8, 3.8));
    spec.dpi = 150.0;
    let ax = &mut spec.axes[0];
    ax.projection = AxesProjection::ThreeD(Camera3D::default());
    ax.config.title = Some("3D Draped Elevation Relief".to_string());
    ax.config.xlabel = Some("East ($x$)".to_string());
    ax.config.ylabel = Some("North ($y$)".to_string());
    ax.series.push(SeriesSpec::Surface3D {
        x: vec![0.0, 1.0, 0.0, 1.0],
        y: vec![0.0, 0.0, 1.0, 1.0],
        z: vec![-400.0, 150.0, 250.0, 1400.0],
        nrows: 2,
        ncols: 2,
        colormap: "topo_hypsometric".to_string(),
        vmin: Some(-500.0),
        vmax: Some(1500.0),
        wireframe: false,
        alpha: 1.0,
        label: Some("Elevation (m)".to_string()),
        vertex_colors: Some(vec![
            Color::from_srgb_u8(0x1e, 0x60, 0x91),
            Color::from_srgb_u8(0x7a, 0xa3, 0x56),
            Color::from_srgb_u8(0xb7, 0xc0, 0x72),
            Color::from_srgb_u8(0xf0, 0xf2, 0xf5),
        ]),
    });
    spec
}

pub(super) fn topic_geo() -> Value {
    let basemaps: Vec<&str> = BasemapPreset::all()
        .iter()
        .map(|b| b.canonical_name())
        .collect();

    json!({
        "topic": "geo",
        "projections": [
            "PlateCarree", "Mercator", "Robinson", "Mollweide", "Orthographic",
            "EqualEarth", "Hammer", "Aitoff", "Sinusoidal", "EckertI", "EckertII",
            "EckertIII", "EckertIV", "KavrayskiyVII", "WinkelTripel",
            "NorthPolarStereo", "SouthPolarStereo", "NorthPolarAeqd", "SouthPolarAeqd",
            "NorthPolarLaea", "SouthPolarLaea", "NorthPolarGnomonic", "SouthPolarGnomonic",
            "LambertConformal", "AlbersEqualArea", "LambertAzimuthalEqualArea",
            "AzimuthalEquidistant", "Stereographic", "Gnomonic", "TransverseMercator",
            "Miller", "EquidistantConic", "Geostationary", "RotatedPole",
            "InterruptedGoodeHomolosine", "UTM", "NearsidePerspective", "Spilhaus"
        ],
        "basemap_presets": basemaps,
        "input_crs": ["Geographic", "WebMercator", "Utm { zone, south }", "PolarStereographic { south, central_meridian, standard_parallel }"],
        "capabilities": {
            "cyclic_and_antimeridian": {
                "summary": "Automatic cyclic [0, 360] longitude wrapping and geodesic antimeridian/pole splitting for lines, polygons, and grids.",
                "apis": [
                    "add_cyclic_1d", "add_cyclic_2d", "prepare_geo_grid_1d", "prepare_geo_quadmesh_strips",
                    "split_polygon_antimeridian", "split_polyline_geodesic", "detect_enclosed_pole"
                ]
            },
            "curved_graticules_and_labels": {
                "summary": "Curved map boundary graticule intersections with collision-free edge labels and optional tangent rotation.",
                "axes_projection_geo_fields": [
                    "show_graticules", "show_minor_graticules", "lon_step", "lat_step",
                    "lon_lines", "lat_lines", "show_labels", "show_lon_labels", "show_lat_labels",
                    "lon_label_sides", "lat_label_sides", "rotate_labels", "dms",
                    "round_boundary", "center_lon", "lonlim", "latlim", "boundinglat"
                ]
            },
            "curvilinear_and_spherical_meshes": {
                "summary": "Curvilinear 2D quads, unstructured ICON/MPAS/H3 spherical polygon meshes, HEALPix RING/NEST tessellations, and CRS-aware geo_imshow rasters.",
                "series_variants": ["QuadMesh", "GeoMesh", "GeoRaster"],
                "geo_mesh_layout": "CSR flat vertex arrays (lons, lats, cell_offsets, values); supports HEALPix RING/NEST, ICON triangles, MPAS Voronoi cells, and H3 hexagons."
            },
            "vectors_barbs_and_streamlines": {
                "summary": "WMO wind barbs (5/10/50 kt flags, hemisphere-aware BarbFlip::Auto, scalar coloring), Jacobian geodesic vector transforms, and pole-safe spherical RK4 streamlines.",
                "series_variants": ["Barbs", "Quiver", "StreamPlot"],
                "barbs_fields": ["increments", "flip_barb", "c_values", "colormap", "vmin", "vmax"],
                "streamplot_fields": ["density", "colormap", "vmin", "vmax", "linewidth_range", "linewidth_field"]
            },
            "hillshading_hypsometry_and_3d_relief": {
                "summary": "Pure-Rust Horn (1981) and Swiss multi-directional terrain hillshading (Hsv/Overlay/Soft/Multiply), split sea-level hypsometry via ColorNorm::SeaLevel, and 3D draped relief via Surface3D vertex_colors.",
                "blend_modes": ["Hsv", "Overlay", "Soft", "Multiply"],
                "hypsometric_colormaps": HYPSOMETRIC_COLORMAP_NAMES,
                "sea_level_norm": {"SeaLevel": {"sea_level": 0.0}}
            },
            "bivariate_cartograms_insets_and_formats": {
                "summary": "Bivariate choropleths (3x3/4x4 with square or 45-deg diamond inset legend), Dorling force-directed circle and Gastner-Newman 2D-DCT contiguous cartograms, regional inset zoom callouts with curved ROI boxes and leader lines, Natural Earth 110m bundled + 50m/10m cached layers, and pure-Rust TopoJSON, GeoTIFF, and WKB loaders.",
                "bivariate_palettes": ["stevens_blue_pink", "joshua_teal_purple", "brown_teal"],
                "cartogram_kinds": ["dorling", "contiguous"],
                "natural_earth_resolutions": ["110m (bundled offline)", "50m (cached)", "10m (cached)"],
                "geospatial_loaders": ["GeoJSON", "TopoJSON", "GeoTIFF", "WKB"]
            }
        },
        "examples": {
            "graticule_geo_mesh": serde_json::to_value(sample_geo_mesh_spec()).unwrap_or_else(|_| json!({})),
            "wind_barbs_map": serde_json::to_value(sample_geo_barbs_spec()).unwrap_or_else(|_| json!({})),
            "draped_relief_3d": serde_json::to_value(sample_draped_relief_3d_spec()).unwrap_or_else(|_| json!({}))
        }
    })
}

pub(super) fn sample_grammar_spec_and_data() -> (GrammarSpec, Value) {
    let grammar = GrammarSpec {
        aes: Aes::new().x("x").y("y").color("group"),
        layers: vec![
            LayerSpec {
                geom: GeomSpec::Point {
                    size: Some(26.0),
                    marker: None,
                    alpha: Some(0.9),
                    color: None,
                    edgecolor: None,
                },
                aes: None,
                label: None,
            },
            LayerSpec {
                geom: GeomSpec::Smooth {
                    method: SmoothMethod::Ols,
                    se: true,
                    linewidth: Some(1.6),
                    alpha: Some(0.9),
                    color: None,
                },
                aes: None,
                label: None,
            },
        ],
        facet: FacetSpec::Wrap {
            by: "panel".to_string(),
            ncol: Some(2),
            scales: FacetScales::Fixed,
            order: None,
        },
        scales: Default::default(),
        labels: LabelsSpec {
            title: Some("Declarative Grammar Response".to_string()),
            xlabel: Some("Dose ($x$)".to_string()),
            ylabel: Some("Response ($y$)".to_string()),
            color: Some("Group".to_string()),
            shape: None,
        },
        theme: ThemeSpec {
            name: Some("ultraplot".to_string()),
            size_in: Some((5.6, 2.8)),
            dpi: Some(150.0),
            abc: Some("(a)".to_string()),
            ..ThemeSpec::default()
        },
        data: None,
    };

    let data = json!({
        "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        "y": [1.2, 2.1, 2.9, 4.1, 1.8, 3.1, 4.3, 5.7, 0.9, 1.6, 2.4, 3.2, 1.5, 2.6, 3.9, 5.0],
        "group": [
            "Control", "Control", "Control", "Control",
            "Treated", "Treated", "Treated", "Treated",
            "Control", "Control", "Control", "Control",
            "Treated", "Treated", "Treated", "Treated"
        ],
        "panel": [
            "Cohort A", "Cohort A", "Cohort A", "Cohort A",
            "Cohort A", "Cohort A", "Cohort A", "Cohort A",
            "Cohort B", "Cohort B", "Cohort B", "Cohort B",
            "Cohort B", "Cohort B", "Cohort B", "Cohort B"
        ]
    });

    (grammar, data)
}

pub(super) fn topic_grammar() -> Value {
    let (grammar, data) = sample_grammar_spec_and_data();
    let compiled_example = Table::from_json_value(&data)
        .and_then(|t| compile_grammar(&t, &grammar))
        .ok()
        .and_then(|spec| serde_json::to_value(spec).ok())
        .unwrap_or_else(|| json!({}));

    json!({
        "topic": "grammar",
        "tool": "plotato_render_grammar",
        "description": "Arrow-compatible columnar Grammar of Graphics compiler supporting shared global scales, FacetGrid/FacetWrap panels, statistical smoothers, and direct native Rust rendering.",
        "aes_channels": ["x", "y", "color (alias hue)", "size", "shape", "group", "ymin", "ymax", "label"],
        "geoms": [
            {"geom": "point", "fields": ["size", "marker", "alpha", "color", "edgecolor"]},
            {"geom": "line", "fields": ["linewidth", "linestyle", "marker", "alpha", "color", "sort_x"]},
            {"geom": "bar", "fields": ["width", "position (identity|dodge|stack)", "horizontal", "alpha", "color", "edgecolor"]},
            {"geom": "area", "fields": ["position (identity|dodge|stack)", "alpha", "color", "outline"]},
            {"geom": "ribbon", "fields": ["alpha", "color", "edgecolor"]},
            {"geom": "hist", "fields": ["bins", "density", "cumulative", "alpha", "color", "edgecolor"]},
            {"geom": "box", "fields": ["width", "show_fliers", "show_means", "alpha", "color"]},
            {"geom": "violin", "fields": ["width", "show_box", "show_median", "alpha", "color"]},
            {"geom": "smooth", "fields": ["method ({kind: ols|loess|rolling})", "se", "linewidth", "alpha", "color"]},
            {"geom": "hline", "fields": ["yintercept", "color", "linewidth", "linestyle", "alpha"]},
            {"geom": "vline", "fields": ["xintercept", "color", "linewidth", "linestyle", "alpha"]}
        ],
        "facets": {
            "none": {"kind": "none"},
            "grid": {"kind": "grid", "rows": "Option<col>", "cols": "Option<col>", "share_x": true, "share_y": true, "margin_titles": false},
            "wrap": {"kind": "wrap", "by": "col", "ncol": "Option<usize>", "scales": "fixed | free | free_x | free_y"}
        },
        "axis_scales": ["linear", "log", "symlog", "sqrt", "asinh"],
        "table_formats": {
            "untyped_columns": "{\"x\": [1.0, 2.0], \"y\": [3.0, 4.0], \"group\": [\"A\", \"B\"]}",
            "typed_columns": "{\"x\": {\"type\": \"float64\", \"values\": [1.0, 2.0]}, \"group\": {\"type\": \"utf8\", \"values\": [\"A\", \"B\"]}}"
        },
        "tool_call_example": {
            "tool": "plotato_render_grammar",
            "arguments": {
                "grammar": serde_json::to_value(&grammar).unwrap_or_else(|_| json!({})),
                "data": data,
                "format": "svg",
                "check": true
            }
        },
        "compiled_figure_spec_example": compiled_example
    })
}
