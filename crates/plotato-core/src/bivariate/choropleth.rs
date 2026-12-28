use super::palette::*;
use crate::CoreError;
use crate::geo_plots::split_antimeridian_ring;
use crate::spec::{AnnotationSpec, AxesSpec, InsetSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_geo::{NaturalEarthResolution, load_natural_earth_countries, parse_geo_features_auto};
use plotato_style::{
    Color, FontWeight, HatchPattern, SpineVisibility, TextAlign, TextVAlign, Theme,
};
use serde_json::Value;
use std::collections::HashMap;
use std::f64::consts::FRAC_1_SQRT_2;
use std::path::Path;

fn default_missing_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_rgba8(0x2b, 0x31, 0x3c, 255)
    } else {
        Color::from_rgba8(0xe4, 0xe0, 0xd8, 255)
    }
}

fn default_edge_color(theme: &Theme) -> Color {
    if is_dark_theme(theme) {
        Color::from_rgba8(0x16, 0x1b, 0x22, 220)
    } else {
        Color::from_rgba8(0xff, 0xff, 0xff, 220)
    }
}

fn resolve_legend_bounds(cfg: &BivariateChoroplethConfig) -> [f64; 4] {
    if let Some(b) = cfg.legend_bounds {
        return b;
    }
    let sz = cfg.legend_size.clamp(0.14, 0.48);
    let pad = 0.03;
    match cfg.legend_loc.trim().to_ascii_lowercase().as_str() {
        "lr" | "lower right" | "bottom right" => [1.0 - sz - pad, pad, sz, sz],
        "ul" | "upper left" | "top left" => [pad, 1.0 - sz - pad, sz, sz],
        "ur" | "upper right" | "top right" => [1.0 - sz - pad, 1.0 - sz - pad, sz, sz],
        _ => [pad, pad, sz, sz], // "ll" | "lower left"
    }
}

/// Append a crisp 2D bivariate inset legend (square or 45-degree rotated diamond)
/// with directional axis arrows and labels onto `ax`.
pub fn add_bivariate_legend_inset(
    ax: &mut AxesSpec,
    grid: &[Vec<Color>],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) {
    let n = grid.len();
    if n < 2 {
        return;
    }

    let bounds = resolve_legend_bounds(cfg);
    let dark = is_dark_theme(theme);
    let ink = if dark {
        Color::from_rgba8(0xf1, 0xf5, 0xf9, 255)
    } else {
        Color::from_rgba8(0x1e, 0x29, 0x3b, 255)
    };
    let divider = if dark {
        Color::from_rgba8(0x16, 0x1b, 0x22, 210)
    } else {
        Color::from_rgba8(0xff, 0xff, 0xff, 220)
    };

    let mut overlay = AxesSpec::new(ax.id * 1000 + ax.insets.len() + 201, ax.cell);
    overlay.config.axis_on = false;
    overlay.config.frame_on = false;
    overlay.config.grid_x = Some(false);
    overlay.config.grid_y = Some(false);
    overlay.config.facecolor = Some(cfg.legend_bg_color.unwrap_or(Color::TRANSPARENT));
    overlay.config.spines = Some(SpineVisibility {
        top: false,
        right: false,
        bottom: false,
        left: false,
    });
    overlay.config.xlim = Some((0.0, 1.0));
    overlay.config.ylim = Some((0.0, 1.0));
    overlay.config.aspect = Some(1.0);

    let fs = cfg.legend_fontsize.unwrap_or(7.5).clamp(5.0, 14.0);

    match cfg.legend_shape {
        BivariateLegendShape::Square => {
            let g0 = 0.29;
            let g1 = 0.92;
            let span = g1 - g0;
            let cell = span / (n as f64);

            for (iy, row) in grid.iter().enumerate() {
                for (ix, &col) in row.iter().enumerate() {
                    let x0 = g0 + (ix as f64) * cell;
                    let y0 = g0 + (iy as f64) * cell;
                    overlay.patches.push(PatchSpec::Polygon {
                        points: vec![
                            [x0, y0],
                            [x0 + cell, y0],
                            [x0 + cell, y0 + cell],
                            [x0, y0 + cell],
                        ],
                        facecolor: col,
                        edgecolor: Some(divider),
                        edgewidth: 0.55,
                        alpha: 1.0,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            }

            // Crisp outer frame around grid
            overlay.patches.push(PatchSpec::Polygon {
                points: vec![[g0, g0], [g1, g0], [g1, g1], [g0, g1]],
                facecolor: Color::TRANSPARENT,
                edgecolor: Some(ink),
                edgewidth: 0.65,
                alpha: 0.85,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });

            // X arrow along bottom edge, Y arrow along left edge
            overlay.patches.push(PatchSpec::Arrow {
                x: g1 + 0.02,
                y: g0 - 0.06,
                xytext: [g0, g0 - 0.06],
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });
            overlay.patches.push(PatchSpec::Arrow {
                x: g0 - 0.06,
                y: g1 + 0.02,
                xytext: [g0 - 0.06, g0],
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            let mid = 0.5 * (g0 + g1);
            if !cfg.x_label.trim().is_empty() {
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.x_label, mid, 0.08, ink, fs, 0.0));
            }
            if !cfg.y_label.trim().is_empty() {
                overlay.annotations.push(make_legend_label(
                    &cfg.y_label,
                    0.08,
                    mid,
                    ink,
                    fs,
                    -90.0,
                ));
            }
        }
        BivariateLegendShape::Diamond => {
            // Rotated 45-degree diamond:
            // Bottom vertex = Low-Low (0,0)
            // Right vertex  = High-X Low-Y (n-1, 0)
            // Left vertex   = Low-X High-Y (0, n-1)
            // Top vertex    = High-High (n-1, n-1)
            let cx = 0.50;
            let cy = 0.56;
            let side = 0.42;
            let cell = side / (n as f64);
            let ux = [FRAC_1_SQRT_2 * cell, FRAC_1_SQRT_2 * cell];
            let uy = [-FRAC_1_SQRT_2 * cell, FRAC_1_SQRT_2 * cell];
            let half_diag = side * FRAC_1_SQRT_2;
            let origin = [cx, cy - half_diag];

            for (iy, row) in grid.iter().enumerate() {
                for (ix, &col) in row.iter().enumerate() {
                    let fx = ix as f64;
                    let fy = iy as f64;
                    let pt = |a: f64, b: f64| {
                        [
                            origin[0] + a * ux[0] + b * uy[0],
                            origin[1] + a * ux[1] + b * uy[1],
                        ]
                    };
                    overlay.patches.push(PatchSpec::Polygon {
                        points: vec![
                            pt(fx, fy),
                            pt(fx + 1.0, fy),
                            pt(fx + 1.0, fy + 1.0),
                            pt(fx, fy + 1.0),
                        ],
                        facecolor: col,
                        edgecolor: Some(divider),
                        edgewidth: 0.55,
                        alpha: 1.0,
                        hatch: HatchPattern::None,
                        zorder: None,
                        exclude_from_bounds: false,
                    });
                }
            }

            let nf = n as f64;
            let v_bot = origin;
            let v_right = [origin[0] + nf * ux[0], origin[1] + nf * ux[1]];
            let v_top = [
                origin[0] + nf * ux[0] + nf * uy[0],
                origin[1] + nf * ux[1] + nf * uy[1],
            ];
            let v_left = [origin[0] + nf * uy[0], origin[1] + nf * uy[1]];

            overlay.patches.push(PatchSpec::Polygon {
                points: vec![v_bot, v_right, v_top, v_left],
                facecolor: Color::TRANSPARENT,
                edgecolor: Some(ink),
                edgewidth: 0.65,
                alpha: 0.85,
                hatch: HatchPattern::None,
                zorder: None,
                exclude_from_bounds: false,
            });

            // Directional X arrow parallel to lower-right edge (outward normal (+1, -1)/sqrt(2))
            let off_a = 0.055;
            let nx_r = [FRAC_1_SQRT_2 * off_a, -FRAC_1_SQRT_2 * off_a];
            let x_start = [v_bot[0] + nx_r[0], v_bot[1] + nx_r[1]];
            let x_end = [v_right[0] + nx_r[0], v_right[1] + nx_r[1]];
            overlay.patches.push(PatchSpec::Arrow {
                x: x_end[0],
                y: x_end[1],
                xytext: x_start,
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            // Directional Y arrow parallel to lower-left edge (outward normal (-1, -1)/sqrt(2))
            let nx_l = [-FRAC_1_SQRT_2 * off_a, -FRAC_1_SQRT_2 * off_a];
            let y_start = [v_bot[0] + nx_l[0], v_bot[1] + nx_l[1]];
            let y_end = [v_left[0] + nx_l[0], v_left[1] + nx_l[1]];
            overlay.patches.push(PatchSpec::Arrow {
                x: y_end[0],
                y: y_end[1],
                xytext: y_start,
                text: None,
                color: ink,
                linewidth: 0.95,
                head_length: 4.2,
                head_width: 3.2,
                font_size: None,
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });

            // Labels centered outside the arrows, tilted parallel to diamond edges
            let off_l = 0.175;
            if !cfg.x_label.trim().is_empty() {
                let mx = 0.5 * (v_bot[0] + v_right[0]) + FRAC_1_SQRT_2 * off_l;
                let my = 0.5 * (v_bot[1] + v_right[1]) - FRAC_1_SQRT_2 * off_l;
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.x_label, mx, my, ink, fs, -45.0));
            }
            if !cfg.y_label.trim().is_empty() {
                let mx = 0.5 * (v_bot[0] + v_left[0]) - FRAC_1_SQRT_2 * off_l;
                let my = 0.5 * (v_bot[1] + v_left[1]) - FRAC_1_SQRT_2 * off_l;
                overlay
                    .annotations
                    .push(make_legend_label(&cfg.y_label, mx, my, ink, fs, 45.0));
            }
        }
    }

    ax.insets.push(InsetSpec {
        bounds_frac: bounds,
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::TRANSPARENT,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(overlay),
    });
}

fn make_legend_label(
    text: &str,
    x: f64,
    y: f64,
    color: Color,
    font_size: f64,
    rotation_deg: f64,
) -> AnnotationSpec {
    AnnotationSpec {
        text: text.to_string(),
        x,
        y,
        color: Some(color),
        font_size: Some(font_size),
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: Some(false),
        font_family: None,
    }
}

/// Apply a bivariate choropleth over arbitrary polygon rings and paired `(x_values, y_values)`.
pub fn apply_bivariate_choropleth(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    x_values: &[f64],
    y_values: &[f64],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) -> Result<BivariateChoroplethResult, CoreError> {
    if rings_per_feature.len() != x_values.len() || x_values.len() != y_values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "bivariate features ({}), x_values ({}), and y_values ({}) must have equal length",
            rings_per_feature.len(),
            x_values.len(),
            y_values.len()
        )));
    }

    let grid = cfg.palette.resolve_grid(cfg.n_bins)?;
    let (x_edges, y_edges, bins) =
        compute_bivariate_bins(x_values, y_values, cfg.n_bins, &cfg.binning)?;

    let missing_col = cfg
        .missing_color
        .unwrap_or_else(|| default_missing_color(theme));
    let edgecolor = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        Some(cfg.edgecolor.unwrap_or_else(|| default_edge_color(theme)))
    } else {
        None
    };
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        cfg.edgewidth
    } else {
        0.0
    };
    let fill_alpha = cfg.alpha.clamp(0.0, 1.0);
    let missing_alpha = cfg.missing_alpha.clamp(0.0, 1.0);

    for (rings, bin_opt) in rings_per_feature.iter().zip(bins.iter()) {
        let (facecolor, alpha) = match *bin_opt {
            Some((bx, by)) => (grid[by][bx], fill_alpha),
            None => (missing_col, missing_alpha),
        };
        for ring in rings {
            for piece in split_antimeridian_ring(ring) {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> = piece.into_iter().map(|(lo, la)| [lo, la]).collect();
                ax.add_patch(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: Some(cfg.zorder),
                    exclude_from_bounds: false,
                });
            }
        }
    }

    if cfg.show_legend {
        add_bivariate_legend_inset(ax, &grid, cfg, theme);
    }

    let palette_hex = grid
        .iter()
        .map(|row| row.iter().map(|c| c.to_hex()).collect())
        .collect();

    Ok(BivariateChoroplethResult {
        n_bins: cfg.n_bins,
        x_edges,
        y_edges,
        bins,
        palette_hex,
    })
}

/// Apply a country-level bivariate choropleth using Natural Earth countries
/// (with optional `50m`/`10m` cache and automatic offline fallback to bundled `110m`).
pub fn apply_country_bivariate_choropleth(
    ax: &mut AxesSpec,
    country_xy: &[(&str, f64, f64)],
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
    resolution: NaturalEarthResolution,
    cache_dir: Option<&Path>,
) -> Result<BivariateChoroplethResult, CoreError> {
    let loaded =
        load_natural_earth_countries(resolution, cache_dir).map_err(CoreError::InvalidSpec)?;
    let countries = loaded.countries;

    let mut by_key: HashMap<String, (f64, f64)> = HashMap::with_capacity(country_xy.len());
    for &(query, xv, yv) in country_xy {
        if let Some(rec) = plotato_geo::find_country(query) {
            by_key.insert(rec.iso_a3.to_ascii_uppercase(), (xv, yv));
        } else {
            by_key.insert(query.trim().to_ascii_uppercase(), (xv, yv));
        }
    }

    let mut rings_per_feature = Vec::with_capacity(countries.len());
    let mut xs = Vec::with_capacity(countries.len());
    let mut ys = Vec::with_capacity(countries.len());
    for rec in &countries {
        rings_per_feature.push(rec.rings.clone());
        let found = by_key
            .get(&rec.iso_a3.to_ascii_uppercase())
            .or_else(|| by_key.get(&rec.iso_a2.to_ascii_uppercase()))
            .or_else(|| by_key.get(&rec.name.to_ascii_uppercase()));
        let (xv, yv) = found.copied().unwrap_or((f64::NAN, f64::NAN));
        xs.push(xv);
        ys.push(yv);
    }

    apply_bivariate_choropleth(ax, &rings_per_feature, &xs, &ys, cfg, theme)
}

fn prop_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Apply a bivariate choropleth from a GeoJSON or TopoJSON string keyed by `x_property` and `y_property`.
pub fn apply_geojson_bivariate_choropleth(
    ax: &mut AxesSpec,
    geo_json: &str,
    x_property: &str,
    y_property: &str,
    cfg: &BivariateChoroplethConfig,
    theme: &Theme,
) -> Result<BivariateChoroplethResult, CoreError> {
    let features = parse_geo_features_auto(geo_json, None).map_err(CoreError::InvalidSpec)?;
    let mut rings = Vec::with_capacity(features.len());
    let mut xs = Vec::with_capacity(features.len());
    let mut ys = Vec::with_capacity(features.len());
    for feat in features {
        xs.push(prop_f64(&feat.properties, x_property));
        ys.push(prop_f64(&feat.properties, y_property));
        rings.push(feat.rings);
    }
    apply_bivariate_choropleth(ax, &rings, &xs, &ys, cfg, theme)
}
