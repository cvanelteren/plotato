use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_style::{Color, Colormap, HatchPattern, Theme};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

/// Configuration for native Rust geographic choropleth maps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChoroplethConfig {
    /// Built-in colormap name (e.g. `"Viridis"`, `"Plasma"`, `"YlGnBu"`, `"RdBu_r"`).
    /// Empty string falls back to `theme.cmap_sequential`.
    pub colormap: String,
    /// Optional explicit lower bound for colormap normalization.
    pub vmin: Option<f64>,
    /// Optional explicit upper bound for colormap normalization.
    pub vmax: Option<f64>,
    /// Optional polygon border stroke color. Defaults to a subtle theme-aware separator.
    pub edgecolor: Option<Color>,
    /// Polygon border stroke width in points (default `0.45`; set `0.0` to disable edges).
    pub edgewidth: f64,
    /// Fill opacity `[0.0, 1.0]` for features with finite values (default `0.95`).
    pub alpha: f32,
    /// Fill color for features with missing / `NaN` values.
    /// Defaults to `#e4e0d8` on light themes and `#2b313c` on dark themes.
    pub missing_color: Option<Color>,
    /// Fill opacity `[0.0, 1.0]` for missing / `NaN` features (default `1.0`).
    pub missing_alpha: f32,
    /// Layering hint for choropleth polygons (default `2`).
    pub zorder: i32,
}

impl Default for ChoroplethConfig {
    fn default() -> Self {
        Self {
            colormap: "Viridis".to_string(),
            vmin: None,
            vmax: None,
            edgecolor: None,
            edgewidth: 0.45,
            alpha: 0.95,
            missing_color: None,
            missing_alpha: 1.0,
            zorder: 2,
        }
    }
}

/// Split a polygon ring cleanly at the `±180°` antimeridian (or close polar caps) when
/// any non-polar edge jumps across `±180°`, when longitudes extend outside `[-180°, 180°]`
/// (e.g. `[0°, 360°]`), or when the ring encloses the North or South Pole.
pub(crate) fn split_antimeridian_ring(ring: &[(f64, f64)]) -> Vec<Vec<(f64, f64)>> {
    plotato_geo::split_polygon_antimeridian(ring, 0.0)
}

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

/// Apply a choropleth over arbitrary polygon rings and per-feature scalar values.
///
/// Each feature's polygon rings are split cleanly at the antimeridian when needed,
/// colored via `cfg.colormap` (normalized with `ax.config.color_norm` over `(vmin, vmax)`),
/// and appended to `ax` as [`PatchSpec::Polygon`] primitives. Features with non-finite
/// (`NaN` / `±Inf`) values are rendered using `cfg.missing_color` (default `#e4e0d8` on
/// light themes, `#2b313c` on dark themes).
///
/// Returns the `(vmin, vmax)` bounds used for colormap normalization.
pub fn apply_choropleth(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    values: &[f64],
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    if rings_per_feature.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "choropleth features ({}) and values ({}) must have equal length",
            rings_per_feature.len(),
            values.len()
        )));
    }
    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.as_str()
    } else {
        cfg.colormap.as_str()
    };
    let cmap = Colormap::by_name(cmap_name)?;

    let mut data_min = f64::INFINITY;
    let mut data_max = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            data_min = data_min.min(v);
            data_max = data_max.max(v);
        }
    }

    let vmin = cfg
        .vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if data_min.is_finite() { data_min } else { 0.0 });
    let vmax = cfg
        .vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if data_max.is_finite() { data_max } else { 1.0 });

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

    let geo_ctx = match ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            ..
        } => Some((projection, center_lon)),
        _ => None,
    };

    for (rings, &val) in rings_per_feature.iter().zip(values.iter()) {
        let (facecolor, alpha) = if val.is_finite() {
            let t = ax.config.color_norm.normalize(val, vmin, vmax);
            (cmap.sample(t), fill_alpha)
        } else {
            (missing_col, missing_alpha)
        };

        for ring in rings {
            let pieces = match geo_ctx {
                Some((proj, center_lon)) => {
                    plotato_geo::prepare_polygon_for_projection(ring, proj, center_lon)
                }
                None => split_antimeridian_ring(ring),
            };
            for piece in pieces {
                if piece.len() < 3 {
                    continue;
                }
                let points: Vec<[f64; 2]> =
                    piece.into_iter().map(|(lon, lat)| [lon, lat]).collect();
                ax.add_patch(PatchSpec::Polygon {
                    points,
                    facecolor,
                    edgecolor,
                    edgewidth,
                    alpha,
                    hatch: HatchPattern::None,
                    zorder: None,
                    exclude_from_bounds: false,
                });
            }
        }
    }

    Ok((vmin, vmax))
}

/// Apply a global country choropleth using all ~177 bundled Natural Earth 110m countries.
///
/// Each `(country_query, value)` pair is matched via [`plotato_geo::find_country`]
/// (accepting ISO-A3, ISO-A2, canonical names, and common aliases like `"UK"`, `"USA"`,
/// `"Holland"`). Matched countries with finite values are colored via `cfg.colormap`;
/// unmatched countries and countries with `NaN` values are filled with `cfg.missing_color`.
///
/// Returns the `(vmin, vmax)` bounds used for colormap normalization.
pub fn apply_country_choropleth(
    ax: &mut AxesSpec,
    country_values: &[(&str, f64)],
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let mut by_iso3: HashMap<&'static str, f64> = HashMap::with_capacity(country_values.len());
    for &(query, val) in country_values {
        if let Some(rec) = plotato_geo::find_country(query) {
            by_iso3.insert(rec.iso_a3.as_str(), val);
        }
    }

    let countries = plotato_geo::world_countries();
    let mut rings_per_feature = Vec::with_capacity(countries.len());
    let mut values = Vec::with_capacity(countries.len());
    for rec in countries {
        rings_per_feature.push(rec.rings.clone());
        values.push(
            by_iso3
                .get(rec.iso_a3.as_str())
                .copied()
                .unwrap_or(f64::NAN),
        );
    }

    apply_choropleth(ax, &rings_per_feature, &values, cfg, theme)
}

fn extract_property_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Parse a GeoJSON or TopoJSON document (`FeatureCollection`, `Feature`, `Polygon`,
/// `MultiPolygon`, `GeometryCollection`, or TopoJSON `Topology`) and apply a choropleth
/// keyed by `value_property`.
///
/// Features missing `value_property` or holding non-numeric / `null` values are rendered
/// with `cfg.missing_color`. Returns the `(vmin, vmax)` bounds used for normalization.
pub fn apply_geojson_choropleth(
    ax: &mut AxesSpec,
    geojson: &str,
    value_property: &str,
    cfg: &ChoroplethConfig,
    theme: &Theme,
) -> Result<(f64, f64), CoreError> {
    let features =
        plotato_geo::parse_geo_features_auto(geojson, None).map_err(CoreError::InvalidSpec)?;
    let mut rings_per_feature = Vec::with_capacity(features.len());
    let mut values = Vec::with_capacity(features.len());
    for feat in features {
        let val = extract_property_f64(&feat.properties, value_property);
        rings_per_feature.push(feat.rings);
        values.push(val);
    }
    apply_choropleth(ax, &rings_per_feature, &values, cfg, theme)
}
