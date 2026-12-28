use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesProjection, AxesSpec, InsetSpec, PatchSpec};
use plotato_geo::{
    GeoProjection, haversine_km, inverse_project_lonlat, project_lonlat_shifted,
    projection_extent_bounds,
};
use plotato_style::{Color, HatchPattern, TextAlign, Theme};
use serde::{Deserialize, Serialize};

use super::{contrast_pair_for_axes, make_transparent_overlay_axes, normalize_lon};

// ---------------------------------------------------------------------------
// 4. Geodesic Map Scalebar
// ---------------------------------------------------------------------------

/// Distance unit for [`GeoScalebarConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ScalebarUnit {
    #[default]
    Km,
    Miles,
}

impl ScalebarUnit {
    /// Parse a scalebar unit name (`"km"`, `"kilometers"`, `"mi"`, `"miles"`).
    pub fn from_name(name: &str) -> Result<Self, CoreError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "km" | "kilometer" | "kilometers" | "kilometre" | "kilometres" => Ok(Self::Km),
            "mi" | "mile" | "miles" => Ok(Self::Miles),
            other => Err(CoreError::InvalidSpec(format!(
                "invalid scalebar unit {other:?}; expected 'km' or 'mi'"
            ))),
        }
    }

    /// Short display suffix (`"km"` or `"mi"`).
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Km => "km",
            Self::Miles => "mi",
        }
    }

    /// Conversion factor from this unit into kilometers.
    pub fn km_per_unit(self) -> f64 {
        match self {
            Self::Km => 1.0,
            Self::Miles => 1.609_344,
        }
    }
}

/// Configuration for [`apply_geo_scalebar`], a latitude-aware alternating cartographic scalebar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoScalebarConfig {
    /// Bottom-left horizontal anchor in axes-fraction coordinates `[0, 1]` (default `0.06`).
    pub x: f64,
    /// Bottom-left vertical anchor in axes-fraction coordinates `[0, 1]` (default `0.06`).
    pub y: f64,
    /// Target fraction of the map width covered by the scalebar (default `0.22`).
    pub width_frac: f64,
    /// Widget height in axes-fraction units (default `0.065`).
    pub height_frac: f64,
    /// Distance unit (`Km` or `Miles`, default [`ScalebarUnit::Km`]).
    pub unit: ScalebarUnit,
    /// Optional explicit scalebar length in `unit` (`None` auto-picks a clean cartographic step).
    pub length: Option<f64>,
    /// Number of alternating dark/light segments along the bar (default `4`).
    pub segments: usize,
    /// Primary (dark/ink) bar color (auto-contrasts with map background when `None`).
    pub primary_color: Option<Color>,
    /// Secondary (light/highlight) bar color (auto-contrasts with map background when `None`).
    pub secondary_color: Option<Color>,
    /// Optional label font size in pt (default `8.0`).
    pub font_size: Option<f64>,
    /// Optional explicit reference latitude in degrees (defaults to the map center latitude).
    pub ref_lat: Option<f64>,
}

impl Default for GeoScalebarConfig {
    fn default() -> Self {
        Self {
            x: 0.06,
            y: 0.06,
            width_frac: 0.22,
            height_frac: 0.065,
            unit: ScalebarUnit::Km,
            length: None,
            segments: 4,
            primary_color: None,
            secondary_color: None,
            font_size: Some(8.0),
            ref_lat: None,
        }
    }
}

/// Nice rounded cartographic distance ladder (includes `100 / 250 / 500 / 1000 / 2000`).
const NICE_SCALEBAR_STEPS: &[f64] = &[
    0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0, 200.0, 250.0, 500.0,
    1000.0, 2000.0, 2500.0, 5000.0, 10000.0,
];

/// Compute a nice rounded geodesic distance at the map's center latitude using `haversine_km`,
/// emit a crisp alternating cartographic scalebar and tick labels into `ax`, and return the
/// chosen scalebar length in the configured unit (`km` or `mi`).
pub fn apply_geo_scalebar(
    ax: &mut AxesSpec,
    cfg: &GeoScalebarConfig,
    theme: &Theme,
) -> Result<f64, CoreError> {
    if !cfg.x.is_finite()
        || !cfg.y.is_finite()
        || !cfg.width_frac.is_finite()
        || cfg.width_frac <= 0.0
        || !cfg.height_frac.is_finite()
        || cfg.height_frac <= 0.0
    {
        return Err(CoreError::InvalidSpec(
            "geo_scalebar x/y/width_frac/height_frac must be finite with positive width/height"
                .to_string(),
        ));
    }
    if let Some(len) = cfg.length
        && (!len.is_finite() || len <= 0.0)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_scalebar explicit length must be finite and > 0, got {len}"
        )));
    }
    if let Some(lat) = cfg.ref_lat
        && (!lat.is_finite() || lat.abs() > 89.9)
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_scalebar ref_lat must be finite and in [-89.9, 89.9], got {lat}"
        )));
    }

    let map_width_km = estimate_map_width_km(ax, cfg.ref_lat);
    let target_frac = cfg.width_frac.clamp(0.04, 0.65);

    let chosen_len = if let Some(explicit) = cfg.length {
        explicit
    } else {
        let raw_units = (map_width_km * target_frac) / cfg.unit.km_per_unit();
        pick_nice_distance(raw_units)
    };

    let actual_bar_frac =
        ((chosen_len * cfg.unit.km_per_unit()) / map_width_km.max(1e-6)).clamp(0.05, 0.65);
    let h = cfg.height_frac.clamp(0.03, 0.25);
    let x0 = cfg.x.clamp(0.0, (1.0 - actual_bar_frac).max(0.0));
    let y0 = cfg.y.clamp(0.0, (1.0 - h).max(0.0));

    let (default_primary, default_secondary) = contrast_pair_for_axes(ax, theme);
    let primary = cfg.primary_color.unwrap_or(default_primary);
    let secondary = cfg.secondary_color.unwrap_or(default_secondary);
    let fs = cfg.font_size.unwrap_or(8.0);
    let n_seg = cfg.segments.clamp(1, 10);

    let mut overlay = make_transparent_overlay_axes(ax, false);

    // Alternating cartographic bar segments spanning x in [0, 1], y in [0.12, 0.42]
    let bar_y = 0.12;
    let bar_h = 0.30;
    let seg_w = 1.0 / (n_seg as f64);
    for k in 0..n_seg {
        let fill = if k.is_multiple_of(2) {
            primary
        } else {
            secondary
        };
        overlay.patches.push(PatchSpec::Rect {
            x: (k as f64) * seg_w,
            y: bar_y,
            width: seg_w,
            height: bar_h,
            facecolor: fill,
            edgecolor: Some(primary),
            edgewidth: 0.75,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: None,
        });
    }

    // Crisp scalebar annotations cleanly above the bar
    let label_y = 0.78;
    let end_label = format!(
        "{} {}",
        format_distance_value(chosen_len),
        cfg.unit.suffix()
    );
    if n_seg >= 2 {
        overlay.annotations.push(AnnotationSpec {
            text: "0".to_string(),
            x: 0.0,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
            align: TextAlign::Left,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
        if n_seg.is_multiple_of(2) {
            overlay.annotations.push(AnnotationSpec {
                text: format_distance_value(0.5 * chosen_len),
                x: 0.5,
                y: label_y,
                color: Some(primary),
                font_size: Some(fs),
                align: TextAlign::Center,
                valign: Default::default(),
                font_weight: Default::default(),
                linespacing: None,
                in_axes_fraction: true,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
                clip_on: None,
                font_family: None,
            });
        }
        overlay.annotations.push(AnnotationSpec {
            text: end_label,
            x: 1.0,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
            align: TextAlign::Right,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    } else {
        overlay.annotations.push(AnnotationSpec {
            text: end_label,
            x: 0.5,
            y: label_y,
            color: Some(primary),
            font_size: Some(fs),
            align: TextAlign::Center,
            valign: Default::default(),
            font_weight: Default::default(),
            linespacing: None,
            in_axes_fraction: true,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
    }

    ax.insets.push(InsetSpec {
        bounds_frac: [x0, y0, actual_bar_frac, h],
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

    Ok(chosen_len)
}

fn estimate_map_width_km(ax: &AxesSpec, ref_lat: Option<f64>) -> f64 {
    match &ax.projection {
        AxesProjection::Geo {
            projection,
            center_lon,
            lonlim,
            latlim,
            boundinglat,
            ..
        } => estimate_geo_projection_width_km(
            *projection,
            *center_lon,
            *lonlim,
            *latlim,
            *boundinglat,
            ref_lat,
        ),
        _ => {
            let lat_c = ref_lat
                .or_else(|| ax.config.ylim.map(|(a, b)| 0.5 * (a + b)))
                .unwrap_or(0.0)
                .clamp(-85.0, 85.0);
            let lon_span = ax
                .config
                .xlim
                .map(|(a, b)| (b - a).abs())
                .filter(|&s| s.is_finite() && s > 0.0)
                .unwrap_or(360.0);
            haversine_km(0.0, lat_c, 1.0, lat_c) * lon_span
        }
    }
}

fn estimate_geo_projection_width_km(
    projection: GeoProjection,
    center_lon: f64,
    lonlim: Option<(f64, f64)>,
    latlim: Option<(f64, f64)>,
    boundinglat: Option<f64>,
    ref_lat: Option<f64>,
) -> f64 {
    let (xmin, xmax, ymin, ymax) =
        projection_extent_bounds(projection, center_lon, lonlim, latlim, boundinglat);
    let proj_w = (xmax - xmin).abs();

    // Determine center (lon, lat) cleanly via explicit limits or inverse projection at map center.
    let mid_x = 0.5 * (xmin + xmax);
    let mid_y = 0.5 * (ymin + ymax);
    let inv_center = inverse_project_lonlat(mid_x, mid_y, projection).map(|(lo, la)| {
        let shift = if projection.has_own_center_lon() {
            0.0
        } else {
            center_lon
        };
        (normalize_lon(lo + shift), la)
    });

    let lon_c = lonlim
        .map(|(a, b)| 0.5 * (a + b))
        .or_else(|| inv_center.map(|(lo, _)| lo))
        .unwrap_or_else(|| projection.effective_center_lon(center_lon));

    let lat_c = ref_lat
        .or_else(|| latlim.map(|(a, b)| 0.5 * (a + b)))
        .or_else(|| {
            boundinglat.map(|b| {
                if b >= 0.0 {
                    0.5 * (b + 90.0)
                } else {
                    0.5 * (b - 90.0)
                }
            })
        })
        .or_else(|| inv_center.map(|(_, la)| la))
        .unwrap_or(0.0)
        .clamp(-85.0, 85.0);

    // Measure local projected scale (km per projected unit) directly at (lon_c, lat_c)
    let lon_span_hint = lonlim
        .map(|(a, b)| (b - a).abs())
        .filter(|&s| s.is_finite() && s > 0.0)
        .unwrap_or(360.0);
    let dlon = (lon_span_hint * 0.02).clamp(1e-3, 2.0);
    let lat_probe = if lat_c.abs() > 88.0 {
        lat_c.signum() * 80.0
    } else {
        lat_c
    };

    if proj_w.is_finite()
        && proj_w > 1e-12
        && let (Some(p0), Some(p1)) = (
            project_lonlat_shifted(lon_c - 0.5 * dlon, lat_probe, projection, center_lon),
            project_lonlat_shifted(lon_c + 0.5 * dlon, lat_probe, projection, center_lon),
        )
    {
        let d_proj = (p1[0] - p0[0]).hypot(p1[1] - p0[1]);
        let d_km = haversine_km(lon_c - 0.5 * dlon, lat_probe, lon_c + 0.5 * dlon, lat_probe);
        if d_proj.is_finite() && d_proj > 1e-12 && d_km.is_finite() && d_km > 0.0 {
            return (proj_w * (d_km / d_proj)).max(0.1);
        }
    }

    // Analytic fallback if probe point could not project cleanly
    (haversine_km(0.0, lat_probe, 1.0, lat_probe) * lon_span_hint).max(0.1)
}

fn pick_nice_distance(raw: f64) -> f64 {
    if !raw.is_finite() || raw <= 0.0 {
        return 100.0;
    }
    let mut best = NICE_SCALEBAR_STEPS[0];
    let mut best_err = f64::INFINITY;
    for &cand in NICE_SCALEBAR_STEPS {
        let err = (cand / raw).ln().abs();
        if err < best_err {
            best_err = err;
            best = cand;
        }
    }
    best
}

fn format_distance_value(val: f64) -> String {
    if (val - val.round()).abs() < 1e-6 {
        format!("{}", val.round() as i64)
    } else {
        let s = format!("{val:.1}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}
