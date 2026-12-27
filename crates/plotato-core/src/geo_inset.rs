//! Pure-Rust regional geographic inset zoom callouts with curved ROI bounding boxes
//! and geodesic/crisp leader lines.

use crate::CoreError;
use crate::spec::{AxesProjection, AxesSpec, InsetSpec, PatchSpec};
use plotato_geo::GeoProjection;
use plotato_style::{Color, HatchPattern, Theme};
use serde::{Deserialize, Serialize};

/// Configuration for [`apply_geo_inset_zoom`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GeoInsetZoomConfig {
    /// Regional extent `(lon_min, lon_max, lat_min, lat_max)` in degrees.
    pub extent: [f64; 4],
    /// Inset placement `[x, y, width, height]` in parent axes-fraction coordinates `[0, 1]`.
    pub bounds: [f64; 4],
    /// Optional explicit projection for the inset map (defaults to `PlateCarree` or parent projection).
    pub inset_projection: Option<GeoProjection>,
    /// Stroke color for the ROI bounding box and connector leader lines (default `#d62728`).
    pub edgecolor: Option<Color>,
    /// Optional translucent fill color for the highlighted ROI box on the parent map.
    pub facecolor: Option<Color>,
    /// Fill opacity for the highlighted ROI box on the parent map (default `0.14`).
    pub fill_alpha: f32,
    /// Stroke width in pt for the ROI box and leader lines (default `1.2`).
    pub linewidth: f64,
    /// Whether to draw dashed connector leader lines (default `false`).
    pub dashed: bool,
    /// Whether to draw connector leader lines linking the ROI box to the inset (default `true`).
    pub show_connectors: bool,
    /// Optional title placed on the regional inset map.
    pub title: Option<String>,
    /// Whether to clone parent map polygon patches & data series into the zoomed inset (default `true`).
    pub copy_parent_layers: bool,
    /// Whether to show coastlines/borders/graticules on the inset (inherits parent if `None`).
    pub show_coastlines: Option<bool>,
    pub show_borders: Option<bool>,
    pub show_graticules: Option<bool>,
    pub show_labels: bool,
}

impl GeoInsetZoomConfig {
    pub fn new(extent: [f64; 4], bounds: [f64; 4]) -> Self {
        Self {
            extent,
            bounds,
            inset_projection: None,
            edgecolor: None,
            facecolor: None,
            fill_alpha: 0.14,
            linewidth: 1.2,
            dashed: false,
            show_connectors: true,
            title: None,
            copy_parent_layers: true,
            show_coastlines: None,
            show_borders: None,
            show_graticules: None,
            show_labels: false,
        }
    }
}

/// Sample a dense closed `(lon, lat)` polygon tracing all 4 edges of `[lon0, lon1, lat0, lat1]`
/// so the ROI outline curves accurately along meridians and parallels on any map projection.
pub fn sample_geo_roi_polygon(
    lon0: f64,
    lon1: f64,
    lat0: f64,
    lat1: f64,
    samples_per_edge: usize,
) -> Vec<[f64; 2]> {
    let s = samples_per_edge.max(4);
    let mut pts = Vec::with_capacity(4 * s);
    // Bottom edge: (lon0, lat0) -> (lon1, lat0)
    for k in 0..s {
        let t = (k as f64) / (s as f64);
        pts.push([lon0 + t * (lon1 - lon0), lat0]);
    }
    // Right edge: (lon1, lat0) -> (lon1, lat1)
    for k in 0..s {
        let t = (k as f64) / (s as f64);
        pts.push([lon1, lat0 + t * (lat1 - lat0)]);
    }
    // Top edge: (lon1, lat1) -> (lon0, lat1)
    for k in 0..s {
        let t = (k as f64) / (s as f64);
        pts.push([lon1 - t * (lon1 - lon0), lat1]);
    }
    // Left edge: (lon0, lat1) -> (lon0, lat0)
    for k in 0..s {
        let t = (k as f64) / (s as f64);
        pts.push([lon0, lat1 - t * (lat1 - lat0)]);
    }
    pts
}

/// Add a regional geographic inset zoom callout to `ax`:
/// 1. Draws a projected ROI bounding polygon on the parent map.
/// 2. Creates a regional zoomed Geo inset axes at `cfg.bounds` with `lonlim`/`latlim` set to `cfg.extent`.
/// 3. Enables crisp geodesic/projected leader lines linking the ROI on the parent map to the inset box.
///
/// Returns the `id` of the newly created inset [`AxesSpec`].
pub fn apply_geo_inset_zoom(
    ax: &mut AxesSpec,
    inset_id: usize,
    cfg: &GeoInsetZoomConfig,
    theme: &Theme,
) -> Result<usize, CoreError> {
    let [lon0, lon1, lat0, lat1] = cfg.extent;
    if !lon0.is_finite()
        || !lon1.is_finite()
        || !lat0.is_finite()
        || !lat1.is_finite()
        || (lon1 - lon0).abs() <= 1e-6
        || (lat1 - lat0).abs() <= 1e-6
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_inset_zoom extent must be finite with non-zero span, got {:?}",
            cfg.extent
        )));
    }
    let (lon_min, lon_max) = (lon0.min(lon1), lon0.max(lon1));
    let (lat_min, lat_max) = (
        lat0.min(lat1).clamp(-89.9, 89.9),
        lat0.max(lat1).clamp(-89.9, 89.9),
    );
    let [bx, by, bw, bh] = cfg.bounds;
    if !bx.is_finite()
        || !by.is_finite()
        || !bw.is_finite()
        || !bh.is_finite()
        || bw <= 0.0
        || bh <= 0.0
    {
        return Err(CoreError::InvalidSpec(format!(
            "geo_inset_zoom bounds must be finite with positive width/height, got {:?}",
            cfg.bounds
        )));
    }

    let edge_col = cfg
        .edgecolor
        .unwrap_or_else(|| Color::from_rgba8(0xd6, 0x27, 0x28, 255));
    let fill_col = cfg.facecolor.unwrap_or(edge_col);
    let fill_alpha = cfg.fill_alpha.clamp(0.0, 1.0);
    let lw = if cfg.linewidth.is_finite() && cfg.linewidth > 0.0 {
        cfg.linewidth
    } else {
        1.2
    };

    // Build inset AxesSpec BEFORE adding ROI patch so ROI patch isn't copied into inset itself
    let mut inset_ax = AxesSpec::new(inset_id, ax.cell);
    inset_ax.config.title = cfg.title.clone();
    inset_ax.config.x_color = Some(edge_col);
    inset_ax.config.y_color = Some(edge_col);

    // Inherit parent map styling when parent is Geo
    let inset_proj_spec = match &ax.projection {
        AxesProjection::Geo {
            show_coastlines,
            show_graticules,
            ocean_color,
            land_color,
            show_borders,
            show_rivers,
            show_lakes,
            coast_color,
            border_color,
            river_color,
            lake_color,
            show_innerborders,
            innerborders_color,
            ..
        } => {
            let proj = cfg.inset_projection.unwrap_or(GeoProjection::PlateCarree);
            let center_lon = match proj {
                GeoProjection::PlateCarree
                | GeoProjection::Mercator
                | GeoProjection::Miller { .. } => 0.0,
                _ => 0.5 * (lon_min + lon_max),
            };
            AxesProjection::Geo {
                projection: proj,
                show_coastlines: cfg.show_coastlines.unwrap_or(*show_coastlines),
                show_graticules: cfg.show_graticules.unwrap_or(*show_graticules),
                ocean_color: ocean_color
                    .or(Some(ax.config.facecolor.unwrap_or(theme.axes_facecolor))),
                land_color: *land_color,
                show_borders: cfg.show_borders.unwrap_or(*show_borders),
                show_rivers: *show_rivers,
                center_lon,
                lonlim: Some((lon_min, lon_max)),
                latlim: Some((lat_min, lat_max)),
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: cfg.show_labels,
                show_lon_labels: None,
                show_lat_labels: None,
                dms: false,
                show_lakes: *show_lakes,
                round_boundary: false,
                show_minor_graticules: Some(false),
                coast_color: *coast_color,
                border_color: *border_color,
                river_color: *river_color,
                lake_color: *lake_color,
                show_innerborders: *show_innerborders,
                innerborders_color: *innerborders_color,
                lon_label_sides: None,
                lat_label_sides: None,
                rotate_labels: false,
                lon_lines: None,
                lat_lines: None,
            }
        }
        _ => {
            let proj = cfg.inset_projection.unwrap_or(GeoProjection::PlateCarree);
            AxesProjection::Geo {
                projection: proj,
                show_coastlines: cfg.show_coastlines.unwrap_or(true),
                show_graticules: cfg.show_graticules.unwrap_or(true),
                ocean_color: Some(ax.config.facecolor.unwrap_or(theme.axes_facecolor)),
                land_color: Some(Color::from_rgba8(0xeb, 0xe6, 0xdc, 255)),
                show_borders: cfg.show_borders.unwrap_or(true),
                show_rivers: false,
                center_lon: 0.0,
                lonlim: Some((lon_min, lon_max)),
                latlim: Some((lat_min, lat_max)),
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: cfg.show_labels,
                show_lon_labels: None,
                show_lat_labels: None,
                dms: false,
                show_lakes: false,
                round_boundary: false,
                show_minor_graticules: Some(false),
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
                lon_label_sides: None,
                lat_label_sides: None,
                rotate_labels: false,
                lon_lines: None,
                lat_lines: None,
            }
        }
    };
    inset_ax.projection = inset_proj_spec;
    inset_ax.config.facecolor = Some(ax.config.facecolor.unwrap_or(theme.axes_facecolor));

    if cfg.copy_parent_layers {
        inset_ax.series = ax.series.clone();
        inset_ax.patches = ax
            .patches
            .iter()
            .filter(|p| {
                !matches!(
                    p,
                    PatchSpec::Polygon {
                        exclude_from_bounds: true,
                        ..
                    }
                )
            })
            .cloned()
            .collect();
    }

    // 1. Highlighted ROI polygon on parent map (curved along meridians/parallels!)
    let roi_poly = sample_geo_roi_polygon(lon_min, lon_max, lat_min, lat_max, 24);
    ax.add_patch(PatchSpec::Polygon {
        points: roi_poly,
        facecolor: fill_col.with_alpha(fill_alpha),
        edgecolor: Some(edge_col),
        edgewidth: lw,
        alpha: 1.0,
        hatch: HatchPattern::None,
        zorder: Some(25),
        exclude_from_bounds: true,
    });

    // 2. Attach InsetSpec with zoom connectors enabled
    ax.insets.push(InsetSpec {
        bounds_frac: [bx, by, bw, bh],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: cfg.show_connectors,
        indicator_color: edge_col,
        indicator_linewidth: Some(lw),
        indicator_facecolor: None,
        indicator_dashed: cfg.dashed,
        axes: Box::new(inset_ax),
    });

    Ok(inset_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::GridCell;

    #[test]
    fn geo_inset_zoom_adds_roi_polygon_and_regional_inset() {
        let mut ax = AxesSpec::new(
            0,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        ax.projection = AxesProjection::Geo {
            projection: GeoProjection::Robinson,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: true,
            show_rivers: false,
            center_lon: 0.0,
            lonlim: None,
            latlim: None,
            boundinglat: None,
            lon_step: None,
            lat_step: None,
            show_labels: false,
            show_lon_labels: None,
            show_lat_labels: None,
            dms: false,
            show_lakes: false,
            round_boundary: true,
            show_minor_graticules: None,
            coast_color: None,
            border_color: None,
            river_color: None,
            lake_color: None,
            show_innerborders: false,
            innerborders_color: None,
            lon_label_sides: None,
            lat_label_sides: None,
            rotate_labels: false,
            lon_lines: None,
            lat_lines: None,
        };
        let cfg = GeoInsetZoomConfig::new([-12.0, 32.0, 35.0, 62.0], [0.04, 0.04, 0.30, 0.30]);
        let id = apply_geo_inset_zoom(&mut ax, 100, &cfg, &Theme::default()).unwrap();
        assert_eq!(id, 100);
        assert_eq!(ax.patches.len(), 1);
        assert_eq!(ax.insets.len(), 1);
        assert!(ax.insets[0].indicate_zoom);
        match &ax.insets[0].axes.projection {
            AxesProjection::Geo { lonlim, latlim, .. } => {
                assert_eq!(*lonlim, Some((-12.0, 32.0)));
                assert_eq!(*latlim, Some((35.0, 62.0)));
            }
            _ => panic!("expected Geo inset"),
        }
    }
}
