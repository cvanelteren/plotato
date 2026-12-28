use crate::CoreError;
use crate::spec::{AnnotationSpec, AxesSpec, PatchSpec};
use crate::ternary::is_dark_theme;
use plotato_geo::{NaturalEarthResolution, load_natural_earth_countries, parse_geo_features_auto};
use plotato_style::{Color, Colormap, FontWeight, HatchPattern, TextAlign, TextVAlign, Theme};
use serde_json::Value;
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};
use std::path::Path;

use super::diffusion::solve_contiguous_cartogram;
use super::dorling::solve_dorling_layout_bounded;
use super::{
    CartogramConfig, CartogramKind, CartogramResult, DorlingCircle, feature_area_centroid,
    geo_ctx_from_axes, project_pt, unproject_pt,
};

/// Apply a Dorling or Contiguous area cartogram over polygon regions and positive scalar values.
pub fn apply_cartogram(
    ax: &mut AxesSpec,
    rings_per_feature: &[Vec<Vec<(f64, f64)>>],
    values: &[f64],
    color_values: Option<&[f64]>,
    labels: Option<&[String]>,
    cfg: &CartogramConfig,
    theme: &Theme,
) -> Result<CartogramResult, CoreError> {
    if rings_per_feature.len() != values.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "cartogram features ({}) and values ({}) must have equal length",
            rings_per_feature.len(),
            values.len()
        )));
    }
    if let Some(cv) = color_values
        && cv.len() != values.len()
    {
        return Err(CoreError::DataLengthMismatch(format!(
            "cartogram color_values ({}) and values ({}) must have equal length",
            cv.len(),
            values.len()
        )));
    }

    let cmap_name = if cfg.colormap.trim().is_empty() {
        theme.cmap_sequential.as_str()
    } else {
        cfg.colormap.as_str()
    };
    let cmap = Colormap::by_name(cmap_name)?;
    let col_src = color_values.unwrap_or(values);

    let mut dmin = f64::INFINITY;
    let mut dmax = f64::NEG_INFINITY;
    for &v in col_src {
        if v.is_finite() {
            dmin = dmin.min(v);
            dmax = dmax.max(v);
        }
    }
    let vmin = cfg
        .vmin
        .filter(|v| v.is_finite())
        .unwrap_or(if dmin.is_finite() { dmin } else { 0.0 });
    let vmax = cfg
        .vmax
        .filter(|v| v.is_finite())
        .unwrap_or(if dmax.is_finite() { dmax } else { 1.0 });

    let dark = is_dark_theme(theme);
    let edgecolor = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        Some(cfg.edgecolor.unwrap_or_else(|| {
            if dark {
                Color::from_rgba8(0x16, 0x1b, 0x22, 230)
            } else {
                Color::from_rgba8(0xff, 0xff, 0xff, 230)
            }
        }))
    } else {
        None
    };
    let edgewidth = if cfg.edgewidth.is_finite() && cfg.edgewidth > 0.0 {
        cfg.edgewidth
    } else {
        0.0
    };
    let alpha = cfg.alpha.clamp(0.0, 1.0);
    let geo_ctx = geo_ctx_from_axes(ax);

    // Project feature polygon rings into working 2D map coordinates
    let mut projected_features: Vec<Vec<Vec<[f64; 2]>>> =
        Vec::with_capacity(rings_per_feature.len());
    for rings in rings_per_feature {
        let mut p_rings = Vec::new();
        for ring in rings {
            let mut pr = Vec::with_capacity(ring.len());
            for &(lon, lat) in ring {
                if let Some(pt) = project_pt(lon, lat, geo_ctx) {
                    pr.push(pt);
                }
            }
            if pr.len() >= 3 {
                p_rings.push(pr);
            }
        }
        projected_features.push(p_rings);
    }

    match cfg.kind {
        CartogramKind::Dorling => {
            // Optional muted footprint background
            if cfg.show_background {
                let bg_fill = if dark {
                    Color::from_rgba8(0x28, 0x30, 0x3d, 110)
                } else {
                    Color::from_rgba8(0xe5, 0xe7, 0xeb, 130)
                };
                let bg_edge = if dark {
                    Color::from_rgba8(0x47, 0x55, 0x69, 120)
                } else {
                    Color::from_rgba8(0x94, 0xa3, 0xb8, 120)
                };
                for rings in rings_per_feature {
                    for ring in rings {
                        if ring.len() >= 3 {
                            ax.add_patch(PatchSpec::Polygon {
                                points: ring.iter().map(|&(lo, la)| [lo, la]).collect(),
                                facecolor: bg_fill,
                                edgecolor: Some(bg_edge),
                                edgewidth: 0.35,
                                alpha: 0.55,
                                hatch: HatchPattern::None,
                                zorder: Some(cfg.zorder - 1),
                                exclude_from_bounds: false,
                            });
                        }
                    }
                }
            }

            let mut active_indices = Vec::new();
            let mut centroids = Vec::new();
            let mut bboxes = Vec::new();
            let mut active_vals = Vec::new();

            let mut g_min_x = f64::INFINITY;
            let mut g_max_x = f64::NEG_INFINITY;
            let mut g_min_y = f64::INFINITY;
            let mut g_max_y = f64::NEG_INFINITY;

            for (i, (p_rings, &v)) in projected_features.iter().zip(values.iter()).enumerate() {
                if p_rings.is_empty() || !v.is_finite() || v <= 0.0 {
                    continue;
                }
                let (_, c) = feature_area_centroid(p_rings);
                let mut fx0 = f64::INFINITY;
                let mut fx1 = f64::NEG_INFINITY;
                let mut fy0 = f64::INFINITY;
                let mut fy1 = f64::NEG_INFINITY;
                for r in p_rings {
                    for p in r {
                        fx0 = fx0.min(p[0]);
                        fx1 = fx1.max(p[0]);
                        fy0 = fy0.min(p[1]);
                        fy1 = fy1.max(p[1]);
                    }
                }
                g_min_x = g_min_x.min(fx0);
                g_max_x = g_max_x.max(fx1);
                g_min_y = g_min_y.min(fy0);
                g_max_y = g_max_y.max(fy1);

                active_indices.push(i);
                centroids.push(c);
                bboxes.push([fx0, fy0, fx1, fy1]);
                active_vals.push(v);
            }

            if active_indices.is_empty() {
                return Ok(CartogramResult {
                    kind: CartogramKind::Dorling,
                    vmin,
                    vmax,
                    circles: Vec::new(),
                    max_overlap: 0.0,
                    initial_area_error: 0.0,
                    final_area_error: 0.0,
                    deformed_areas: Vec::new(),
                    target_areas: Vec::new(),
                });
            }

            let bbox_area = ((g_max_x - g_min_x).max(1e-3)) * ((g_max_y - g_min_y).max(1e-3));
            let target_total_circle_area = bbox_area * cfg.area_scale.clamp(0.05, 0.85);
            let sum_vals: f64 = active_vals.iter().sum();
            let radii: Vec<f64> = active_vals
                .iter()
                .map(|&v| ((target_total_circle_area * (v / sum_vals)) / PI).sqrt())
                .collect();

            let proj_bounds = geo_ctx.map(|(p, _)| plotato_geo::projection_bounds(p));
            let (positions, max_overlap) = solve_dorling_layout_bounded(
                &centroids,
                &radii,
                &bboxes,
                cfg.padding,
                cfg.max_iter,
                proj_bounds,
            );

            let mut circles = Vec::with_capacity(active_indices.len());
            let n_seg = 48usize;
            for (k, &orig_idx) in active_indices.iter().enumerate() {
                let cx = positions[k][0];
                let cy = positions[k][1];
                let r = radii[k];
                let cv = col_src[orig_idx];
                let col = if cv.is_finite() {
                    let t = ax.config.color_norm.normalize(cv, vmin, vmax);
                    cmap.sample(t)
                } else {
                    Color::from_rgba8(0x94, 0xa3, 0xb8, 255)
                };
                let lbl = labels
                    .and_then(|ls| ls.get(orig_idx))
                    .cloned()
                    .unwrap_or_default();

                // Sample undistorted circle in projected space and map back to axes coordinates
                let mut poly_pts = Vec::with_capacity(n_seg);
                for s in 0..n_seg {
                    let ang = TAU * (s as f64) / (n_seg as f64);
                    let px = cx + r * ang.cos();
                    let py = cy + r * ang.sin();
                    if let Some(pt) = unproject_pt(px, py, geo_ctx) {
                        poly_pts.push(pt);
                    }
                }
                if poly_pts.len() >= 3 {
                    ax.add_patch(PatchSpec::Polygon {
                        points: poly_pts,
                        facecolor: col,
                        edgecolor,
                        edgewidth,
                        alpha,
                        hatch: HatchPattern::None,
                        zorder: Some(cfg.zorder),
                        exclude_from_bounds: false,
                    });
                }

                if cfg.show_labels
                    && !lbl.trim().is_empty()
                    && let Some(center_pt) = unproject_pt(cx, cy, geo_ctx)
                {
                    let lum = 0.2126 * col.r + 0.7152 * col.g + 0.0722 * col.b;
                    let text_col = if lum < 0.45 {
                        Color::WHITE
                    } else {
                        Color::from_rgba8(0x11, 0x18, 0x27, 255)
                    };
                    ax.annotations.push(AnnotationSpec {
                        text: lbl.clone(),
                        x: center_pt[0],
                        y: center_pt[1],
                        color: Some(text_col),
                        font_size: Some(cfg.label_fontsize.clamp(5.0, 14.0)),
                        align: TextAlign::Center,
                        valign: TextVAlign::Center,
                        font_weight: FontWeight::Bold,
                        italic: false,
                        linespacing: None,
                        in_axes_fraction: false,
                        rotation_deg: 0.0,
                        border_color: None,
                        border_width: 0.0,
                        bbox_facecolor: None,
                        bbox_edgecolor: None,
                        bbox_pad: 0.0,
                        bbox_radius_pt: None,
                        bbox_linewidth: None,
                        clip_on: Some(true),
                        font_family: None,
                    });
                }

                circles.push(DorlingCircle {
                    x: cx,
                    y: cy,
                    radius: r,
                    orig_x: centroids[k][0],
                    orig_y: centroids[k][1],
                    value: active_vals[k],
                    color_value: cv,
                    label: lbl,
                    color_hex: col.to_hex(),
                });
            }

            if geo_ctx.is_none() {
                ax.config.aspect = Some(1.0);
            }

            Ok(CartogramResult {
                kind: CartogramKind::Dorling,
                vmin,
                vmax,
                circles,
                max_overlap,
                initial_area_error: 0.0,
                final_area_error: 0.0,
                deformed_areas: Vec::new(),
                target_areas: Vec::new(),
            })
        }
        CartogramKind::Contiguous => {
            let (deformed, initial_err, final_err, deformed_areas, target_areas) =
                solve_contiguous_cartogram(
                    &projected_features,
                    values,
                    cfg.grid_size,
                    cfg.diffusion_passes,
                );

            let missing_col = if dark {
                Color::from_rgba8(0x2b, 0x31, 0x3c, 255)
            } else {
                Color::from_rgba8(0xe4, 0xe0, 0xd8, 255)
            };

            for (i, rings) in deformed.iter().enumerate() {
                let cv = col_src[i];
                let col = if cv.is_finite() {
                    let t = ax.config.color_norm.normalize(cv, vmin, vmax);
                    cmap.sample(t)
                } else {
                    missing_col
                };
                for ring in rings {
                    let mut pts = Vec::with_capacity(ring.len());
                    for p in ring {
                        if let Some(u) = unproject_pt(p[0], p[1], geo_ctx) {
                            pts.push(u);
                        }
                    }
                    if pts.len() >= 3 {
                        ax.add_patch(PatchSpec::Polygon {
                            points: pts,
                            facecolor: col,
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

            if geo_ctx.is_none() {
                ax.config.aspect = Some(1.0);
            }

            Ok(CartogramResult {
                kind: CartogramKind::Contiguous,
                vmin,
                vmax,
                circles: Vec::new(),
                max_overlap: 0.0,
                initial_area_error: initial_err,
                final_area_error: final_err,
                deformed_areas,
                target_areas,
            })
        }
    }
}

/// Apply a country-level Dorling or Contiguous cartogram over Natural Earth countries.
pub fn apply_country_cartogram(
    ax: &mut AxesSpec,
    country_values: &[(&str, f64)],
    country_color_values: Option<&[(&str, f64)]>,
    cfg: &CartogramConfig,
    theme: &Theme,
    resolution: NaturalEarthResolution,
    cache_dir: Option<&Path>,
) -> Result<CartogramResult, CoreError> {
    let loaded =
        load_natural_earth_countries(resolution, cache_dir).map_err(CoreError::InvalidSpec)?;
    let countries = loaded.countries;

    let mut val_map: HashMap<String, f64> = HashMap::with_capacity(country_values.len());
    for &(q, v) in country_values {
        if let Some(rec) = plotato_geo::find_country(q) {
            val_map.insert(rec.iso_a3.to_ascii_uppercase(), v);
        } else {
            val_map.insert(q.trim().to_ascii_uppercase(), v);
        }
    }

    let col_map: Option<HashMap<String, f64>> = country_color_values.map(|pairs| {
        let mut m = HashMap::with_capacity(pairs.len());
        for &(q, v) in pairs {
            if let Some(rec) = plotato_geo::find_country(q) {
                m.insert(rec.iso_a3.to_ascii_uppercase(), v);
            } else {
                m.insert(q.trim().to_ascii_uppercase(), v);
            }
        }
        m
    });

    let mut rings = Vec::with_capacity(countries.len());
    let mut vals = Vec::with_capacity(countries.len());
    let mut cols = Vec::with_capacity(countries.len());
    let mut lbls = Vec::with_capacity(countries.len());

    for rec in &countries {
        let lookup = |m: &HashMap<String, f64>| {
            m.get(&rec.iso_a3.to_ascii_uppercase())
                .or_else(|| m.get(&rec.iso_a2.to_ascii_uppercase()))
                .or_else(|| m.get(&rec.name.to_ascii_uppercase()))
                .copied()
                .unwrap_or(f64::NAN)
        };
        let v = lookup(&val_map);
        if cfg.kind == CartogramKind::Dorling && (!v.is_finite() || v <= 0.0) {
            // Keep unmatched countries out of active Dorling circles unless background enabled
            rings.push(rec.rings.clone());
            vals.push(f64::NAN);
            cols.push(f64::NAN);
            lbls.push(rec.iso_a3.clone());
        } else {
            rings.push(rec.rings.clone());
            vals.push(v);
            cols.push(col_map.as_ref().map(lookup).unwrap_or(v));
            lbls.push(rec.iso_a3.clone());
        }
    }

    apply_cartogram(
        ax,
        &rings,
        &vals,
        col_map.as_ref().map(|_| cols.as_slice()),
        Some(&lbls),
        cfg,
        theme,
    )
}

fn prop_f64(props: &serde_json::Map<String, Value>, key: &str) -> f64 {
    match props.get(key) {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => s.trim().parse::<f64>().unwrap_or(f64::NAN),
        _ => f64::NAN,
    }
}

/// Apply a GeoJSON or TopoJSON cartogram keyed by `value_property` (and optional `color_property`).
pub fn apply_geojson_cartogram(
    ax: &mut AxesSpec,
    geo_json: &str,
    value_property: &str,
    color_property: Option<&str>,
    label_property: Option<&str>,
    cfg: &CartogramConfig,
    theme: &Theme,
) -> Result<CartogramResult, CoreError> {
    let features = parse_geo_features_auto(geo_json, None).map_err(CoreError::InvalidSpec)?;
    let mut rings = Vec::with_capacity(features.len());
    let mut vals = Vec::with_capacity(features.len());
    let mut cols = Vec::with_capacity(features.len());
    let mut lbls = Vec::with_capacity(features.len());
    for feat in features {
        let v = prop_f64(&feat.properties, value_property);
        let c = color_property
            .map(|k| prop_f64(&feat.properties, k))
            .unwrap_or(v);
        let l = label_property
            .and_then(|k| feat.properties.get(k).and_then(Value::as_str))
            .map(ToOwned::to_owned)
            .or_else(|| feat.id.clone())
            .unwrap_or_default();
        rings.push(feat.rings);
        vals.push(v);
        cols.push(c);
        lbls.push(l);
    }
    apply_cartogram(
        ax,
        &rings,
        &vals,
        color_property.map(|_| cols.as_slice()),
        Some(&lbls),
        cfg,
        theme,
    )
}
