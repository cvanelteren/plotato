//! Styling profile for vector painter's-sort 3D lowering and orthographic 2D globe 3D lowering.

use crate::CoreError;
use crate::norm::ColorNorm;
use crate::spec::{FigureSpec, SeriesSpec};
use glam::Vec3;
use plotato_geo::{OrthoBasis, map_globe_3d_unit};
use plotato_style::{Color, Colormap, Theme};

/// Per-backend styling constants for painter's-sort 3D lowering (SVG vs PDF).
#[derive(Debug, Clone, Copy)]
pub struct Vector3dProfile {
    pub light_dir: [f32; 3],
    pub ambient: f32,
    pub diffuse: f32,
    pub skip_tiny_normal: bool,
    pub bake_alpha_into_color: bool,
    pub wireframe_use_theme_edge: bool,
    pub wireframe_width: f64,
    pub seam_stroke_width: f64,
    pub always_seam_stroke_single_solid: bool,
    pub point_stroke_alpha_factor: f32,
    pub point_stroke_width: f64,
    pub strict_colormap: bool,
    pub expand_constant_bounds: bool,
}

fn fallback_colormap() -> Colormap {
    Colormap::by_name("viridis")
        .unwrap_or_else(|_| Colormap::from_stops("fallback", &[Color::BLACK, Color::WHITE]))
}

impl Vector3dProfile {
    /// Profile matching the SVG 3D backend bit-for-bit.
    pub const SVG: Self = Self {
        light_dir: [0.38, -0.52, 0.76],
        ambient: 0.58,
        diffuse: 0.42,
        skip_tiny_normal: true,
        bake_alpha_into_color: false,
        wireframe_use_theme_edge: false,
        wireframe_width: 0.45,
        seam_stroke_width: 0.25,
        always_seam_stroke_single_solid: false,
        point_stroke_alpha_factor: 0.45,
        point_stroke_width: 0.35,
        strict_colormap: true,
        expand_constant_bounds: false,
    };

    /// Profile matching the PDF 3D backend bit-for-bit.
    pub const PDF: Self = Self {
        light_dir: [0.4, 0.3, 0.85],
        ambient: 0.84,
        diffuse: 0.16,
        skip_tiny_normal: false,
        bake_alpha_into_color: true,
        wireframe_use_theme_edge: true,
        wireframe_width: 0.4,
        seam_stroke_width: 0.2,
        always_seam_stroke_single_solid: true,
        point_stroke_alpha_factor: 0.3,
        point_stroke_width: 0.3,
        strict_colormap: false,
        expand_constant_bounds: true,
    };

    pub(crate) fn resolve_cmap(
        &self,
        spec: &FigureSpec,
        name: &str,
        fallback_name: &str,
    ) -> Result<Colormap, CoreError> {
        if self.strict_colormap {
            spec.resolve_colormap(name)
        } else {
            Ok(spec
                .resolve_colormap(name)
                .or_else(|_| spec.resolve_colormap(fallback_name))
                .unwrap_or_else(|_| fallback_colormap()))
        }
    }

    pub(crate) fn resolve_bounds(
        &self,
        values: &[f64],
        vmin: Option<f64>,
        vmax: Option<f64>,
    ) -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in values {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        let (dmin, dmax) = if !lo.is_finite() || !hi.is_finite() {
            (0.0, 1.0)
        } else if self.expand_constant_bounds && (hi - lo).abs() < 1e-15 {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        };
        if self.expand_constant_bounds {
            (vmin.unwrap_or(dmin), vmax.unwrap_or(dmax))
        } else {
            (
                vmin.filter(|v| v.is_finite()).unwrap_or(dmin),
                vmax.filter(|v| v.is_finite()).unwrap_or(dmax),
            )
        }
    }

    pub(crate) fn shade(
        &self,
        color: Color,
        normal: Vec3,
        light_dir: Vec3,
        alpha_mul: f32,
    ) -> Color {
        if self.skip_tiny_normal {
            let len_sq = normal.length_squared();
            if len_sq <= 1e-12 || !len_sq.is_finite() {
                return color;
            }
            let ndotl = normal.normalize().dot(light_dir).abs();
            let factor = self.ambient + self.diffuse * ndotl;
            Color::rgba(
                (color.r * factor).clamp(0.0, 1.0),
                (color.g * factor).clamp(0.0, 1.0),
                (color.b * factor).clamp(0.0, 1.0),
                color.a,
            )
        } else {
            let n = normal.normalize_or_zero();
            let shade = (self.ambient + self.diffuse * n.dot(light_dir).abs()).clamp(0.0, 1.0);
            let out_a = if self.bake_alpha_into_color {
                color.a * alpha_mul
            } else {
                color.a
            };
            Color::rgba(color.r * shade, color.g * shade, color.b * shade, out_a)
        }
    }

    pub(crate) fn surface_stroke(
        &self,
        shaded: Color,
        wireframe: bool,
        alpha: f32,
        single_solid: bool,
        theme: &Theme,
    ) -> Option<(Color, f64)> {
        let a_mul = alpha.clamp(0.0, 1.0);
        if wireframe {
            let col = if self.wireframe_use_theme_edge {
                theme.axes_edgecolor.with_alpha(0.45 * a_mul)
            } else {
                Color::from_rgba8(30, 34, 42, 165)
            };
            Some((col, self.wireframe_width))
        } else if (single_solid && self.always_seam_stroke_single_solid) || a_mul >= 0.99 {
            Some((shaded, self.seam_stroke_width))
        } else {
            None
        }
    }

    pub(crate) fn mesh_stroke(
        &self,
        shaded: Color,
        alpha: f32,
        single_solid: bool,
    ) -> Option<(Color, f64)> {
        let a_mul = alpha.clamp(0.0, 1.0);
        if (single_solid && self.always_seam_stroke_single_solid) || a_mul >= 0.99 {
            Some((shaded, self.seam_stroke_width))
        } else {
            None
        }
    }
}

/// Sink for orthographic-projected `Line3D` / `Scatter3D` series on a 2D vector globe (SVG / PDF).
pub trait OrthoGlobe3dSink {
    fn map_ortho(&self, px: f64, py: f64) -> Option<[f64; 2]>;
    fn strict_colormap(&self) -> bool {
        true
    }
    fn emit_polyline_runs(
        &mut self,
        runs: &[Vec<[f64; 2]>],
        color: Color,
        linewidth: f64,
        alpha: f32,
    );
    fn emit_scatter_point(&mut self, pos: [f64; 2], radius_pt: f64, color: Color, alpha: f32);
}

/// Lower `SeriesSpec::Line3D` and `SeriesSpec::Scatter3D` onto an orthographic 2D globe.
/// Returns `Ok(true)` if the series was handled, `Ok(false)` for non-3D series.
pub fn try_lower_ortho_globe_3d_series(
    spec: &FigureSpec,
    series: &SeriesSpec,
    basis: Option<&OrthoBasis>,
    color_norm: &ColorNorm,
    theme: &Theme,
    sink: &mut impl OrthoGlobe3dSink,
) -> Result<bool, CoreError> {
    match series {
        SeriesSpec::Line3D {
            x,
            y,
            z,
            color,
            linewidth,
            alpha,
            ..
        } => {
            if let Some(b) = basis {
                let n = x.len().min(y.len()).min(z.len());
                let mut runs: Vec<Vec<[f64; 2]>> = Vec::new();
                let mut cur: Vec<[f64; 2]> = Vec::new();
                for i in 0..n {
                    if let Some(u) = map_globe_3d_unit(x[i], y[i], z[i])
                        && OrthoBasis::dot3(u, b.view_dir) >= 0.0
                    {
                        let p = b.project(u);
                        if let Some(mp) = sink.map_ortho(p[0], p[1]) {
                            cur.push(mp);
                            continue;
                        }
                    }
                    if !cur.is_empty() {
                        runs.push(std::mem::take(&mut cur));
                    }
                }
                if !cur.is_empty() {
                    runs.push(cur);
                }
                sink.emit_polyline_runs(&runs, *color, *linewidth, *alpha);
            }
            Ok(true)
        }
        SeriesSpec::Scatter3D {
            x,
            y,
            z,
            sizes,
            color,
            c_values,
            colormap,
            vmin,
            vmax,
            alpha,
            ..
        } => {
            if let Some(b) = basis {
                let n = x.len().min(y.len()).min(z.len());
                let profile = if sink.strict_colormap() {
                    Vector3dProfile::SVG
                } else {
                    Vector3dProfile::PDF
                };
                let cmap_ctx = if let Some(cv) = c_values.as_deref() {
                    let name = colormap.as_deref().unwrap_or(&theme.cmap_sequential);
                    let cmap = profile.resolve_cmap(spec, name, &theme.cmap_sequential)?;
                    let (lo, hi) = profile.resolve_bounds(cv, *vmin, *vmax);
                    Some((cv, cmap, lo, hi))
                } else {
                    None
                };
                let default_area = theme.marker_size * theme.marker_size;
                for i in 0..n {
                    let Some(u) = map_globe_3d_unit(x[i], y[i], z[i]) else {
                        continue;
                    };
                    if OrthoBasis::dot3(u, b.view_dir) < 0.0 {
                        continue;
                    }
                    let p = b.project(u);
                    let Some(mp) = sink.map_ortho(p[0], p[1]) else {
                        continue;
                    };
                    let area = if sizes.is_empty() {
                        default_area
                    } else if sizes.len() == 1 {
                        sizes[0]
                    } else {
                        sizes.get(i).copied().unwrap_or(default_area)
                    };
                    if !area.is_finite() || area <= 0.0 {
                        continue;
                    }
                    let pt_col = if let Some((cv, ref cmap, lo, hi)) = cmap_ctx {
                        let val = cv.get(i).copied().unwrap_or(f64::NAN);
                        if !val.is_finite() {
                            continue;
                        }
                        cmap.sample(color_norm.normalize(val, lo, hi))
                    } else {
                        *color
                    };
                    sink.emit_scatter_point(mp, 0.5 * area.sqrt(), pt_col, *alpha);
                }
            }
            Ok(true)
        }
        _ => Ok(false),
    }
}
