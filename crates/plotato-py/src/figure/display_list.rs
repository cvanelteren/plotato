//! PyO3 `DisplayList` bindings on [`FigureHandle`] (JSON IR + zero-copy RGBA8 raster).

use numpy::{PyReadonlyArray3, PyUntypedArrayMethods};
use plotato_core::display_list::{CoordSpace, DisplayList, DisplayRect, PaintCmd};
use plotato_core::svg::{
    SvgAnchor, SvgAnchorSpace, SvgOptions, SvgPlacement, compile_svg_to_display_list,
};

use super::FigureHandle;
use super::helpers::prelude::*;

fn parse_coord_space(
    py: Python<'_>,
    space: &str,
    anchor_x: f64,
    anchor_y: f64,
) -> PyResult<CoordSpace> {
    match space.trim().to_ascii_lowercase().as_str() {
        "data" => Ok(CoordSpace::Data),
        "axes_fraction" | "axes" | "fraction" => Ok(CoordSpace::AxesFraction),
        "points_offset" | "points_offset_from_data" | "offset" => {
            if !anchor_x.is_finite() || !anchor_y.is_finite() {
                return Err(crate::errors::spec_err(
                    py,
                    "DisplayList: points_offset anchor_x and anchor_y must be finite",
                ));
            }
            Ok(CoordSpace::PointsOffsetFromData {
                x: anchor_x,
                y: anchor_y,
            })
        }
        "points_offset_axes" | "points_offset_from_axes_fraction" | "axes_offset" => {
            if !anchor_x.is_finite() || !anchor_y.is_finite() {
                return Err(crate::errors::spec_err(
                    py,
                    "DisplayList: points_offset_axes anchor_x and anchor_y must be finite",
                ));
            }
            Ok(CoordSpace::PointsOffsetFromAxesFraction {
                x: anchor_x,
                y: anchor_y,
            })
        }
        other => Err(crate::errors::spec_err(
            py,
            format!(
                "DisplayList: unknown coordinate space {other:?}; expected 'data', 'axes_fraction', 'points_offset', or 'points_offset_axes'"
            ),
        )),
    }
}

#[pymethods]
impl FigureHandle {
    /// Attach a backend-agnostic 2D `DisplayList` decoded from UTF-8 JSON to `axes_id`.
    #[pyo3(signature = (axes_id, display_list_json, label = None, legend_color = None, zorder = None))]
    pub fn add_display_list_json(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        display_list_json: &str,
        label: Option<String>,
        legend_color: Option<String>,
        zorder: Option<i32>,
    ) -> PyResult<usize> {
        let display_list: DisplayList = serde_json::from_str(display_list_json).map_err(|e| {
            crate::errors::spec_err(py, format!("invalid DisplayList JSON payload: {e}"))
        })?;
        display_list
            .validate()
            .map_err(|e| crate::errors::map_core_err(py, e))?;
        let parsed_color = match legend_color {
            Some(ref c) => Some(parse_color_spec(c, None)?),
            None => None,
        };
        let ax = self.axes_mut(axes_id)?;
        let series_idx = ax.series.len();
        ax.series.push(SeriesSpec::DisplayList {
            display_list,
            label,
            legend_color: parsed_color,
            zorder: zorder.unwrap_or(series_idx as i32),
        });
        Ok(series_idx)
    }

    /// Attach a zero-copy NumPy `(H, W, 4)` `uint8` RGBA raster as a `DisplayList` layer.
    #[pyo3(signature = (
        axes_id,
        x,
        y,
        width,
        height,
        rgba,
        space = "data",
        anchor_x = 0.0,
        anchor_y = 0.0,
        alpha = 1.0,
        interpolation = "bilinear",
        label = None,
        legend_color = None,
        zorder = None,
        rotation_deg = 0.0,
        clip_on = true,
        exclude_from_bounds = false,
        tight_bounds = false
    ))]
    pub fn add_display_list_raster(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        rgba: PyReadonlyArray3<'_, u8>,
        space: &str,
        anchor_x: f64,
        anchor_y: f64,
        alpha: f32,
        interpolation: &str,
        label: Option<String>,
        legend_color: Option<String>,
        zorder: Option<i32>,
        rotation_deg: f64,
        clip_on: bool,
        exclude_from_bounds: bool,
        tight_bounds: bool,
    ) -> PyResult<usize> {
        let shape = rgba.shape();
        if shape.len() != 3 || shape[2] != 4 {
            return Err(crate::errors::data_err(
                py,
                format!("DisplayList raster expects shape (H, W, 4) uint8 array, got {shape:?}"),
            ));
        }
        let h = shape[0];
        let w = shape[1];
        if h == 0 || w == 0 {
            return Err(crate::errors::data_err(
                py,
                "DisplayList raster height and width must be positive",
            ));
        }
        let width_u32 = u32::try_from(w).map_err(|_| {
            crate::errors::spec_err(py, format!("DisplayList raster width {w} exceeds u32::MAX"))
        })?;
        let height_u32 = u32::try_from(h).map_err(|_| {
            crate::errors::spec_err(
                py,
                format!("DisplayList raster height {h} exceeds u32::MAX"),
            )
        })?;
        if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
            return Err(crate::errors::spec_err(
                py,
                format!("DisplayList raster alpha must be finite and in [0, 1], got {alpha}"),
            ));
        }
        if !rotation_deg.is_finite() {
            return Err(crate::errors::spec_err(
                py,
                format!("DisplayList raster rotation_deg must be finite, got {rotation_deg}"),
            ));
        }

        let coord_space = parse_coord_space(py, space, anchor_x, anchor_y)?;
        let interp = parse_interpolation(interpolation)?;
        let parsed_color = match legend_color {
            Some(ref c) => Some(parse_color_spec(c, None)?),
            None => None,
        };

        let pixels: Vec<u8> = if let Ok(slice) = rgba.as_slice() {
            slice.to_vec()
        } else {
            let view = rgba.as_array();
            let mut out = Vec::with_capacity(h * w * 4);
            for row in 0..h {
                for col in 0..w {
                    out.push(view[[row, col, 0]]);
                    out.push(view[[row, col, 1]]);
                    out.push(view[[row, col, 2]]);
                    out.push(view[[row, col, 3]]);
                }
            }
            out
        };

        let display_list = DisplayList {
            commands: vec![PaintCmd::Raster {
                rect: DisplayRect::new(x, y, width, height),
                width: width_u32,
                height: height_u32,
                rgba: pixels,
                alpha,
                interpolation: interp,
                rotation_deg,
                space: coord_space,
            }],
            bounds_override: None,
            exclude_from_bounds,
            clip_on,
            tight_bounds,
        };
        display_list
            .validate()
            .map_err(|e| crate::errors::map_core_err(py, e))?;

        let ax = self.axes_mut(axes_id)?;
        let series_idx = ax.series.len();
        ax.series.push(SeriesSpec::DisplayList {
            display_list,
            label,
            legend_color: parsed_color,
            zorder: zorder.unwrap_or(series_idx as i32),
        });
        Ok(series_idx)
    }

    /// Compile and attach a sanitized vector SVG overlay directly as a `DisplayList` layer.
    #[pyo3(signature = (
        axes_id,
        svg_xml,
        mode = "anchored",
        x = 0.0,
        y = 0.0,
        x1 = 1.0,
        y1 = 1.0,
        space = "data",
        size_pt = None,
        width_pt = None,
        height_pt = None,
        anchor = "center",
        color = None,
        alpha = 1.0,
        rotation_deg = 0.0,
        clip_on = true,
        exclude_from_bounds = None,
        reference_size_pt = 24.0,
        zorder = None,
        label = None
    ))]
    pub fn add_svg_overlay(
        &mut self,
        py: Python<'_>,
        axes_id: usize,
        svg_xml: &str,
        mode: &str,
        x: f64,
        y: f64,
        x1: f64,
        y1: f64,
        space: &str,
        size_pt: Option<f64>,
        width_pt: Option<f64>,
        height_pt: Option<f64>,
        anchor: &str,
        color: Option<String>,
        alpha: f32,
        rotation_deg: f64,
        clip_on: bool,
        exclude_from_bounds: Option<bool>,
        reference_size_pt: f64,
        zorder: Option<i32>,
        label: Option<String>,
    ) -> PyResult<usize> {
        let parsed_color = match color {
            Some(ref c) => Some(parse_color_spec(c, None)?),
            None => None,
        };
        let space_key = space.trim().to_ascii_lowercase();
        let (placement, default_exclude) = match mode.trim().to_ascii_lowercase().as_str() {
            "anchored" => {
                let anchor_parsed =
                    SvgAnchor::parse(anchor).map_err(|e| crate::errors::map_core_err(py, e))?;
                let anchor_space = match space_key.as_str() {
                    "data" => SvgAnchorSpace::Data,
                    "axes_fraction" | "axes" | "fraction" => SvgAnchorSpace::AxesFraction,
                    other => {
                        return Err(crate::errors::spec_err(
                            py,
                            format!(
                                "SVG overlay: unknown space {other:?}; expected 'data' or 'axes_fraction'"
                            ),
                        ));
                    }
                };
                (
                    SvgPlacement::Anchored {
                        x,
                        y,
                        space: anchor_space,
                        size_pt,
                        width_pt,
                        height_pt,
                        anchor: anchor_parsed,
                    },
                    true,
                )
            }
            "extent" => {
                let cs = match space_key.as_str() {
                    "data" => CoordSpace::Data,
                    "axes_fraction" | "axes" | "fraction" => CoordSpace::AxesFraction,
                    other => {
                        return Err(crate::errors::spec_err(
                            py,
                            format!(
                                "SVG overlay: unknown space {other:?}; expected 'data' or 'axes_fraction'"
                            ),
                        ));
                    }
                };
                (
                    SvgPlacement::Extent {
                        xmin: x,
                        xmax: x1,
                        ymin: y,
                        ymax: y1,
                        space: cs,
                        reference_size_pt,
                    },
                    cs != CoordSpace::Data,
                )
            }
            other => {
                return Err(crate::errors::spec_err(
                    py,
                    format!("SVG overlay: unknown mode {other:?}; expected 'anchored' or 'extent'"),
                ));
            }
        };

        let opts = SvgOptions {
            placement,
            color: parsed_color,
            alpha,
            rotation_deg,
            clip_on,
            exclude_from_bounds: exclude_from_bounds.unwrap_or(default_exclude),
        };
        let display_list = compile_svg_to_display_list(svg_xml, &opts)
            .map_err(|e| crate::errors::map_core_err(py, e))?;

        let ax = self.axes_mut(axes_id)?;
        let series_idx = ax.series.len();
        ax.series.push(SeriesSpec::DisplayList {
            display_list,
            label,
            legend_color: parsed_color,
            zorder: zorder.unwrap_or(series_idx as i32),
        });
        Ok(series_idx)
    }
}
