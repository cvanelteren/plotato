//! Extra axes titles, override clearing, visibility, axisbelow, and figure facecolor.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (
        axes_id,
        ltitle = None,
        rtitle = None,
        ultitle = None,
        uctitle = None,
        urtitle = None,
        lltitle = None,
        lctitle = None,
        lrtitle = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_extra_titles(
        &mut self,
        axes_id: usize,
        ltitle: Option<String>,
        rtitle: Option<String>,
        ultitle: Option<String>,
        uctitle: Option<String>,
        urtitle: Option<String>,
        lltitle: Option<String>,
        lctitle: Option<String>,
        lrtitle: Option<String>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if let Some(v) = ltitle {
            ax.config.ltitle = Some(v);
        }
        if let Some(v) = rtitle {
            ax.config.rtitle = Some(v);
        }
        if let Some(v) = ultitle {
            ax.config.ultitle = Some(v);
        }
        if let Some(v) = uctitle {
            ax.config.uctitle = Some(v);
        }
        if let Some(v) = urtitle {
            ax.config.urtitle = Some(v);
        }
        if let Some(v) = lltitle {
            ax.config.lltitle = Some(v);
        }
        if let Some(v) = lctitle {
            ax.config.lctitle = Some(v);
        }
        if let Some(v) = lrtitle {
            ax.config.lrtitle = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        clear_facecolor = false,
        clear_xticks = false,
        clear_yticks = false,
        clear_grid = false,
        clear_minor_ticks = false
    ))]
    pub fn clear_axes_overrides(
        &mut self,
        axes_id: usize,
        clear_facecolor: bool,
        clear_xticks: bool,
        clear_yticks: bool,
        clear_grid: bool,
        clear_minor_ticks: bool,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if clear_facecolor {
            ax.config.facecolor = None;
        }
        if clear_xticks {
            ax.config.xticks = None;
            ax.config.xticklabels = None;
        }
        if clear_yticks {
            ax.config.yticks = None;
            ax.config.yticklabels = None;
        }
        if clear_grid {
            ax.config.grid_x = None;
            ax.config.grid_y = None;
            ax.config.grid_minor_x = None;
            ax.config.grid_minor_y = None;
        }
        if clear_minor_ticks {
            ax.config.minor_ticks_x = None;
            ax.config.minor_ticks_y = None;
        }
        Ok(())
    }

    #[pyo3(signature = (axes_id, axis_on = None, frame_on = None, internal_backing_canvas = None))]
    pub fn set_axes_visibility(
        &mut self,
        axes_id: usize,
        axis_on: Option<bool>,
        frame_on: Option<bool>,
        internal_backing_canvas: Option<bool>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        if let Some(v) = axis_on {
            ax.config.axis_on = v;
        }
        if let Some(v) = frame_on {
            ax.config.frame_on = v;
        }
        if let Some(v) = internal_backing_canvas {
            ax.config.internal_backing_canvas = v;
        }
        Ok(())
    }

    pub fn set_axes_axisbelow(&mut self, axes_id: usize, mode: &str) -> PyResult<()> {
        let parsed = match mode.trim().to_ascii_lowercase().as_str() {
            "below" | "true" => plotato_core::AxisBelow::Below,
            "line" => plotato_core::AxisBelow::Line,
            "above" | "false" => plotato_core::AxisBelow::Above,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "axisbelow must be 'below', 'line', or 'above', got {mode:?}"
                )));
            }
        };
        let ax = self.axes_mut(axes_id)?;
        ax.config.axisbelow = parsed;
        Ok(())
    }

    pub fn get_figure_facecolor_override(&self) -> Option<String> {
        self.spec
            .theme_override
            .as_ref()
            .and_then(|ov| ov.figure_facecolor)
            .map(|c| {
                if c.a <= 0.0 {
                    "none".to_string()
                } else {
                    let r = (c.r.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let g = (c.g.clamp(0.0, 1.0) * 255.0).round() as u8;
                    let b = (c.b.clamp(0.0, 1.0) * 255.0).round() as u8;
                    if c.a < 0.999 {
                        let a = (c.a.clamp(0.0, 1.0) * 255.0).round() as u8;
                        format!("#{r:02x}{g:02x}{b:02x}{a:02x}")
                    } else {
                        format!("#{r:02x}{g:02x}{b:02x}")
                    }
                }
            })
    }

    pub fn set_figure_facecolor_override(&mut self, color: Option<&str>) -> PyResult<()> {
        let parsed = match color {
            None => None,
            Some(raw) => {
                let low = raw.trim().to_ascii_lowercase();
                if low == "none" || low == "transparent" {
                    Some(Color::TRANSPARENT)
                } else {
                    Some(parse_color_spec(raw, None)?)
                }
            }
        };
        if let Some(existing) = &mut self.spec.theme_override {
            existing.figure_facecolor = parsed;
        } else if let Some(col) = parsed {
            self.spec.theme_override = Some(plotato_core::ThemeOverride {
                figure_facecolor: Some(col),
                ..Default::default()
            });
        }
        Ok(())
    }
}
