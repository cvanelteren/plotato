//! 3D, polar, globe, Taylor diagram, and ternary projection setup.

use crate::figure::FigureHandle;
use crate::figure::helpers::prelude::*;
use crate::figure::helpers::*;

#[pymethods]
impl FigureHandle {
    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_axes_projection_3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::ThreeD(cam);
        Ok(())
    }

    #[pyo3(signature = (axes_id, elev = None, azim = None, distance = None, fov = None, orthographic = None))]
    pub fn set_camera3d(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        fov: Option<f64>,
        orthographic: Option<bool>,
    ) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        let mut cam = match &ax.projection {
            AxesProjection::ThreeD(c) => c.clone(),
            AxesProjection::Globe3D { camera, .. } => camera.clone(),
            AxesProjection::Cartesian2D
            | AxesProjection::Polar
            | AxesProjection::Geo { .. }
            | AxesProjection::Wcs(_)
            | AxesProjection::Taylor { .. } => Camera3D::default(),
        };
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        if let Some(v) = fov {
            cam.fov_deg = v;
        }
        if let Some(v) = orthographic {
            cam.orthographic = v;
        }
        match &mut ax.projection {
            AxesProjection::Globe3D { camera, .. } => {
                *camera = cam;
            }
            _ => {
                ax.projection = AxesProjection::ThreeD(cam);
            }
        }
        Ok(())
    }

    pub fn set_axes_projection_polar(&mut self, axes_id: usize) -> PyResult<()> {
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Polar;
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        theta0_deg = None,
        theta_dir = None,
        thetalim = None,
        r0 = None,
        r_label_pos_deg = None,
        show_r_border = None,
        r_scale_log = None,
        theta_step_deg = None,
        theta_label = None,
        r_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_polar(
        &mut self,
        axes_id: usize,
        theta0_deg: Option<f64>,
        theta_dir: Option<f64>,
        thetalim: Option<(f64, f64)>,
        r0: Option<f64>,
        r_label_pos_deg: Option<f64>,
        show_r_border: Option<bool>,
        r_scale_log: Option<bool>,
        theta_step_deg: Option<f64>,
        theta_label: Option<String>,
        r_label: Option<String>,
    ) -> PyResult<()> {
        if let Some(v) = theta0_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("theta0_deg must be finite"));
        }
        if let Some(v) = theta_dir
            && (!v.is_finite() || v == 0.0)
        {
            return Err(PyValueError::new_err(
                "theta_dir must be finite and non-zero",
            ));
        }
        if let Some((a, b)) = thetalim
            && (!a.is_finite() || !b.is_finite())
        {
            return Err(PyValueError::new_err("thetalim values must be finite"));
        }
        if let Some(v) = r0
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r0 must be finite"));
        }
        if let Some(v) = r_label_pos_deg
            && !v.is_finite()
        {
            return Err(PyValueError::new_err("r_label_pos_deg must be finite"));
        }
        if let Some(v) = theta_step_deg {
            ensure_positive_finite(v, "theta_step_deg")?;
        }
        let ax = self.axes_mut(axes_id)?;
        let p = &mut ax.config.polar;
        if let Some(v) = theta0_deg {
            p.theta0_deg = v;
        }
        if let Some(v) = theta_dir {
            p.theta_dir = v;
        }
        if let Some(v) = thetalim {
            p.thetalim = Some(v);
        }
        if let Some(v) = r0 {
            p.r0 = Some(v);
        }
        if let Some(v) = r_label_pos_deg {
            p.r_label_pos_deg = v;
        }
        if let Some(v) = show_r_border {
            p.show_r_border = v;
        }
        if let Some(v) = r_scale_log {
            p.r_scale_log = v;
        }
        if let Some(v) = theta_step_deg {
            p.theta_step_deg = Some(v);
        }
        if let Some(v) = theta_label {
            p.theta_label = Some(v);
        }
        if let Some(v) = r_label {
            p.r_label = Some(v);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        elev = None,
        azim = None,
        distance = None,
        show_coastlines = None,
        show_graticules = None,
        ocean_color = None,
        land_color = None,
        show_borders = None,
        show_rivers = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_globe(
        &mut self,
        axes_id: usize,
        elev: Option<f64>,
        azim: Option<f64>,
        distance: Option<f64>,
        show_coastlines: Option<bool>,
        show_graticules: Option<bool>,
        ocean_color: Option<&str>,
        land_color: Option<&str>,
        show_borders: Option<bool>,
        show_rivers: Option<bool>,
    ) -> PyResult<()> {
        let mut cam = Camera3D::default();
        if let Some(v) = elev {
            cam.elev_deg = v;
        }
        if let Some(v) = azim {
            cam.azim_deg = v;
        }
        if let Some(v) = distance {
            cam.distance = v;
        }
        let theme_cycle = self.spec.theme.cycle.clone();
        let ax = self.axes_mut(axes_id)?;
        let active_cycle = ax.config.cycle.as_ref().unwrap_or(&theme_cycle);
        let ocean = match ocean_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(216, 234, 246, 255),
        };
        let land = match land_color {
            Some(c) => parse_color_spec(c, Some(active_cycle))?,
            None => Color::from_rgba8(213, 222, 200, 255),
        };
        ax.projection = AxesProjection::Globe3D {
            camera: cam,
            show_coastlines: show_coastlines.unwrap_or(true),
            show_graticules: show_graticules.unwrap_or(true),
            ocean_color: ocean,
            land_color: land,
            show_borders: show_borders.unwrap_or(false),
            show_rivers: show_rivers.unwrap_or(false),
        };
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = 1,
        std_max = None,
        ref_std = None,
        show_rmsd = true,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_taylor(
        &mut self,
        axes_id: usize,
        quadrant: u8,
        std_max: Option<f64>,
        ref_std: Option<f64>,
        show_rmsd: bool,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        if !(1..=4).contains(&quadrant) {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {quadrant}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        ax.projection = AxesProjection::Taylor {
            quadrant,
            std_max,
            ref_std,
            show_rmsd,
            corr_ticks: corr_ticks.unwrap_or_default(),
            theta_unit,
            corr_label,
        };
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        quadrant = None,
        ref_std = None,
        show_rmsd = None,
        std_max = None,
        corr_ticks = None,
        theta_unit = None,
        corr_label = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn configure_taylor(
        &mut self,
        axes_id: usize,
        quadrant: Option<u8>,
        ref_std: Option<f64>,
        show_rmsd: Option<bool>,
        std_max: Option<f64>,
        corr_ticks: Option<Vec<f64>>,
        theta_unit: Option<String>,
        corr_label: Option<String>,
    ) -> PyResult<()> {
        if let Some(q) = quadrant
            && !(1..=4).contains(&q)
        {
            return Err(PyValueError::new_err(format!(
                "Taylor diagram quadrant must be in 1..=4, got {q}"
            )));
        }
        if let Some(s) = std_max {
            ensure_positive_finite(s, "std_max")?;
        }
        if let Some(r) = ref_std {
            ensure_non_negative_finite(r, "ref_std")?;
        }
        if let Some(ref ticks) = corr_ticks
            && ticks
                .iter()
                .any(|&v| !v.is_finite() || !(-1.0..=1.0).contains(&v))
        {
            return Err(PyValueError::new_err(
                "Taylor corr_ticks values must be finite and in [-1.0, 1.0]",
            ));
        }
        let ax = self.axes_mut(axes_id)?;
        let AxesProjection::Taylor {
            quadrant: q_field,
            std_max: sm_field,
            ref_std: rs_field,
            show_rmsd: sr_field,
            corr_ticks: ct_field,
            theta_unit: tu_field,
            corr_label: cl_field,
        } = &mut ax.projection
        else {
            return Err(PyValueError::new_err(format!(
                "axes {axes_id} does not use a Taylor projection"
            )));
        };
        if let Some(q) = quadrant {
            *q_field = q;
        }
        if let Some(r) = ref_std {
            *rs_field = Some(r);
        }
        if let Some(sr) = show_rmsd {
            *sr_field = sr;
        }
        if let Some(s) = std_max {
            *sm_field = Some(s);
        }
        if let Some(ct) = corr_ticks {
            *ct_field = ct;
        }
        if let Some(tu) = theta_unit {
            *tu_field = Some(tu);
        }
        if let Some(cl) = corr_label {
            *cl_field = Some(cl);
        }
        Ok(())
    }

    #[pyo3(signature = (
        axes_id,
        scale = 1.0,
        nticks = 5,
        grid = true,
        show_ticks = true,
        gridcolor = None,
        gridalpha = 0.32,
        edgecolor = None,
        tlabel = None,
        llabel = None,
        rlabel = None,
        facecolor = None
    ))]
    #[allow(clippy::too_many_arguments)]
    pub fn set_axes_projection_ternary(
        &mut self,
        axes_id: usize,
        scale: f64,
        nticks: usize,
        grid: bool,
        show_ticks: bool,
        gridcolor: Option<&str>,
        gridalpha: f32,
        edgecolor: Option<&str>,
        tlabel: Option<String>,
        llabel: Option<String>,
        rlabel: Option<String>,
        facecolor: Option<&str>,
    ) -> PyResult<()> {
        if !scale.is_finite() || scale <= 0.0 {
            return Err(PyValueError::new_err(format!(
                "ternary scale must be positive and finite, got {scale}"
            )));
        }
        let theme = self.spec.effective_theme();
        let dark = is_dark_theme(&theme);
        let cycle = self
            .axes_ref(axes_id)?
            .config
            .cycle
            .clone()
            .unwrap_or_else(|| theme.cycle.clone());
        let grid_color = gridcolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let edge_color = edgecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;
        let face_color = facecolor
            .map(|c| parse_color_spec(c, Some(&cycle)))
            .transpose()?;

        let cfg = TernaryConfig {
            scale,
            nticks: nticks.max(2),
            grid,
            show_ticks,
            grid_color,
            grid_alpha: gridalpha,
            edge_color,
            tlabel,
            llabel,
            rlabel,
        };
        let ax = self.axes_mut(axes_id)?;
        apply_ternary_frame(ax, &cfg, dark);
        if let Some(fc) = face_color {
            ax.config.facecolor = Some(fc);
        }
        Ok(())
    }
}
