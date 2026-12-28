#[allow(unused_imports)]
use super::*;

impl<'a> AxesHandle<'a> {
    /// Attach a twin-X axes (sharing this axes' x-axis with an independent y-axis)
    /// and return a chainable [`AxesHandle`] pointing to the newly created twin.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t = [0.0, 1.0, 2.0, 3.0];
    /// fig.axes(0).plot(&t, &[290.0, 302.0, 315.0, 322.0], Some("Temp")).ylabel("Temperature ($T$, K)");
    /// fig.axes(0).twinx().plot(&t, &[101.2, 99.8, 97.4, 96.1], Some("Pressure")).ylabel("Pressure ($p$, kPa)");
    /// ```
    pub fn twinx(&mut self) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let cell = self.spec().cell;
        let mut twin = AxesSpec::new(new_id, cell);
        twin.twin_kind = Some(TwinKind::TwinX);
        let ax = self.spec_mut();
        if ax.twin_x.is_none() {
            ax.twin_x = Some(Box::new(twin));
        } else {
            ax.extra_twins.push(twin);
        }
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach a twin-Y axes (sharing this axes' y-axis with an independent x-axis)
    /// and return a chainable [`AxesHandle`] pointing to the newly created twin.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).plot(&[400.0, 500.0, 600.0], &[0.15, 0.85, 0.32], Some("Absorbance"));
    /// fig.axes(0).twiny().xlabel("Photon Energy ($E$, eV)").xlim(2.07, 3.10);
    /// ```
    pub fn twiny(&mut self) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let cell = self.spec().cell;
        let mut twin = AxesSpec::new(new_id, cell);
        twin.twin_kind = Some(TwinKind::TwinY);
        let ax = self.spec_mut();
        if ax.twin_y.is_none() {
            ax.twin_y = Some(Box::new(twin));
        } else {
            ax.extra_twins.push(twin);
        }
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach a marginal panel of width `width_in` inches on `side` of this subplot
    /// and return a chainable [`AxesHandle`] pointing to the panel axes.
    ///
    /// # Arguments
    /// - `side`: Edge of the parent axes where the panel docks (`Top`, `Bottom`, `Left`, or `Right`).
    /// - `width_in`: Physical panel thickness perpendicular to `side`, in inches.
    ///
    /// # Examples
    /// ```
    /// use plotato::{Side, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// let xs = [0.2, 0.5, 0.7, 1.1, 1.4, 1.8];
    /// let ys = [1.1, 1.9, 2.3, 2.8, 3.1, 3.6];
    /// fig.axes(0).scatter(&xs, &ys, Some("Samples"));
    /// fig.axes(0).panel(Side::Top, 0.6).histogram(&xs, 6, None);
    /// ```
    pub fn panel(&mut self, side: Side, width_in: f64) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let width_pt = width_in * 72.0;
        let default_pad = self.spec.grid.panel_pad_pt.unwrap_or_else(|| {
            let theme = self.spec.effective_theme_cow();
            theme.panel_pad_em * theme.font_size
        });
        let pad_pt = if matches!(side, Side::Left) && self.spec.grid.panel_pad_pt.is_none() {
            default_pad.max(9.0)
        } else {
            default_pad
        };
        let cell = self.spec().cell;
        let panel_ax = AxesSpec::new(new_id, cell);
        self.spec_mut().panels.push(PanelSpec {
            side,
            width_pt,
            pad_pt,
            axes: Box::new(panel_ax),
            share: true,
        });
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Attach an inset axes inside this subplot at fractional bounds `[x, y, w, h]`
    /// (with optional zoom indicator lines) and return a chainable [`AxesHandle`]
    /// pointing to the inset axes.
    ///
    /// # Arguments
    /// - `bounds_frac`: Normalized `[x, y, width, height]` rectangle in `[0.0, 1.0]` host-axes coordinates.
    /// - `zoom`: Whether to draw a zoom-region box and connector lines from the host axes.
    ///
    /// # Examples
    /// ```
    /// use plotato::subplots;
    ///
    /// let mut fig = subplots(1, 1);
    /// let t: Vec<f64> = (0..80).map(|i| i as f64 * 0.1).collect();
    /// let y: Vec<f64> = t.iter().map(|v| (-0.3 * v).exp() * (3.0 * v).sin()).collect();
    /// fig.axes(0).plot(&t, &y, Some("Full Trace"));
    /// fig.axes(0).inset([0.55, 0.55, 0.4, 0.38], true).plot(&t, &y, None).xlim(0.5, 2.0);
    /// ```
    pub fn inset(&mut self, bounds_frac: [f64; 4], zoom: bool) -> AxesHandle<'_> {
        let new_id = self.spec.next_axes_id();
        let indicator_color = self.spec.effective_theme_cow().axes_edgecolor;
        let cell = self.spec().cell;
        let inset_ax = AxesSpec::new(new_id, cell);
        self.spec_mut().insets.push(InsetSpec {
            bounds_frac,
            bounds_in_figure: false,
            is_figure_artist_overlay: false,
            is_positioned_axes: false,
            indicate_zoom: zoom,
            indicator_color,
            indicator_linewidth: None,
            indicator_facecolor: None,
            indicator_dashed: false,
            axes: Box::new(inset_ax),
        });
        AxesHandle {
            spec: self.spec,
            axes_id: new_id,
        }
    }

    /// Switch this subplot to a polar projection configured by `cfg`.
    ///
    /// # Arguments
    /// - `cfg`: Polar angular-zero, sweep direction, and radial-scale [`PolarConfig`].
    ///
    /// # Examples
    /// ```
    /// use plotato::{PolarConfig, subplots};
    ///
    /// let theta: Vec<f64> = (0..90).map(|i| i as f64 * std::f64::consts::TAU / 89.0).collect();
    /// let gain: Vec<f64> = theta.iter().map(|t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0).polar(PolarConfig::default()).plot(&theta, &gain, Some("Antenna Gain"));
    /// ```
    pub fn polar(&mut self, cfg: PolarConfig) -> &mut Self {
        let ax = self.spec_mut();
        ax.projection = AxesProjection::Polar;
        ax.config.polar = cfg;
        self
    }

    /// Switch this subplot to a native geographic projection (`proj`) with coastlines and graticules enabled.
    ///
    /// # Arguments
    /// - `proj`: Geographic map projection ([`GeoProjection`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .title("Global Robinson Projection");
    /// ```
    pub fn geo(&mut self, proj: GeoProjection) -> &mut Self {
        self.spec_mut().projection = AxesProjection::Geo {
            projection: proj,
            show_coastlines: true,
            show_graticules: true,
            ocean_color: None,
            land_color: None,
            show_borders: false,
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
        self
    }

    /// Switch this subplot to a 3D projection using `camera`.
    ///
    /// # Arguments
    /// - `camera`: Initial 3D orbit camera pose ([`Camera3D`]).
    ///
    /// # Examples
    /// ```
    /// use plotato::{Camera3D, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .projection_3d(Camera3D::default())
    ///     .title("3D Orbital Scene");
    /// ```
    pub fn projection_3d(&mut self, camera: Camera3D) -> &mut Self {
        self.spec_mut().projection = AxesProjection::ThreeD(camera);
        self
    }

    // ── Geographic Basemaps, Choropleths & Cartographic Primitives ───────────

    /// Apply a curated cartographic [`BasemapPreset`] (`Physical`, `Dark`, `Minimal`,
    /// `Voyager`, `Ocean`, or `Blueprint`) to this subplot.
    ///
    /// # Arguments
    /// - `preset`: Built-in [`BasemapPreset`] palette and feature set.
    ///
    /// # Examples
    /// ```
    /// use plotato::{BasemapPreset, GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .basemap(BasemapPreset::Physical);
    /// ```
    pub fn basemap(&mut self, preset: BasemapPreset) -> &mut Self {
        self.spec_mut().apply_basemap(preset);
        self
    }

    /// Parse a basemap preset by name (e.g. `"physical"`, `"dark"`, `"minimal"`,
    /// `"voyager"`, `"ocean"`, `"blueprint"`, and common aliases) and apply it to this subplot.
    ///
    /// # Arguments
    /// - `name`: Case-insensitive cartographic basemap preset name.
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .basemap_named("voyager")
    ///     .unwrap();
    /// ```
    pub fn basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        let preset = BasemapPreset::from_name(name)?;
        self.spec_mut().apply_basemap(preset);
        Ok(self)
    }

    /// Alias for [`AxesHandle::basemap_named`].
    ///
    /// # Arguments
    /// - `name`: Case-insensitive cartographic basemap preset name.
    ///
    /// # Examples
    /// ```
    /// use plotato::{GeoProjection, subplots};
    ///
    /// let mut fig = subplots(1, 1);
    /// fig.axes(0)
    ///     .geo(GeoProjection::Robinson)
    ///     .try_basemap_named("ocean")
    ///     .unwrap();
    /// ```
    pub fn try_basemap_named(&mut self, name: &str) -> Result<&mut Self, PlotatoError> {
        self.basemap_named(name)
    }
}
