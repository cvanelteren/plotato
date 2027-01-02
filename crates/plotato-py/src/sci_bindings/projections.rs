use super::*;

fn extract_edge_pairs(obj: &Bound<'_, PyAny>) -> PyResult<Vec<([f64; 2], [f64; 2])>> {
    if let Ok((flat, _nrows, ncols)) = extract_2d_f64(obj)
        && ncols == 4
    {
        return Ok(flat
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| ([c[0], c[1]], [c[2], c[3]]))
            .collect());
    }
    parse_py_seq(
        obj,
        "edges must be a sequence of ((u0, u1), (v0, v1)) pairs or an (M, 4) array",
        |i, item| {
            if let Ok(((u0, u1), (v0, v1))) = item.extract::<((f64, f64), (f64, f64))>() {
                Ok(([u0, u1], [v0, v1]))
            } else if let Ok((u0, u1, v0, v1)) = item.extract::<(f64, f64, f64, f64)>() {
                Ok(([u0, u1], [v0, v1]))
            } else {
                Err(val_err(format!(
                    "invalid geodesic edge at index {i}: expected ((u0, u1), (v0, v1)) or (u0, u1, v0, v1)"
                )))
            }
        },
    )
}

fn parse_hyperbolic_tiling(
    tiling: Option<&Bound<'_, PyAny>>,
    cycle: &ColorCycle,
) -> PyResult<Option<HyperbolicTiling>> {
    let Some(obj) = tiling.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    parse_item_variants!(
        obj,
        "tiling must be a (p, q, depth) tuple or dict",
        dict(d) => {
            let mut t = HyperbolicTiling::default();
            dict_assign!(d, t, {
                p: "p", q: "q", depth: "depth", rotation_rad: "rotation_rad",
                linewidth: "linewidth", alpha: "alpha",
            });
            t.color = dict_opt_color(d, "color", cycle)?;
            Ok(Some(t))
        },
        ((p, q, depth), (usize, usize, usize)) => Ok(Some(HyperbolicTiling {
            p, q, depth, ..HyperbolicTiling::default()
        })),
    )
}

impl FigureHandle {
    // ------------------------------------------------------------------------
    // Scientific Projections
    // ------------------------------------------------------------------------

    sci_cfg_fn! {
        fn sci_add_stereonet_grid(&mut self, axes_id: usize) -> ();
        cfg StereonetConfig(cycle) [
            @enum(StereonetKind) kind,
            grid_spacing_deg: f64,
            major_spacing_deg: Option<f64>,
            (show_grid, show_cardinals, show_azimuth_ticks): bool,
            azimuth_tick_spacing_deg: f64,
            n_pts: usize,
            @color primitive_color, primitive_linewidth: f64,
            @color grid_color, grid_linewidth: f64,
            (grid_alpha, major_grid_alpha): f32,
            cardinal_fontsize: f64,
            @color facecolor,
            zorder: i32,
        ]
        |ax, cfg, theme| {
            let patch_start = ax.patches.len();
            apply_stereonet_grid(ax, &cfg, &theme);
            if cfg.facecolor.is_some() {
                let bg_z = cfg.zorder.saturating_sub(1);
                for patch in &mut ax.patches[patch_start..] {
                    if let plotato_core::PatchSpec::Circle { zorder, .. } = patch
                        && zorder.is_none()
                    {
                        *zorder = Some(bg_z);
                    }
                }
            }
            Ok(())
        }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_planes(
            &mut self, axes_id: usize, strikes_deg: &Bound<'_, PyAny>, dips_deg: &Bound<'_, PyAny>,
        ) -> ();
        pre {
            let (strikes, dips) = (extract_1d_f64(strikes_deg)?, extract_1d_f64(dips_deg)?);
            check_same_len(strikes.len(), dips.len(), "strikes_deg", "dips_deg")?;
        }
        cfg StereonetPlanesConfig(cycle) [
            @enum(StereonetKind) kind, n_pts: usize, @color color, cycle_colors: bool,
            linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
            show_poles: bool, @marker pole_marker, pole_markersize: f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_stereonet_planes(ax, &strikes, &dips, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_poles(
            &mut self, axes_id: usize, trends_deg: &Bound<'_, PyAny>, plunges_deg: &Bound<'_, PyAny>,
        ) suffix (from_strike_dip: bool) -> ();
        pre {
            let (a, b) = (extract_1d_f64(trends_deg)?, extract_1d_f64(plunges_deg)?);
            if a.len() != b.len() {
                return Err(val_err(format!("stereonet pole coordinate length mismatch: {} vs {}", a.len(), b.len())));
            }
            if let Some(ref cm) = colormap { self.sci_validate_colormap(cm)?; }
        }
        cfg StereonetPolesConfig(cycle) [
            @enum(StereonetKind) kind, @color color, @1d_opt c_values,
            colormap: Option<String>, (vmin, vmax): Option<f64>,
            @marker marker, markersize: f64, @color edgecolor, edgewidth: f64, alpha: f32,
            label: Option<String>, point_labels: Option<Vec<String>>, label_fontsize: f64, zorder: i32,
        ]
        |ax, cfg, theme| {
            if from_strike_dip {
                apply_stereonet_plane_poles(ax, &a, &b, &cfg, &theme);
            } else {
                apply_stereonet_poles(ax, &a, &b, &cfg, &theme);
            }
            Ok(())
        }
    }

    sci_cfg_fn! {
        fn sci_add_stereonet_small_circle(
            &mut self, axes_id: usize, trend_deg: f64, plunge_deg: f64, half_angle_deg: f64,
        ) -> ();
        cfg StereonetPlanesConfig(cycle) [
            @enum(StereonetKind) kind, n_pts: usize, @color color,
            linewidth: f64, @line linestyle, alpha: f32, label: Option<String>, zorder: i32,
        ] ..StereonetPlanesConfig::default();
        |ax, cfg, theme| {
            apply_stereonet_small_circle(ax, trend_deg, plunge_deg, half_angle_deg, &cfg, &theme);
            Ok(())
        }
    }

    sci_cfg_fn! {
        fn sci_add_ipf_triangle(
            &mut self, axes_id: usize, directions: Option<&Bound<'_, PyAny>>,
        ) -> ();
        pre {
            let dirs = directions
                .filter(|o| !o.is_none())
                .map(extract_mesh_vertices)
                .transpose()?
                .unwrap_or_default();
        }
        cfg IpfTriangleConfig(cycle) [
            @enum(StereonetKind) kind,
            show_grid: bool, grid_spacing_deg: f64, show_vertex_labels: bool,
            @str(label_001, label_101, label_111), n_arc_pts: usize,
            @color edge_color, edge_linewidth: f64,
            @color grid_color, grid_alpha: f32, @color facecolor, vertex_fontsize: f64,
            color_by_ipf: bool, @color color, @marker marker, markersize: f64,
            @color edgecolor, edgewidth: f64, alpha: f32, label: Option<String>,
            direction_labels: Option<Vec<String>>, label_fontsize: f64, zorder: i32,
        ]
        |ax, cfg, theme| { apply_ipf_triangle(ax, &dirs, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_smith_grid(&mut self, axes_id: usize) -> ();
        cfg SmithConfig(cycle, defaults) [
            @1d_def(resistance_circles, reactance_arcs),
            admittance_grid: bool, @1d_empty vswr_circles,
            (show_labels, show_vswr_labels): bool,
            @color border_color, border_linewidth: f64,
            @color grid_color, grid_linewidth: f64, grid_alpha: f32,
            @color admittance_color, admittance_linewidth: f64, @line admittance_linestyle, admittance_alpha: f32,
            @color vswr_color, vswr_linewidth: f64, @line vswr_linestyle, vswr_alpha: f32,
            @color label_color, label_fontsize: f64, curve_samples: usize,
        ]
        |ax, cfg, theme| { apply_smith_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_smith_impedance(
            &mut self, axes_id: usize, z_real: &Bound<'_, PyAny>, z_imag: &Bound<'_, PyAny>, z0: f64,
        ) -> Vec<(f64, f64)>;
        pre { let (zr, zi) = (extract_1d_f64(z_real)?, extract_1d_f64(z_imag)?); }
        cfg SmithImpedanceConfig(cycle) [
            @color color, linewidth: f64, @line linestyle, alpha: f32, label: Option<String>,
            @marker marker, markersize: f64,
            freq_markers: Option<Vec<(usize, String)>> => freq_markers
                .unwrap_or_default()
                .into_iter()
                .map(|(index, label)| SmithFreqMarker::new(index, label))
                .collect(),
            freq_marker_size: f64, @marker freq_marker_shape, freq_label_fontsize: f64,
            (show_start_marker, show_end_marker): bool, endpoint_marker_size: f64,
            (start_label, end_label): Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| {
            let gammas = apply_smith_impedance(ax, &zr, &zi, z0, &cfg, &theme).map_err(core_err)?;
            Ok(gammas.into_iter().map(|g| (g[0], g[1])).collect())
        }
    }

    sci_cfg_fn! {
        fn sci_add_skewt_grid(&mut self, axes_id: usize) -> ();
        cfg SkewTConfig(cycle, defaults) [
            (p_bottom, p_top, p_ref, skew_deg): f64, tlim: (f64, f64),
            @1d_def(pressure_levels, isotherms, dry_adiabats, moist_adiabats, mixing_ratios),
            mixing_ratio_p_top: f64,
            (show_isobars, show_isotherms, highlight_zero_isotherm, show_dry_adiabats,
             show_moist_adiabats, show_mixing_ratios, show_labels): bool,
            curve_steps: usize,
            @color(isobar_color, isotherm_color, zero_isotherm_color,
                   dry_adiabat_color, moist_adiabat_color, mixing_ratio_color),
            label_fontsize: f64,
        ]
        |ax, cfg, theme| { apply_skewt_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_skewt_sounding(
            &mut self, py: Python<'_>, axes_id: usize,
            pressure_hpa: &Bound<'_, PyAny>, temp_c: &Bound<'_, PyAny>,
            dewpoint_c: Option<&Bound<'_, PyAny>>,
        ) -> Py<PyAny>;
        pre {
            let (p, t, td) = (extract_1d_f64(pressure_hpa)?, extract_1d_f64(temp_c)?, opt_1d_f64(dewpoint_c)?);
        }
        cfg SkewTSoundingConfig(cycle, defaults) [
            (p_ref, skew_deg): f64,
            @color(temp_color, dewpoint_color, parcel_color, cape_color, cin_color),
            (cape_alpha, cin_alpha): f32, (linewidth, parcel_linewidth): f64,
            (show_parcel, shade_cape, shade_cin, show_lcl_marker, show_legend): bool,
            @def(temp_label, dewpoint_label, parcel_label), zorder: i32,
        ]
        |ax, cfg, theme| {
            let s = apply_skewt_sounding(ax, &p, &t, td.as_deref(), &cfg, &theme).map_err(core_err)?;
            py_dict_obj!(py, {
                "cape_j_kg" => s.cape_j_kg, "cin_j_kg" => s.cin_j_kg,
                "lcl_pressure_hpa" => s.lcl_pressure_hpa, "lcl_temp_c" => s.lcl_temp_c,
                "lfc_pressure_hpa" => s.lfc_pressure_hpa, "el_pressure_hpa" => s.el_pressure_hpa,
                "n_valid_levels" => s.n_valid_levels,
            })
        }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_grid(&mut self, axes_id: usize) -> ();
        cfg PoincareConfig(cycle, defaults) [
            @1d_def distance_rings, n_radial_rays: usize, show_ring_labels: bool,
            ring_label_angle_deg: f64, @color disk_facecolor, disk_face_alpha: f32,
            @color boundary_color, boundary_linewidth: f64, @color grid_color,
            grid_linewidth: f64, grid_alpha: f32, @line grid_linestyle,
            horocycles: Option<Vec<(f64, f64)>> => horocycles
                .unwrap_or_default()
                .into_iter()
                .map(|(a, r)| HorocycleSpec::new(a, r))
                .collect(),
            @color horocycle_color, horocycle_linewidth: f64, horocycle_alpha: f32,
            tiling: Option<&Bound<'_, PyAny>> => parse_hyperbolic_tiling(tiling, &cycle)?,
            origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]),
            pad: f64, n_circle_pts: usize,
        ]
        |ax, cfg, theme| { apply_poincare_grid(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_geodesics(
            &mut self, axes_id: usize, edges: &Bound<'_, PyAny>,
        ) -> ();
        pre { let edge_pairs = extract_edge_pairs(edges)?; }
        cfg PoincareGeodesicConfig(cycle) [
            @color color, @colors colors, linewidth: f64, @line linestyle, alpha: f32,
            n_pts: usize, origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]),
            label: Option<String>, zorder: i32,
        ]
        |ax, cfg, theme| { apply_poincare_geodesics(ax, &edge_pairs, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_poincare_nodes(
            &mut self, axes_id: usize, nodes: &Bound<'_, PyAny>, labels: Option<Vec<String>>,
        ) -> ();
        pre { let (pts, lbls) = (extract_points_2d(nodes)?, labels.unwrap_or_default()); }
        cfg PoincareNodesConfig(cycle) [
            @color color, @colors colors, @marker marker, marker_size: f64,
            scale_by_conformal_factor: bool, min_marker_size: f64, @color edgecolor,
            edgewidth: f64, alpha: f32, label: Option<String>, show_labels: bool,
            label_fontsize: f64, @color label_color, label_offset: f64,
            origin: Option<(f64, f64)> => origin.map(|(x, y)| [x, y]), zorder: i32,
            @1d_opt marker_sizes,
        ]
        |ax, cfg, theme| { apply_poincare_nodes(ax, &pts, &lbls, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_frame(&mut self, axes_id: usize) -> ();
        cfg QuaternaryConfig(cycle, defaults) [
            (azim_deg, elev_deg): f64,
            labels: Option<[String; 4]> => labels.unwrap_or(defaults.labels),
            show_grid: bool, grid_steps: usize, @color edge_color,
            (front_edge_width, back_edge_width): f64, back_edge_alpha: f32,
            @color grid_color, grid_width: f64, grid_alpha: f32,
            @color label_color, (label_fontsize, pad_frac): f64,
        ]
        |ax, cfg, theme| { apply_quaternary_frame(ax, &cfg, &theme); Ok(()) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_scatter(
            &mut self, axes_id: usize,
            a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>, d: &Bound<'_, PyAny>,
        ) -> usize;
        pre {
            let (va, vb, vc, vd) = (extract_1d_f64(a)?, extract_1d_f64(b)?, extract_1d_f64(c)?, extract_1d_f64(d)?);
            if let Some(ref cm) = colormap { self.sci_validate_colormap(cm)?; }
        }
        cfg QuaternaryScatterConfig(cycle) [
            (azim_deg, elev_deg): f64, @color color, @1d_opt c_values,
            colormap: Option<String>, (vmin, vmax): Option<f64>, @1d_opt sizes,
            marker_size: f64, @marker marker, @color edgecolor, edgewidth: f64, alpha: f32,
            label: Option<String>, drop_lines: bool, @color drop_line_color,
            drop_line_width: f64, @line drop_line_style, drop_line_alpha: f32,
            depth_size_scale: f64, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_quaternary_scatter(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(core_err) }
    }

    sci_cfg_fn! {
        fn sci_add_quaternary_line(
            &mut self, axes_id: usize,
            a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, c: &Bound<'_, PyAny>, d: &Bound<'_, PyAny>,
        ) -> usize;
        pre {
            let (va, vb, vc, vd) = (extract_1d_f64(a)?, extract_1d_f64(b)?, extract_1d_f64(c)?, extract_1d_f64(d)?);
        }
        cfg QuaternaryLineConfig(cycle) [
            (azim_deg, elev_deg): f64, @color color, linewidth: f64, @line linestyle,
            @marker marker, markersize: f64, alpha: f32, label: Option<String>, zorder: Option<i32>,
        ]
        |ax, cfg, theme| { apply_quaternary_line(ax, &va, &vb, &vc, &vd, &cfg, &theme).map_err(core_err) }
    }

    pub(crate) fn sci_configure_broken_axes(
        &mut self,
        axes_ids: Vec<usize>,
        segments: &Bound<'_, PyAny>,
        axis: &str,
        diagonal_slash_size: f64,
        apply_ratios: bool,
    ) -> PyResult<Vec<f64>> {
        let segs = extract_axis_segments(segments)?;
        if axes_ids.is_empty() || segs.is_empty() {
            return Err(val_err("axes_ids and segments must not be empty"));
        }
        check_same_len(axes_ids.len(), segs.len(), "axes_ids", "segments")?;
        let mut seen = HashSet::with_capacity(axes_ids.len());
        for &id in &axes_ids {
            if !seen.insert(id) {
                return Err(val_err(format!(
                    "duplicate axes_id {id} in configure_broken_axes"
                )));
            }
        }
        let is_x = match axis.trim().to_ascii_lowercase().as_str() {
            "x" | "horizontal" | "horiz" => true,
            "y" | "vertical" | "vert" => false,
            other => {
                return Err(val_err(format!(
                    "unknown broken axis direction: {other} (expected 'x' or 'y')"
                )));
            }
        };

        let theme = self.spec.effective_theme();
        let mut temp_axes: Vec<_> = axes_ids
            .iter()
            .map(|&id| Ok(self.axes_ref(id)?.clone()))
            .collect::<PyResult<_>>()?;
        if is_x {
            configure_broken_x_axes(&mut temp_axes, &segs, diagonal_slash_size, &theme);
        } else {
            configure_broken_y_axes(&mut temp_axes, &segs, diagonal_slash_size, &theme);
        }
        for (&id, updated) in axes_ids.iter().zip(temp_axes) {
            *self.axes_mut(id)? = updated;
        }
        let ratios = compute_segment_ratios(&segs);
        if apply_ratios {
            if is_x && ratios.len() == self.spec.grid.ncols {
                self.spec.grid.width_ratios = ratios.clone();
            } else if !is_x && ratios.len() == self.spec.grid.nrows {
                self.spec.grid.height_ratios = ratios.clone();
            }
        }
        Ok(ratios)
    }
}
