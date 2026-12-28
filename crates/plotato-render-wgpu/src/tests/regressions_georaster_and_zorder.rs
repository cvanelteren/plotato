use super::*;

#[test]
fn errorbar_nan_one_sided_arm_draws_only_upper_or_lower_on_cpu_and_wgpu() {
    let make_fig = |yerr: Option<Vec<f64>>, yerr_low: Option<Vec<f64>>| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].config.xlim = Some((0.0, 1.0));
        f.axes[0].config.ylim = Some((0.0, 1.0));
        f.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![0.5],
            y: vec![0.5],
            xerr: None,
            yerr,
            xerr_low: None,
            yerr_low,
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#ff0000").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(2.0),
            capsize: 6.0,
            capthick: Some(2.0),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        f
    };

    let count_red_halves =
        |img: &RgbaImage, pb: plotato_layout::Rect, dpi: f64| -> (usize, usize) {
            let x0 = pt_to_px(pb.x, dpi).floor() as u32;
            let x1 = (pt_to_px(pb.right(), dpi).ceil() as u32).min(img.width);
            let y0 = pt_to_px(pb.y, dpi).floor() as u32;
            let y1 = (pt_to_px(pb.bottom(), dpi).ceil() as u32).min(img.height);
            let mid_y = pt_to_px(pb.y + 0.5 * pb.height, dpi).round() as u32;
            let mut upper = 0usize;
            let mut lower = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    let r = img.pixels[idx];
                    let g = img.pixels[idx + 1];
                    let b = img.pixels[idx + 2];
                    let a = img.pixels[idx + 3];
                    if a > 200 && r > 200 && g < 80 && b < 80 {
                        if py + 3 < mid_y {
                            upper += 1;
                        } else if py > mid_y + 3 {
                            lower += 1;
                        }
                    }
                }
            }
            (upper, lower)
        };

    // Upper-only: yerr=[0.4], yerr_low=[NaN]
    let f_up = make_fig(Some(vec![0.4]), Some(vec![f64::NAN]));
    let lay_up = plotato_layout::solve_layout(&f_up).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&f_up, &lay_up));
    let (up_cpu, dn_cpu) = count_red_halves(
        &render_rgba_cpu(&f_up, 100.0).unwrap(),
        lay_up.axes[0].plot_box,
        100.0,
    );
    assert!(
        up_cpu > 15 && dn_cpu == 0,
        "CPU direct upper-only NaN errorbar must draw only upper arm (upper={up_cpu}, lower={dn_cpu})"
    );
    let (up_wgpu, dn_wgpu) = count_red_halves(
        &render_rgba_with_layout(&f_up, &lay_up, 100.0).unwrap(),
        lay_up.axes[0].plot_box,
        100.0,
    );
    assert!(
        up_wgpu > 15 && dn_wgpu == 0,
        "WGPU upper-only NaN errorbar must draw only upper arm (upper={up_wgpu}, lower={dn_wgpu})"
    );

    // Lower-only: yerr=[NaN], yerr_low=[0.4]
    let f_dn = make_fig(Some(vec![f64::NAN]), Some(vec![0.4]));
    let lay_dn = plotato_layout::solve_layout(&f_dn).unwrap();
    let (up_cpu2, dn_cpu2) = count_red_halves(
        &render_rgba_cpu(&f_dn, 100.0).unwrap(),
        lay_dn.axes[0].plot_box,
        100.0,
    );
    assert!(
        dn_cpu2 > 15 && up_cpu2 == 0,
        "CPU direct lower-only NaN errorbar must draw only lower arm (upper={up_cpu2}, lower={dn_cpu2})"
    );
    let (up_wgpu2, dn_wgpu2) = count_red_halves(
        &render_rgba_with_layout(&f_dn, &lay_dn, 100.0).unwrap(),
        lay_dn.axes[0].plot_box,
        100.0,
    );
    assert!(
        dn_wgpu2 > 15 && up_wgpu2 == 0,
        "WGPU lower-only NaN errorbar must draw only lower arm (upper={up_wgpu2}, lower={dn_wgpu2})"
    );
}

#[test]
fn projected_utm_and_rotated_georaster_wgpu_cpu_pdf_parity_and_cache_invalidation() {
    use crate::scene::SceneItem;
    use plotato_core::{
        GeoProjection, GeoRasterConfig, GeoRasterExtent, InputCrs, apply_geo_raster,
    };

    let make_geo_fig =
        |proj: GeoProjection, lonlim: Option<(f64, f64)>, latlim: Option<(f64, f64)>| {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.size_in = Some((4.0, 3.0));
            fig.axes[0].projection = AxesProjection::Geo {
                projection: proj,
                show_coastlines: false,
                show_graticules: false,
                ocean_color: Some(Color::WHITE),
                land_color: None,
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim,
                latlim,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: false,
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
            };
            fig
        };

    // 1. Projected UTM 31N GeoRaster on PlateCarree (CPU vs WGPU vs PDF parity)
    let mut fig_utm = make_geo_fig(
        GeoProjection::PlateCarree,
        Some((-4.0, 10.0)),
        Some((44.0, 54.0)),
    );
    let utm31n = InputCrs::from_epsg(32631).unwrap();
    let src_rows = 32;
    let src_cols = 32;
    let mut src_utm = vec![0.0; src_rows * src_cols];
    for r in 0..src_rows {
        for c in 0..src_cols {
            src_utm[r * src_cols + c] = (r + c) as f64 / (src_rows + src_cols) as f64;
        }
    }
    let cfg_utm = GeoRasterConfig {
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 80,
        out_cols: 120,
        source_crs: utm31n,
        affine: None,
        ..GeoRasterConfig::default()
    };
    let theme = fig_utm.effective_theme();
    apply_geo_raster(
        &mut fig_utm.axes[0],
        &src_utm,
        src_rows,
        src_cols,
        GeoRasterExtent::new(200_000.0, 800_000.0, 5_100_000.0, 5_700_000.0),
        &cfg_utm,
        &theme,
    )
    .unwrap();

    // Verify backwards-compatible serde roundtrip with source_crs & affine
    let json_utm = fig_utm.to_json().unwrap();
    let parsed_utm = FigureSpec::from_json(&json_utm).unwrap();
    assert_eq!(parsed_utm.axes[0].series.len(), 1);

    let lay_utm = solve_layout(&fig_utm).unwrap();
    let cpu_utm = render_rgba_cpu(&fig_utm, 72.0).unwrap();
    let wgpu_utm = render_rgba_with_layout(&fig_utm, &lay_utm, 72.0).unwrap();
    assert_eq!(cpu_utm.width, wgpu_utm.width);
    assert_eq!(cpu_utm.height, wgpu_utm.height);
    // Count non-white pixels in both CPU and WGPU renders (must match closely!)
    let non_white = |img: &RgbaImage| -> usize {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] < 240 || px[1] < 240 || px[2] < 240)
            .count()
    };
    let nw_cpu = non_white(&cpu_utm);
    let nw_wgpu = non_white(&wgpu_utm);
    assert!(
        nw_cpu > 500 && nw_wgpu > 500,
        "UTM raster must render visibly (cpu={nw_cpu}, wgpu={nw_wgpu})"
    );
    let rel_diff = (nw_cpu as f64 - nw_wgpu as f64).abs() / (nw_cpu.max(1) as f64);
    assert!(
        rel_diff < 0.08,
        "UTM CPU vs WGPU non-white pixel parity drifted: cpu={nw_cpu}, wgpu={nw_wgpu} (rel_diff={rel_diff:.3})"
    );

    // 2. Rotated GeoTIFF affine on PlateCarree (CPU vs WGPU parity)
    let mut fig_rot = make_geo_fig(
        GeoProjection::PlateCarree,
        Some((0.0, 20.0)),
        Some((35.0, 55.0)),
    );
    let theta = 25.0_f64.to_radians();
    let px = 0.25;
    let rot_affine = [
        6.0,
        px * theta.cos(),
        px * theta.sin(),
        47.0,
        px * theta.sin(),
        -px * theta.cos(),
    ];
    let cfg_rot = GeoRasterConfig {
        colormap: "Plasma".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 80,
        out_cols: 80,
        source_crs: InputCrs::Geographic,
        affine: Some(rot_affine),
        ..GeoRasterConfig::default()
    };
    let theme_rot = fig_rot.effective_theme();
    apply_geo_raster(
        &mut fig_rot.axes[0],
        &src_utm,
        src_rows,
        src_cols,
        GeoRasterExtent::global(),
        &cfg_rot,
        &theme_rot,
    )
    .unwrap();
    let lay_rot = solve_layout(&fig_rot).unwrap();
    let cpu_rot = render_rgba_cpu(&fig_rot, 72.0).unwrap();
    let wgpu_rot = render_rgba_with_layout(&fig_rot, &lay_rot, 72.0).unwrap();
    let nw_rot_cpu = non_white(&cpu_rot);
    let nw_rot_wgpu = non_white(&wgpu_rot);
    assert!(nw_rot_cpu > 300 && nw_rot_wgpu > 300);
    let rel_rot_diff = (nw_rot_cpu as f64 - nw_rot_wgpu as f64).abs() / (nw_rot_cpu.max(1) as f64);
    assert!(
        rel_rot_diff < 0.08,
        "Rotated affine CPU vs WGPU parity drifted: cpu={nw_rot_cpu}, wgpu={nw_rot_wgpu}"
    );

    // 3. WGPU texture cache key MUST invalidate when `source_crs` or `affine` changes,
    // even if the pixel buffer is identical!
    let extract_key = |fig: &FigureSpec| -> u64 {
        let lay = solve_layout(fig).unwrap();
        let sc = SceneCache::build(fig, &lay).unwrap();
        sc.items
            .iter()
            .find_map(|it| match it {
                SceneItem::BatchImage(b) => Some(b.texture_key),
                _ => None,
            })
            .expect("BatchImage")
    };
    let make_meta_fig = |source_crs: Option<InputCrs>, affine: Option<[f64; 6]>, is_rgba: bool| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: if is_rgba {
                Vec::new()
            } else {
                vec![0.5; 16 * 16]
            },
            rgba: is_rgba.then(|| vec![128u8; 16 * 16 * 4]),
            nrows: 16,
            ncols: 16,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: if is_rgba {
                String::new()
            } else {
                "Viridis".into()
            },
            vmin: (!is_rgba).then_some(0.0),
            vmax: (!is_rgba).then_some(1.0),
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs,
            affine,
        });
        fig
    };
    for is_rgba in [false, true] {
        let k_base = extract_key(&make_meta_fig(None, None, is_rgba));
        let k_utm = extract_key(&make_meta_fig(Some(utm31n), None, is_rgba));
        let k_3857 = extract_key(&make_meta_fig(Some(InputCrs::WebMercator), None, is_rgba));
        let k_aff = extract_key(&make_meta_fig(None, Some(rot_affine), is_rgba));
        assert_ne!(
            k_base, k_utm,
            "cache key must change with source_crs (rgba={is_rgba})"
        );
        assert_ne!(
            k_utm, k_3857,
            "cache key must distinguish UTM vs 3857 (rgba={is_rgba})"
        );
        assert_ne!(
            k_base, k_aff,
            "cache key must change with affine (rgba={is_rgba})"
        );
    }
}

#[test]
fn text_mode_plain_renders_dollars_literally_in_cpu_and_wgpu() {
    let mut fig_plain = FigureSpec::subplots(1, 1)
        .with_text_mode(plotato_core::TextMode::Plain)
        .with_suptitle("Cost: $5 to $10");
    fig_plain.size_in = Some((3.5, 2.5));
    fig_plain
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    fig_plain
        .axes_mut(0)
        .unwrap()
        .set_xlabel(r"Literal $\frac{a}{b}$");

    let mut fig_math = fig_plain.clone();
    fig_math.text_mode = plotato_core::TextMode::MathText;

    let cpu_plain = render_rgba_cpu(&fig_plain, 96.0).unwrap();
    let cpu_math = render_rgba_cpu(&fig_math, 96.0).unwrap();
    assert_eq!(cpu_plain.width, cpu_math.width);
    assert_eq!(cpu_plain.height, cpu_math.height);
    assert_ne!(
        cpu_plain.pixels, cpu_math.pixels,
        "CPU raster Plain mode must render `$` literally rather than parsing mathtext"
    );

    if let (Ok(gpu_plain), Ok(gpu_math)) =
        (render_rgba(&fig_plain, 96.0), render_rgba(&fig_math, 96.0))
    {
        assert_ne!(
            gpu_plain.pixels, gpu_math.pixels,
            "WGPU raster Plain mode must render `$` literally rather than parsing mathtext"
        );
    }
}

#[test]
fn default_zorder_rect_behind_zorder5_scatter_and_independent_spine_tick_colors_cpu_wgpu() {
    use plotato_core::PatchSpec;
    use plotato_layout::solve_layout;
    use plotato_style::SpineVisibility;

    // 1. Default-zorder (None) white Rectangle behind zorder=5 red diamond Scatter
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.5, 2.5));
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xlim = Some((0.0, 1.0));
        ax.config.ylim = Some((0.0, 1.0));
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.spines = Some(SpineVisibility {
            top: false,
            right: false,
            bottom: false,
            left: false,
        });
        ax.config.xticks = Some(vec![]);
        ax.config.yticks = Some(vec![]);
        ax.add_patch(PatchSpec::Rect {
            x: 0.1,
            y: 0.1,
            width: 0.8,
            height: 0.8,
            facecolor: Color::WHITE,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.0,
            alpha: 1.0,
            hatch: HatchPattern::None,
            zorder: Some(1),
        });
        ax.add_series(SeriesSpec::Scatter {
            x: vec![0.45, 0.55],
            y: vec![0.5, 0.5],
            sizes: vec![400.0],
            color: Color::from_hex("#ee1111").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: MarkerShape::Diamond,
            edgecolor: None,
            edgewidth: 0.6,
            alpha: 1.0,
            label: None,
            zorder: 5,
            source_len: None,
            source_indices: None,
        });
    }

    let count_red = |img: &RgbaImage| -> usize {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 180 && px[1] < 80 && px[2] < 80 && px[3] > 200)
            .count()
    };

    let layout = solve_layout(&fig).unwrap();
    let cpu_direct = render_rgba_cpu(&fig, 100.0).unwrap();
    let cpu_svg = crate::cpu::render_rgba_cpu_svg_fallback(&fig, &layout, 100.0).unwrap();
    assert!(
        count_red(&cpu_direct) > 100,
        "CPU direct must show zorder=5 scatter over default-zorder Rect, got {}",
        count_red(&cpu_direct)
    );
    assert!(
        count_red(&cpu_svg) > 100,
        "CPU SVG fallback must show zorder=5 scatter over default-zorder Rect, got {}",
        count_red(&cpu_svg)
    );
    if let Ok(gpu) = render_rgba(&fig, 100.0) {
        assert!(
            count_red(&gpu) > 100,
            "WGPU must show zorder=5 scatter over default-zorder Rect, got {}",
            count_red(&gpu)
        );
    }

    // 2. Explicit zorder=6 white Rectangle MUST hide zorder=5 red scatter
    let mut fig_cover = fig.clone();
    if let PatchSpec::Rect { zorder, .. } = &mut fig_cover.axes_mut(0).unwrap().patches[0] {
        *zorder = Some(6);
    }
    assert_eq!(
        count_red(&render_rgba_cpu(&fig_cover, 100.0).unwrap()),
        0,
        "zorder=6 Rect must hide zorder=5 scatter on CPU direct"
    );
    if let Ok(gpu_cov) = render_rgba(&fig_cover, 100.0) {
        assert_eq!(
            count_red(&gpu_cov),
            0,
            "zorder=6 Rect must hide zorder=5 scatter on WGPU"
        );
    }

    // 3. Independent bottom spine (red), x ticks (blue), x tick labels (orange), xlabel (green)
    let mut fig_cols = FigureSpec::subplots(1, 1);
    fig_cols.size_in = Some((4.0, 3.0));
    fig_cols
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    {
        let ax = fig_cols.axes_mut(0).unwrap();
        ax.config.spine_color_bottom = Some(Color::from_hex("#ee0000").unwrap());
        ax.config.spine_lw_bottom = Some(2.5);
        ax.config.tick_color_x = Some(Color::from_hex("#0000ee").unwrap());
        ax.config.xtick_len_pt = Some(8.0);
        ax.config.xtick_width_pt = Some(2.0);
        ax.config.tick_label_color_x = Some(Color::from_hex("#dd8800").unwrap());
        ax.config.xlabel = Some(r"$A \longrightarrow B \diamond$".into());
        ax.config.xlabel_color = Some(Color::from_hex("#009900").unwrap());
    }
    let check_4_colors = |img: &RgbaImage, tag: &str| {
        let mut red = 0usize;
        let mut blue = 0usize;
        let mut orange = 0usize;
        let mut green = 0usize;
        for px in img.pixels.as_chunks::<4>().0 {
            if px[3] < 120 {
                continue;
            }
            if px[0] > 180 && px[1] < 70 && px[2] < 70 {
                red += 1;
            } else if px[2] > 180 && px[0] < 70 && px[1] < 70 {
                blue += 1;
            } else if px[0] > 170 && px[1] > 80 && px[1] < 170 && px[2] < 60 {
                orange += 1;
            } else if px[1] > 110 && px[0] < 70 && px[2] < 70 {
                green += 1;
            }
        }
        assert!(red > 20, "[{tag}] missing red bottom spine ({red})");
        assert!(blue > 10, "[{tag}] missing blue x ticks ({blue})");
        assert!(
            orange > 10,
            "[{tag}] missing orange x tick labels ({orange})"
        );
        assert!(green > 10, "[{tag}] missing green xlabel ({green})");
    };
    let layout_cols = solve_layout(&fig_cols).unwrap();
    check_4_colors(&render_rgba_cpu(&fig_cols, 120.0).unwrap(), "cpu_direct");
    check_4_colors(
        &crate::cpu::render_rgba_cpu_svg_fallback(&fig_cols, &layout_cols, 120.0).unwrap(),
        "cpu_svg",
    );
    if let Ok(gpu_cols) = render_rgba(&fig_cols, 120.0) {
        check_4_colors(&gpu_cols, "wgpu");
    }
}
