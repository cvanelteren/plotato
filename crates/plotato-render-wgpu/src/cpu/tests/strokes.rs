use super::*;

#[test]
fn cpu_direct_preserves_right_edge_spikes_ascending_and_descending() {
    let dpi = 120.0;
    let red = Color::from_hex("#d62728").unwrap();
    let n = 5_000usize;

    for descending in [false, true] {
        let mut fig = FigureSpec::subplots(1, 1);
        let mut xs: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mut ys: Vec<f64> = vec![0.0; n];
        // Place a tall spike right on the exact right boundary x == (n - 1)
        ys[n - 1] = 10.0;
        if descending {
            xs.reverse();
            ys.reverse();
        }
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, (n - 1) as f64).set_ylim(-1.0, 11.0);
            ax.config.grid_x = Some(false);
            ax.config.grid_y = Some(false);
            ax.add_series(SeriesSpec::Line {
                x: xs,
                y: ys,
                label: None,
                color: red,
                linewidth: 2.0,
                linestyle: plotato_style::LineStyle::Solid,
                marker: plotato_style::MarkerShape::None,
                markersize: 0.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: plotato_core::StepMode::None,
                zorder: 2,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();

        let pb = layout.axes[0].plot_box;
        let sx = img.width as f64 / layout.figure_width_pt;
        let sy = img.height as f64 / layout.figure_height_pt;
        let right_x = (pb.right() * sx).round() as u32;
        let top_y = (pb.y * sy).round() as u32;
        let mid_y = (pb.center_y() * sy).round() as u32;

        // Upper half of the rightmost 6-pixel strip must contain the vertical spike ink!
        let spike_px =
            count_red_pixels_in_rect(&img, right_x.saturating_sub(6), top_y, right_x + 2, mid_y);
        assert!(
            spike_px >= 15,
            "right-edge spike dropped (descending={descending}): only {spike_px} red px in upper-right strip"
        );
    }
}

#[test]
fn cpu_direct_preserves_thick_stroke_spikes_just_outside_left_and_right_edges() {
    // Reproduces thick-stroke (5 pt) spike positioned slightly past xlim=[0, 1]
    // (within 0.5 * lw_px of plot_box edge) across all 4 (edge x direction) combos.
    let dpi = 150.0;
    let red = Color::from_hex("#d62728").unwrap();
    let n = 5_000usize;

    for (right_edge, descending) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        let mut xs: Vec<f64> = if right_edge {
            (0..n)
                .map(|i| 1.00065 * (i as f64) / ((n - 1) as f64))
                .collect()
        } else {
            (0..n)
                .map(|i| -0.00065 + 1.00065 * (i as f64) / ((n - 1) as f64))
                .collect()
        };
        let mut ys = vec![0.25_f64; n];
        if right_edge {
            // Spike at x ≈ 1.00045 (just outside right edge, well within half of 5pt stroke)
            ys[n - 2] = 0.90;
        } else {
            // Spike at x ≈ -0.00045 (just outside left edge, well within half of 5pt stroke)
            ys[1] = 0.90;
        }
        if descending {
            xs.reverse();
            ys.reverse();
        }

        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
            ax.config.spines = Some(plotato_style::SpineVisibility {
                left: false,
                right: false,
                top: false,
                bottom: false,
            });
            ax.config.grid_x = Some(false);
            ax.config.grid_y = Some(false);
            ax.add_series(SeriesSpec::Line {
                x: xs,
                y: ys,
                label: None,
                color: red,
                linewidth: 5.0,
                linestyle: plotato_style::LineStyle::Solid,
                marker: plotato_style::MarkerShape::None,
                markersize: 0.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: plotato_core::StepMode::None,
                zorder: 2,
                bounds_override: None,
                exclude_from_bounds: false,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));

        let direct_dec = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let direct_full =
            crate::cpu_direct::render_rgba_cpu_direct_with_decimation(&fig, &layout, dpi, false)
                .unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();

        let pb = layout.axes[0].plot_box;
        let sx = direct_dec.width as f64 / layout.figure_width_pt;
        let sy = direct_dec.height as f64 / layout.figure_height_pt;
        let left_x = (pb.x * sx).floor() as u32;
        let right_x = (pb.right() * sx).ceil() as u32;
        let top_y = (pb.y * sy).floor() as u32;
        let mid_y = (pb.center_y() * sy).round() as u32;

        let (strip_x0, strip_x1) = if right_edge {
            (right_x.saturating_sub(12), right_x + 2)
        } else {
            (left_x.saturating_sub(2), left_x + 12)
        };

        let dec_px = count_red_pixels_in_rect(&direct_dec, strip_x0, top_y, strip_x1, mid_y);
        let full_px = count_red_pixels_in_rect(&direct_full, strip_x0, top_y, strip_x1, mid_y);
        let svg_px = count_red_pixels_in_rect(&fallback, strip_x0, top_y, strip_x1, mid_y);

        assert!(
            svg_px >= 50 && full_px >= 50,
            "expected baseline spike ink (right_edge={right_edge}, descending={descending}): svg={svg_px}, full={full_px}"
        );
        assert!(
            dec_px >= (full_px * 8 / 10).max(50),
            "thick-stroke spike just outside edge dropped (right_edge={right_edge}, descending={descending}): dec={dec_px} vs full={full_px}, svg={svg_px}"
        );
    }
}

#[test]
fn cpu_direct_preserves_1575_short_nan_separated_strokes() {
    let dpi = 120.0;
    let red = Color::from_hex("#d62728").unwrap();
    let num_strokes = 1_575usize;
    let mut xs = Vec::with_capacity(num_strokes * 3);
    let mut ys = Vec::with_capacity(num_strokes * 3);
    // 1,575 short 2-point NaN-separated strokes (4,725 points > 4,000 threshold).
    // Each stroke spans ~0.0005 in [0, 10] (~0.016 px, well below 0.35 px thin_tol!).
    for i in 0..num_strokes {
        let x0 = (i as f64 / num_strokes as f64) * 9.0 + 0.5;
        let y0 = ((i % 45) as f64 / 45.0) * 8.0 + 1.0;
        xs.push(x0);
        ys.push(y0);
        xs.push(x0 + 0.0005);
        ys.push(y0 + 0.0005);
        xs.push(f64::NAN);
        ys.push(f64::NAN);
    }
    assert_eq!(xs.len(), 4_725);

    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.add_series(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: None,
            color: red,
            linewidth: 1.5,
            linestyle: plotato_style::LineStyle::Solid,
            marker: plotato_style::MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: plotato_core::StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
    let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
    let red_px = count_red_pixels_in_rect(&img, 0, 0, img.width, img.height);
    assert!(
        red_px >= 1_000,
        "short NaN-separated strokes were dropped: found only {red_px} red px"
    );

    // Also verify RenderOptions { decimate_lines: false } works cleanly via CpuRasterBackend
    let backend = CpuRasterBackend;
    let opts = RenderOptions {
        dpi,
        decimate_lines: false,
        ..RenderOptions::default()
    };
    let out = backend.render(&fig, &opts).unwrap();
    assert!(matches!(out, RenderOutput::Png(bytes) if bytes.starts_with(b"\x89PNG\r\n\x1a\n")));
}

#[test]
fn cpu_direct_large_offset_axes_avoids_f64_cancellation() {
    let dpi = 120.0;
    let red = Color::from_hex("#d62728").unwrap();
    let base = 1.0e16_f64;
    let xs = vec![base, base + 2.0, base + 4.0];
    let ys = vec![base + 1.0, base + 3.0, base + 2.0];

    let mut fig = FigureSpec::subplots(1, 1);
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.add_series(SeriesSpec::Line {
            x: xs,
            y: ys,
            label: None,
            color: red,
            linewidth: 2.0,
            linestyle: plotato_style::LineStyle::Solid,
            marker: plotato_style::MarkerShape::Circle,
            markersize: 6.0,
            markerfacecolor: Some(red),
            markeredgecolor: None,
            markeredgewidth: None,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            alpha: 1.0,
            step: plotato_core::StepMode::None,
            zorder: 2,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }

    let layout = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
    let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
    let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();

    let pb = layout.axes[0].plot_box;
    let sx = direct.width as f64 / layout.figure_width_pt;
    let sy = direct.height as f64 / layout.figure_height_pt;
    let x0 = (pb.x * sx).floor() as u32;
    let x1 = ((pb.x + pb.width / 3.0) * sx).round() as u32;
    let x2 = ((pb.x + 2.0 * pb.width / 3.0) * sx).round() as u32;
    let x3 = (pb.right() * sx).ceil() as u32;
    let y0 = (pb.y * sy).floor() as u32;
    let y1 = (pb.bottom() * sy).ceil() as u32;

    let left_px = count_red_pixels_in_rect(&direct, x0, y0, x1, y1);
    let mid_px = count_red_pixels_in_rect(&direct, x1, y0, x2, y1);
    let right_px = count_red_pixels_in_rect(&direct, x2, y0, x3, y1);
    assert!(
        left_px >= 25 && mid_px >= 25 && right_px >= 25,
        "large-offset 1e16 plot collapsed (left={left_px}, mid={mid_px}, right={right_px})"
    );

    let (ssim, mad) = compute_luminance_ssim(&direct, &fallback);
    assert!(
        ssim >= 0.95,
        "large-offset 1e16 parity low: SSIM={ssim:.4}, MAD={mad:.2}"
    );
}
