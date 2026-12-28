use super::*;

fn legend_text_color_fig() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("Alpha"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("Beta"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    fig
}

fn set_legend_text_colors(fig: &mut FigureSpec, label: Option<Color>, entry1: Option<Color>) {
    if let Some(plotato_core::GuideSpec::Legend {
        entries,
        label_color,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = label;
        entries[1].text_color = entry1;
    }
}

#[test]
fn tessellated_legend_labels_use_text_color_overrides() {
    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let mut fig = legend_text_color_fig();
    let label_color_of = |fig: &FigureSpec, text: &str| {
        let lay = solve_layout(fig).unwrap();
        let scene = crate::tessellate::build_scene(fig, &lay, &RenderOptions::default()).unwrap();
        scene
            .labels
            .iter()
            .find(|l| l.text == text)
            .map(|l| l.color)
            .unwrap()
    };
    let theme_ink = fig.theme.label_color;
    assert_eq!(label_color_of(&fig, "Alpha"), theme_ink);
    set_legend_text_colors(&mut fig, Some(pink), Some(teal));
    assert_eq!(label_color_of(&fig, "Alpha"), pink);
    assert_eq!(label_color_of(&fig, "Beta"), teal);
}

#[test]
fn cpu_direct_legend_labels_use_text_color_overrides() {
    let magenta = Color::from_hex("#ff00ff").unwrap();
    let count_magenta = |img: &RgbaImage| {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] > 200 && px[1] < 80 && px[2] > 200)
            .count()
    };
    let mut fig = legend_text_color_fig();
    let lay = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &lay));
    let base = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert_eq!(count_magenta(&base), 0);

    set_legend_text_colors(&mut fig, None, Some(magenta));
    let lay = solve_layout(&fig).unwrap();
    let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert!(
        count_magenta(&img) > 5,
        "per-entry text_color ignored by cpu_direct"
    );

    set_legend_text_colors(&mut fig, Some(magenta), None);
    let lay = solve_layout(&fig).unwrap();
    let img2 = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, 150.0).unwrap();
    assert!(
        count_magenta(&img2) > count_magenta(&img),
        "legend-wide label_color should recolor both labels"
    );
}

#[test]
fn thick_line_default_capstyle_matches_across_svg_cpu_direct_and_wgpu() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.0, 1.5));
    fig.axes[0].config.grid_x = Some(false);
    fig.axes[0].config.grid_y = Some(false);
    fig.axes[0].config.xlim = Some((0.0, 10.0));
    fig.axes[0].config.ylim = Some((0.0, 2.0));
    fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    fig.axes[0].config.xticks = Some(vec![]);
    fig.axes[0].config.yticks = Some(vec![]);
    fig.axes[0].series.push(SeriesSpec::Line {
        x: vec![2.0, 8.0],
        y: vec![1.0, 1.0],
        label: None,
        color: Color::from_hex("#cc1122").unwrap(),
        linewidth: 16.0,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 2,
        bounds_override: None,
        exclude_from_bounds: false,
    });

    let dpi = 96.0;
    let lay = solve_layout(&fig).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &lay));
    let img_cpu = crate::cpu_direct::render_rgba_cpu_direct(&fig, &lay, dpi).unwrap();
    let img_wgpu = render_rgba_with_layout(&fig, &lay, dpi).unwrap();

    // Rasterize SVG through resvg at the exact same DPI to verify SVG-vs-PNG cap parity
    let svg = plotato_export_svg::render_svg_with_layout(&fig, &lay).unwrap();
    let tree = resvg::usvg::Tree::from_str(&svg, &resvg::usvg::Options::default()).unwrap();
    let mut pixmap = resvg::tiny_skia::Pixmap::new(img_cpu.width, img_cpu.height).unwrap();
    pixmap.fill(resvg::tiny_skia::Color::WHITE);
    let sx = img_cpu.width as f32 / tree.size().width();
    let sy = img_cpu.height as f32 / tree.size().height();
    resvg::render(
        &tree,
        resvg::tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );
    let img_svg = RgbaImage {
        width: img_cpu.width,
        height: img_cpu.height,
        pixels: pixmap.take(),
    };

    let red_x_span = |img: &RgbaImage| -> (u32, u32) {
        let mut min_x = u32::MAX;
        let mut max_x = 0u32;
        for y in 0..img.height {
            for x in 0..img.width {
                let base = ((y * img.width + x) * 4) as usize;
                let px = &img.pixels[base..base + 4];
                if px[0] > 160 && px[1] < 80 && px[2] < 80 {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
            }
        }
        (min_x, max_x)
    };

    let (svg_lo, svg_hi) = red_x_span(&img_svg);
    let (cpu_lo, cpu_hi) = red_x_span(&img_cpu);
    let (wgpu_lo, wgpu_hi) = red_x_span(&img_wgpu);

    let svg_len = svg_hi.saturating_sub(svg_lo) as i32;
    let cpu_len = cpu_hi.saturating_sub(cpu_lo) as i32;
    let wgpu_len = wgpu_hi.saturating_sub(wgpu_lo) as i32;

    assert!(
        (wgpu_len - svg_len).abs() <= 2 && (wgpu_len - cpu_len).abs() <= 2,
        "thick line endpoint span mismatch: svg=({svg_lo}..={svg_hi}, len={svg_len}), \
         cpu_direct=({cpu_lo}..={cpu_hi}, len={cpu_len}), \
         wgpu=({wgpu_lo}..={wgpu_hi}, len={wgpu_len})"
    );
    // Also verify the cap actually extends past the butt-cap span (data span 2..8 out of 0..10)
    let pb = lay.axes[0].plot_box;
    let scale = dpi / 72.0;
    let butt_len_px = (0.6 * pb.width * scale).round() as i32;
    let round_extra_px = (16.0 * scale).round() as i32;
    assert!(
        wgpu_len >= butt_len_px + round_extra_px - 3,
        "wgpu default capstyle must include round caps (wgpu_len={wgpu_len}, butt={butt_len_px}, extra={round_extra_px})"
    );
}

#[test]
fn issue_95_tick_rotation_ccw_positive_and_issue_97_auto_cpu_fallback() {
    // Issue #95: xrotation=90 / yrotation=90 propagate as -90 deg (CCW) into SceneCache TextLabels
    let mut rot_fig = FigureSpec::subplots(1, 1);
    rot_fig.size_in = Some((4.0, 2.5));
    rot_fig
        .add_bar(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 3.0], 0.8, None)
        .unwrap();
    {
        let ax = rot_fig.axes_mut(0).unwrap();
        ax.config.xticks = Some(vec![0.0, 1.0, 2.0]);
        ax.config.xticklabels = Some(vec!["Alpha".into(), "Beta".into(), "Gamma".into()]);
        ax.config.tick_rotation_x = 90.0;
        ax.config.tick_rotation_y = 45.0;
    }
    let rot_lay = solve_layout(&rot_fig).unwrap();
    let scene = SceneCache::build(&rot_fig, &rot_lay).unwrap();
    let alpha_lbl = scene
        .labels
        .iter()
        .find(|l| l.text == "Alpha")
        .expect("Alpha tick label in SceneCache");
    assert!(
        (alpha_lbl.rotation_deg - (-90.0)).abs() < 1e-6,
        "xrotation=90 must map to -90 deg screen rotation, got {}",
        alpha_lbl.rotation_deg
    );
    assert_eq!(alpha_lbl.align, TextAlign::Right);
    assert!(
        scene
            .labels
            .iter()
            .any(|l| (l.rotation_deg - (-45.0)).abs() < 1e-6),
        "yrotation=45 must map to -45 deg screen rotation"
    );

    // Issue #97: auto raster falls back transparently to CPU on NoAdapter and request_device failure
    let opts = RenderOptions::quality(96.0);
    let cpu_ref = render_rgba_cpu(&rot_fig, 96.0).unwrap();

    let fallback_no_adapter =
        render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| Err(WgpuError::NoAdapter))
            .expect("NoAdapter must transparently fall back to CPU rasterizer");
    assert_eq!(fallback_no_adapter.width, cpu_ref.width);
    assert_eq!(fallback_no_adapter.height, cpu_ref.height);
    assert_eq!(fallback_no_adapter.pixels, cpu_ref.pixels);

    let fallback_dev_init = render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| {
        Err(WgpuError::Device("request_device failed: headless".into()))
    })
    .expect("request_device failure must transparently fall back to CPU rasterizer");
    assert_eq!(fallback_dev_init.pixels, cpu_ref.pixels);

    // Non-adapter device errors (e.g. buffer overflow) must still propagate
    let overflow_err = render_rgba_auto_with_gpu_fn(&rot_fig, &opts, |_, _, _| {
        Err(WgpuError::Device(
            "pixel buffer size overflow for 999999x999999".into(),
        ))
    });
    assert!(
        overflow_err.is_err(),
        "non-adapter device error must not be silently swallowed"
    );

    // End-to-end auto PNG helper succeeds cleanly
    let png = render_png_auto_with_options(&rot_fig, &opts).unwrap();
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}
