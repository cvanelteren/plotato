use super::*;

#[test]
fn tufte_spine_bounds_clip_wgpu_spines_and_ticks_preserving_limits() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 5.0, 10.0], vec![25.0, 50.0, 75.0], None)
        .unwrap();
    let ax = fig.axes_mut(0).unwrap();
    ax.config.xlim = Some((0.0, 10.0));
    ax.config.ylim = Some((0.0, 100.0));
    ax.config.xticks = Some(vec![0.0, 2.0, 5.0, 8.0, 10.0]);
    ax.config.yticks = Some(vec![0.0, 20.0, 50.0, 80.0, 100.0]);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);

    let img_full = render_rgba_cpu(&fig, 72.0).unwrap();

    let ax = fig.axes_mut(0).unwrap();
    ax.config.x_bounds = Some((2.0, 8.0));
    ax.config.y_bounds = Some((20.0, 80.0));

    let layout = solve_layout(&fig).unwrap();
    let al = &layout.axes[0];
    assert_eq!(al.x_bounds, (0.0, 10.0));
    assert_eq!(al.y_bounds, (0.0, 100.0));
    assert_eq!(al.spine_x_bounds, Some((2.0, 8.0)));
    assert_eq!(al.spine_y_bounds, Some((20.0, 80.0)));

    let scene = SceneCache::build(&fig, &layout).unwrap();
    let label_texts: Vec<&str> = scene.labels.iter().map(|l| l.text.as_str()).collect();
    assert!(label_texts.contains(&"2"));
    assert!(label_texts.contains(&"5"));
    assert!(label_texts.contains(&"8"));
    assert!(label_texts.contains(&"20"));
    assert!(label_texts.contains(&"80"));
    assert!(!label_texts.contains(&"0"));
    assert!(!label_texts.contains(&"10"));
    assert!(!label_texts.contains(&"100"));

    // Verify clipped bottom spine vertices (dark spine color, excluding white background rect)
    // span strictly [expected_sx0, expected_sx1]
    let pb = al.plot_box;
    let expected_sx0 = (pb.x + 0.2 * pb.width) as f32;
    let expected_sx1 = (pb.x + 0.8 * pb.width) as f32;
    let bottom_y = pb.bottom() as f32;
    let bottom_spine_xs: Vec<f32> = scene
        .vertices_2d
        .iter()
        .filter(|v| {
            let is_non_white = v.color[0] < 0.9 || v.color[1] < 0.9 || v.color[2] < 0.9;
            is_non_white
                && (v.pos[1] - bottom_y).abs() < 1.5
                && v.pos[0] >= pb.x as f32 - 0.5
                && v.pos[0] <= pb.right() as f32 + 0.5
        })
        .map(|v| v.pos[0])
        .collect();
    assert!(!bottom_spine_xs.is_empty());
    let min_x = bottom_spine_xs
        .iter()
        .copied()
        .fold(f32::INFINITY, f32::min);
    let max_x = bottom_spine_xs
        .iter()
        .copied()
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        (min_x - expected_sx0).abs() < 1.5,
        "bottom spine min_x={min_x} expected ~{expected_sx0} (pb.x={})",
        pb.x
    );
    assert!(
        (max_x - expected_sx1).abs() < 1.5,
        "bottom spine max_x={max_x} expected ~{expected_sx1} (pb.right={})",
        pb.right()
    );

    let img_clipped = render_rgba_cpu(&fig, 72.0).unwrap();
    assert_ne!(
        img_clipped.pixels, img_full.pixels,
        "spine-clipped CPU raster must differ from unclipped render"
    );
}

#[test]
fn wgpu_texture_cache_keys_hash_full_scalar_and_rgba_buffers() {
    use crate::scene::SceneItem;

    // 1. Scalar 112x64 grid with fixed vmin/vmax: mutate inner columns 10..=53 only.
    let nrows = 112usize;
    let ncols = 64usize;
    let data_a = vec![0.25_f64; nrows * ncols];
    let mut data_b = data_a.clone();
    for r in 20..80 {
        for c in 10..=53 {
            data_b[r * ncols + c] = 0.85;
        }
    }

    let make_scalar_fig = |vals: Vec<f64>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: vals,
            rgba: None,
            nrows,
            ncols,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
        fig
    };

    let fig_a = make_scalar_fig(data_a);
    let fig_b = make_scalar_fig(data_b);
    let scene_a = SceneCache::build(&fig_a, &solve_layout(&fig_a).unwrap()).unwrap();
    let scene_b = SceneCache::build(&fig_b, &solve_layout(&fig_b).unwrap()).unwrap();
    let key_a = scene_a
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("scalar BatchImage A");
    let key_b = scene_b
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("scalar BatchImage B");
    assert_ne!(
        key_a, key_b,
        "scalar texture cache key must change when inner columns 10..=53 mutate"
    );

    // 2. RGBA 48x64 image: mutate interior green channel only.
    let rn = 48usize;
    let cn = 64usize;
    let mut rgba_a = vec![0u8; rn * cn * 4];
    for px in rgba_a.as_chunks_mut::<4>().0 {
        px.copy_from_slice(&[80, 100, 140, 255]);
    }
    let mut rgba_b = rgba_a.clone();
    rgba_b[(24 * cn + 31) * 4 + 1] = 220;

    let make_rgba_fig = |buf: Vec<u8>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].add_series(SeriesSpec::GeoRaster {
            values: Vec::new(),
            rgba: Some(buf),
            nrows: rn,
            ncols: cn,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            colormap: String::new(),
            vmin: None,
            vmax: None,
            interpolation: Interpolation::Bilinear,
            alpha: 1.0,
            label: None,
            zorder: 1,
            source_crs: None,
            affine: None,
        });
        fig
    };

    let rfig_a = make_rgba_fig(rgba_a);
    let rfig_b = make_rgba_fig(rgba_b);
    let rscene_a = SceneCache::build(&rfig_a, &solve_layout(&rfig_a).unwrap()).unwrap();
    let rscene_b = SceneCache::build(&rfig_b, &solve_layout(&rfig_b).unwrap()).unwrap();
    let rkey_a = rscene_a
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("rgba BatchImage A");
    let rkey_b = rscene_b
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b.texture_key),
            _ => None,
        })
        .expect("rgba BatchImage B");
    assert_ne!(
        rkey_a, rkey_b,
        "RGBA texture cache key must change when an interior green channel mutates"
    );
}

#[test]
fn npstere_boundinglat_60_has_zero_pixels_south_of_60n_in_wgpu_and_cpu() {
    use crate::scene::SceneItem;
    use plotato_core::{GeoProjection, GeoRasterConfig, GeoRasterExtent, apply_geo_raster};

    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((4.0, 4.0));
    fig.axes[0].projection = AxesProjection::Geo {
        projection: GeoProjection::NorthPolarStereo { center_lon: 0.0 },
        show_coastlines: false,
        show_graticules: false,
        ocean_color: Some(Color::WHITE),
        land_color: None,
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: Some(60.0),
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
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

    let src = vec![0.8_f64; 36 * 72];
    let cfg = GeoRasterConfig {
        colormap: "Plasma".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        out_rows: 128,
        out_cols: 128,
        ..GeoRasterConfig::default()
    };
    let theme = fig.effective_theme();
    apply_geo_raster(
        &mut fig.axes[0],
        &src,
        36,
        72,
        GeoRasterExtent::global(),
        &cfg,
        &theme,
    )
    .unwrap();

    let layout = solve_layout(&fig).unwrap();
    let scene = SceneCache::build(&fig, &layout).unwrap();
    let batch = scene
        .items
        .iter()
        .find_map(|it| match it {
            SceneItem::BatchImage(b) => Some(b),
            _ => None,
        })
        .expect("npstere GeoRaster BatchImage");
    let pixels = batch.rgba_pixels.as_ref().expect("un-cached RGBA texture");
    let w = batch.width as usize;
    let h = batch.height as usize;
    let proj = GeoProjection::NorthPolarStereo { center_lon: 0.0 };
    let (xmin, xmax, ymin, ymax) =
        plotato_geo::projection_extent_bounds(proj, 0.0, None, None, Some(60.0));
    let dx = (xmax - xmin) / w as f64;
    let dy = (ymax - ymin) / h as f64;

    let mut leaked_south_pixels = 0usize;
    for py in 0..h {
        let y = ymax - (py as f64 + 0.5) * dy;
        for px in 0..w {
            let x = xmin + (px as f64 + 0.5) * dx;
            if let Some((_lon, lat)) = plotato_geo::inverse_project_lonlat_shifted(x, y, proj, 0.0)
                && lat < 60.0 - 1e-3
                && pixels[(py * w + px) * 4 + 3] > 0
            {
                leaked_south_pixels += 1;
            }
        }
    }
    assert_eq!(
        leaked_south_pixels, 0,
        "WGPU GeoRaster texture must have 0 opaque pixels south of boundinglat=60"
    );

    // Also verify CPU PNG renders cleanly with white corners outside the 60N disc
    let cpu_img = render_rgba_cpu(&fig, 72.0).unwrap();
    let cw = cpu_img.width as usize;
    let ch = cpu_img.height as usize;
    for (r, c) in [(2, 2), (2, cw - 3), (ch - 3, 2), (ch - 3, cw - 3)] {
        let off = (r * cw + c) * 4;
        assert!(
            cpu_img.pixels[off] > 240
                && cpu_img.pixels[off + 1] > 240
                && cpu_img.pixels[off + 2] > 240,
            "CPU PNG corner ({r}, {c}) must be white"
        );
    }
}

#[test]
fn filled_x_marker_white_fill_black_edge_has_visible_black_pixels_in_cpu_render() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.size_in = Some((3.0, 3.0));
    fig.axes[0].config.xlim = Some((0.0, 2.0));
    fig.axes[0].config.ylim = Some((0.0, 2.0));
    fig.axes[0].config.grid_x = Some(false);
    fig.axes[0].config.grid_y = Some(false);
    fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
        left: false,
        right: false,
        top: false,
        bottom: false,
    });
    fig.axes[0].config.xticks = Some(vec![]);
    fig.axes[0].config.yticks = Some(vec![]);
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![1.0],
        y: vec![1.0],
        sizes: vec![400.0], // 20pt diameter XFilled
        color: Color::WHITE,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::XFilled,
        edgecolor: Some(Color::BLACK),
        edgewidth: 1.5,
        alpha: 1.0,
        label: None,
        zorder: 0,
        source_len: None,
        source_indices: None,
    });

    let img = render_rgba_cpu(&fig, 100.0).unwrap();
    let dark_pixels = img
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| px[3] > 200 && px[0] < 60 && px[1] < 60 && px[2] < 60)
        .count();
    assert!(
        dark_pixels > 40,
        "expected visible black edge pixels for white-filled XFilled marker, got {dark_pixels}"
    );
}

#[test]
fn tri_markers_white_fill_black_edge_render_visible_dark_pixels_in_cpu_render() {
    for shape in [
        MarkerShape::TriDown,
        MarkerShape::TriUp,
        MarkerShape::TriLeft,
        MarkerShape::TriRight,
    ] {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.size_in = Some((3.0, 3.0));
        fig.axes[0].config.xlim = Some((0.0, 2.0));
        fig.axes[0].config.ylim = Some((0.0, 2.0));
        fig.axes[0].config.grid_x = Some(false);
        fig.axes[0].config.grid_y = Some(false);
        fig.axes[0].config.spines = Some(plotato_style::SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        fig.axes[0].config.xticks = Some(vec![]);
        fig.axes[0].config.yticks = Some(vec![]);
        fig.axes[0].add_series(SeriesSpec::Scatter {
            x: vec![1.0],
            y: vec![1.0],
            sizes: vec![400.0],
            color: Color::WHITE,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: shape,
            edgecolor: Some(Color::BLACK),
            edgewidth: 1.5,
            alpha: 1.0,
            label: None,
            zorder: 0,
            source_len: None,
            source_indices: None,
        });
        let img = render_rgba_cpu(&fig, 100.0).unwrap();
        let dark_pixels = img
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 200 && px[0] < 60 && px[1] < 60 && px[2] < 60)
            .count();
        assert!(
            dark_pixels > 25,
            "expected visible black pixels for {shape:?} with white fill + black edgecolor, got {dark_pixels}"
        );
    }
}

#[test]
fn custom_dash_capstyle_contour_linestyles_rounded_bbox_and_hline_over_quadmesh_cpu_and_wgpu() {
    use plotato_core::{AnnotationSpec, ColorbarExtend, PatchSpec};
    use plotato_style::{FontWeight, LineCap, LineStyle};

    // 1. Direct CPU path with custom dash_pattern, dash_offset, capstyle, grid & spine overrides
    let mut fig_line = FigureSpec::subplots(1, 1);
    fig_line.axes[0].series.push(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.2, 0.8, 0.4],
        label: None,
        color: Color::from_hex("#1d4e89").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        dash_pattern: Some(vec![8.0, 4.0]),
        dash_offset: Some(2.0),
        capstyle: Some(LineCap::Round),
        marker: MarkerShape::None,
        markersize: 0.0,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    fig_line.axes[0].config.grid_linestyle = Some(LineStyle::Dashed);
    fig_line.axes[0].config.grid_linewidth = Some(1.0);
    fig_line.axes[0].config.grid_alpha = Some(0.3);
    fig_line.axes[0].config.spine_linewidth = Some(1.5);
    let lay_line = plotato_layout::solve_layout(&fig_line).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &fig_line, &lay_line
    ));
    let img_direct = render_rgba_cpu(&fig_line, 100.0).unwrap();
    let img_wgpu = render_rgba_with_layout(&fig_line, &lay_line, 100.0).unwrap();
    assert!(count_non_bg_pixels(&img_direct, [255, 255, 255, 255]) > 100);
    assert!(count_non_bg_pixels(&img_wgpu, [255, 255, 255, 255]) > 100);

    // 2. QuadMesh + default-zorder bright magenta HLine must show magenta pixels on top in BOTH CPU and WGPU!
    let mut fig_mesh = FigureSpec::subplots(1, 1);
    fig_mesh.axes[0].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.0, 0.0, 0.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 0,
    });
    fig_mesh.axes[0].patches.push(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_hex("#ff00ff").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        alpha: 1.0,
        label: None,
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });
    fig_mesh.axes[0].annotations.push(AnnotationSpec {
        text: "Note".into(),
        x: 1.0,
        y: 1.5,
        color: Some(Color::BLACK),
        font_size: Some(9.0),
        align: TextAlign::Center,
        valign: plotato_style::TextVAlign::Center,
        font_weight: FontWeight::Normal,
        linespacing: None,
        in_axes_fraction: false,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: Some(Color::WHITE),
        bbox_edgecolor: Some(Color::BLACK),
        bbox_pad: 3.0,
        bbox_radius_pt: Some(4.0),
        bbox_linewidth: Some(1.2),
        italic: false,
        clip_on: None,
        font_family: None,
    });
    fig_mesh.axes[0].series.push(SeriesSpec::Contour {
        x: vec![0.0, 1.0, 2.0],
        y: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.5, 1.0, 0.5, 1.0, 1.5, 1.0, 1.5, 2.0],
        nrows: 3,
        ncols: 3,
        levels: vec![0.5, 1.0],
        filled: false,
        extend: ColorbarExtend::Neither,
        colormap: "Greys".into(),
        vmin: Some(0.0),
        vmax: Some(2.0),
        linewidth: 1.2,
        linewidths: None,
        linestyles: Some(vec![LineStyle::Solid, LineStyle::Dashed]),
        alpha: 1.0,
        label: None,
        zorder: 2,
    });
    let lay_mesh = plotato_layout::solve_layout(&fig_mesh).unwrap();
    let img_mesh_cpu = render_rgba_cpu(&fig_mesh, 100.0).unwrap();
    let img_mesh_wgpu = render_rgba_with_layout(&fig_mesh, &lay_mesh, 100.0).unwrap();
    let count_magenta = |img: &RgbaImage| -> usize {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 200 && px[0] > 200 && px[1] < 80 && px[2] > 200)
            .count()
    };
    assert!(
        count_magenta(&img_mesh_cpu) > 30,
        "default HLine must be visible above QuadMesh in CPU render, got {} magenta px",
        count_magenta(&img_mesh_cpu)
    );
    assert!(
        count_magenta(&img_mesh_wgpu) > 30,
        "default HLine must be visible above QuadMesh in WGPU render, got {} magenta px",
        count_magenta(&img_mesh_wgpu)
    );

    // 3. Explicit QuadMesh zorder=3 must COVER default-zorder HLine on both CPU and WGPU!
    let mut fig_mesh_z3 = FigureSpec::subplots(1, 1);
    fig_mesh_z3.axes[0].series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.0, 0.0, 0.0, 0.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".into(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 3,
    });
    fig_mesh_z3.axes[0].patches.push(PatchSpec::HLine {
        y: 1.0,
        xmin_frac: 0.0,
        xmax_frac: 1.0,
        color: Color::from_hex("#ff00ff").unwrap(),
        linewidth: 3.0,
        linestyle: LineStyle::Solid,
        alpha: 1.0,
        label: None,
        zorder: None,
        dash_pattern: None,
        dash_offset: None,
    });
    let lay_z3 = plotato_layout::solve_layout(&fig_mesh_z3).unwrap();
    let img_z3_cpu = render_rgba_cpu(&fig_mesh_z3, 100.0).unwrap();
    let img_z3_wgpu = render_rgba_with_layout(&fig_mesh_z3, &lay_z3, 100.0).unwrap();
    assert_eq!(
        count_magenta(&img_z3_cpu),
        0,
        "explicit zorder=3 QuadMesh must cover default HLine on CPU"
    );
    assert_eq!(
        count_magenta(&img_z3_wgpu),
        0,
        "explicit zorder=3 QuadMesh must cover default HLine on WGPU"
    );

    // 4. Odd-length dash [4, 2, 1] on CPU direct must NOT render solid (strictly fewer pixels than solid)
    let make_hline_fig = |pat: Option<Vec<f64>>| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].series.push(SeriesSpec::Line {
            x: vec![0.0, 10.0],
            y: vec![1.0, 1.0],
            label: None,
            color: Color::from_hex("#ff0000").unwrap(),
            linewidth: 2.5,
            linestyle: LineStyle::Solid,
            dash_pattern: pat,
            dash_offset: None,
            capstyle: None,
            marker: MarkerShape::None,
            markersize: 0.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
        f
    };
    let count_red = |img: &RgbaImage| -> usize {
        img.pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[3] > 200 && px[0] > 200 && px[1] < 80 && px[2] < 80)
            .count()
    };
    let f_solid = make_hline_fig(None);
    let f_odd = make_hline_fig(Some(vec![4.0, 2.0, 1.0]));
    let lay_odd = plotato_layout::solve_layout(&f_odd).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(&f_odd, &lay_odd));
    let px_solid = count_red(&render_rgba_cpu(&f_solid, 100.0).unwrap());
    let px_odd_cpu = count_red(&render_rgba_cpu(&f_odd, 100.0).unwrap());
    let px_odd_wgpu = count_red(&render_rgba_with_layout(&f_odd, &lay_odd, 100.0).unwrap());
    assert!(
        px_odd_cpu > 20 && px_odd_cpu < (px_solid as f64 * 0.75) as usize,
        "odd dash [4,2,1] on CPU direct must be dashed, not solid (odd={px_odd_cpu}, solid={px_solid})"
    );
    assert!(
        px_odd_wgpu > 20 && px_odd_wgpu < (px_solid as f64 * 0.75) as usize,
        "odd dash [4,2,1] on WGPU must be dashed (odd={px_odd_wgpu}, solid={px_solid})"
    );

    // 5. Asymmetric ErrorBar with elinewidth=0.2 vs capthick=3.0 on CPU direct & WGPU
    let make_eb_fig = |ct: f64| {
        let mut f = FigureSpec::subplots(1, 1);
        f.axes[0].config.grid_x = Some(false);
        f.axes[0].config.grid_y = Some(false);
        f.axes[0].series.push(SeriesSpec::ErrorBar {
            x: vec![1.0, 2.0],
            y: vec![5.0, 5.0],
            xerr: None,
            yerr: Some(vec![0.5, 0.5]),
            xerr_low: None,
            yerr_low: Some(vec![3.0, 3.0]),
            color: Color::BLACK,
            ecolor: Some(Color::from_hex("#ff0000").unwrap()),
            linewidth: 0.0,
            elinewidth: Some(0.2),
            capsize: 8.0,
            capthick: Some(ct),
            marker: MarkerShape::None,
            markersize: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 1,
        });
        f
    };
    let f_thin_cap = make_eb_fig(0.2);
    let f_thick_cap = make_eb_fig(3.0);
    let lay_thick = plotato_layout::solve_layout(&f_thick_cap).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &f_thick_cap,
        &lay_thick
    ));
    let red_thin_cpu = count_red(&render_rgba_cpu(&f_thin_cap, 100.0).unwrap());
    let red_thick_cpu = count_red(&render_rgba_cpu(&f_thick_cap, 100.0).unwrap());
    assert!(
        red_thick_cpu > red_thin_cpu * 2,
        "capthick=3.0 must draw significantly thicker caps than 0.2 on CPU direct ({red_thick_cpu} vs {red_thin_cpu})"
    );
    let red_thin_wgpu = count_red(
        &render_rgba_with_layout(
            &f_thin_cap,
            &plotato_layout::solve_layout(&f_thin_cap).unwrap(),
            100.0,
        )
        .unwrap(),
    );
    let red_thick_wgpu =
        count_red(&render_rgba_with_layout(&f_thick_cap, &lay_thick, 100.0).unwrap());
    assert!(
        red_thick_wgpu > red_thin_wgpu * 2,
        "capthick=3.0 must draw significantly thicker caps than 0.2 on WGPU ({red_thick_wgpu} vs {red_thin_wgpu})"
    );
}
