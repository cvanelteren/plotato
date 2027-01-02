use super::*;

#[test]
fn cpu_direct_wave2_audit_fixes_all_6_regressions() {
    use plotato_core::{AnnotationSpec, AxesSpec, GridCell, PatchSpec, ScaleKind, TwinKind};
    use plotato_style::{
        FontWeight, HatchPattern, LineStyle, SpineVisibility, TextAlign, TextVAlign,
    };

    let dpi = 144.0;
    let red = Color::from_hex("#ff0000").unwrap();
    let blue = Color::from_hex("#0000ff").unwrap();

    let make_bare_axes = || -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
        ax.config.grid_x = Some(false);
        ax.config.grid_y = Some(false);
        ax.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        ax.config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.xtick_loc = Some(plotato_core::TickLoc::Neither);
        ax.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        fig
    };

    let bbox_of =
        |img: &RgbaImage, pred: fn(u8, u8, u8) -> bool| -> Option<(u32, u32, u32, u32, usize)> {
            let mut min_x = u32::MAX;
            let mut min_y = u32::MAX;
            let mut max_x = 0u32;
            let mut max_y = 0u32;
            let mut count = 0usize;
            for y in 0..img.height {
                for x in 0..img.width {
                    let i = ((y * img.width + x) * 4) as usize;
                    if pred(img.pixels[i], img.pixels[i + 1], img.pixels[i + 2]) {
                        min_x = min_x.min(x);
                        min_y = min_y.min(y);
                        max_x = max_x.max(x);
                        max_y = max_y.max(y);
                        count += 1;
                    }
                }
            }
            if count > 0 {
                Some((min_x, min_y, max_x, max_y, count))
            } else {
                None
            }
        };
    let is_red =
        |r: u8, g: u8, b: u8| r > 150 && (r as i16 - g as i16) > 60 && (r as i16 - b as i16) > 60;
    let is_blue =
        |r: u8, g: u8, b: u8| b > 150 && (b as i16 - r as i16) > 60 && (b as i16 - g as i16) > 60;

    // --- Audit #1: Arrow patch inline label must clip strictly to plot_box ---
    {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0)
                .set_ylim(0.0, 1.0)
                .set_xlabel("Energy")
                .set_ylabel("Absorption");
            ax.config.grid_x = Some(false);
            ax.add_patch(PatchSpec::Arrow {
                x: 0.5,
                y: 0.5,
                xytext: [0.02, 0.5],
                text: Some("IDENTITY".into()),
                color: red,
                linewidth: 2.0,
                head_length: 6.0,
                head_width: 4.5,
                font_size: Some(15.0),
                clip_text: None,
                clip_ha: None,
                clip_va: None,
                clip_pad_pt: None,
                clip_rotation_deg: None,
                clip_bold: false,
                clip_italic: false,
                clip_linespacing: None,
                zorder: None,
            });
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        let pb = layout.axes[0].plot_box;
        let sx = direct.width as f64 / layout.figure_width_pt;
        let pb_left_px = (pb.x * sx).floor() as u32;
        let escaped_direct = count_red_pixels_in_rect(&direct, 0, 0, pb_left_px, direct.height);
        let escaped_svg = count_red_pixels_in_rect(&fallback, 0, 0, pb_left_px, fallback.height);
        assert_eq!(
            escaped_direct, 0,
            "Audit #1: arrow label escaped plot_box left edge on CPU ({escaped_direct} px)"
        );
        assert_eq!(
            escaped_svg, 0,
            "Audit #1: arrow label escaped plot_box left edge on SVG ({escaped_svg} px)"
        );
        let inside_direct =
            count_red_pixels_in_rect(&direct, pb_left_px, 0, direct.width, direct.height);
        assert!(
            inside_direct > 100,
            "Audit #1: expected visible red arrow inside plot_box, got {inside_direct}"
        );

        // Plain annotation extending into left margin must remain UNCLIPPED
        let mut fig_margin = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
        {
            let ax = fig_margin.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0)
                .set_ylim(0.0, 1.0)
                .set_ylabel("Absorption");
            ax.add_annotation(AnnotationSpec {
                text: "MARGIN".into(),
                x: 0.0,
                y: 0.5,
                color: Some(red),
                font_size: Some(14.0),
                align: TextAlign::Right,
                valign: TextVAlign::Center,
                font_weight: FontWeight::Bold,
                linespacing: None,
                in_axes_fraction: true,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
                clip_on: None,
                font_family: None,
            });
        }
        let lm = solve_layout(&fig_margin).unwrap();
        let img_m = crate::cpu_direct::render_rgba_cpu_direct(&fig_margin, &lm, dpi).unwrap();
        let pb_m_left =
            (lm.axes[0].plot_box.x * (img_m.width as f64 / lm.figure_width_pt)).floor() as u32;
        let margin_red = count_red_pixels_in_rect(&img_m, 0, 0, pb_m_left, img_m.height);
        assert!(
            margin_red > 40,
            "Audit #1: plain margin annotation must stay unclipped (got {margin_red} red px)"
        );
    }

    // --- Audit #2: Later opaque annotation box must strictly occlude earlier text ---
    {
        let mut fig = make_bare_axes();
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.add_annotation(AnnotationSpec {
                text: "AAAA".into(),
                x: 0.5,
                y: 0.5,
                color: Some(red),
                font_size: Some(20.0),
                align: TextAlign::Center,
                valign: TextVAlign::Center,
                font_weight: FontWeight::Normal,
                linespacing: None,
                in_axes_fraction: false,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: None,
                bbox_edgecolor: None,
                bbox_pad: 0.0,
                bbox_radius_pt: None,
                bbox_linewidth: None,
                italic: false,
                clip_on: None,
                font_family: None,
            });
            ax.add_annotation(AnnotationSpec {
                text: "BBBBBB".into(),
                x: 0.5,
                y: 0.5,
                color: Some(blue),
                font_size: Some(24.0),
                align: TextAlign::Center,
                valign: TextVAlign::Center,
                font_weight: FontWeight::Normal,
                linespacing: None,
                in_axes_fraction: false,
                rotation_deg: 0.0,
                border_color: None,
                border_width: 0.0,
                bbox_facecolor: Some(Color::WHITE),
                bbox_edgecolor: Some(Color::BLACK),
                bbox_pad: 5.0,
                bbox_radius_pt: None,
                bbox_linewidth: Some(1.0),
                italic: false,
                clip_on: None,
                font_family: None,
            });
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        assert_eq!(
            bbox_of(&direct, is_red).map(|b| b.4).unwrap_or(0),
            0,
            "Audit #2: earlier red text bled through later opaque white bbox on CPU"
        );
        assert_eq!(
            bbox_of(&fallback, is_red).map(|b| b.4).unwrap_or(0),
            0,
            "Audit #2: earlier red text bled through later opaque white bbox on SVG"
        );
        assert!(bbox_of(&direct, is_blue).map(|b| b.4).unwrap_or(0) > 100);
    }

    // --- Audit #3: Twin explicit zorder ref patches + default hline over twin raster ---
    {
        let mut fig = make_bare_axes();
        let theme = fig.theme.clone();
        let mut tx = AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.twin_kind = Some(TwinKind::TwinX);
        tx.set_ylim(0.0, 1.0);
        tx.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        tx.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        tx.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        tx.add_line(vec![0.0, 1.0], vec![0.0, 1.0], None, &theme);
        tx.add_patch(PatchSpec::HLine {
            y: 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: red,
            linewidth: 3.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: Some(5),
            dash_pattern: None,
            dash_offset: None,
        });
        tx.add_patch(PatchSpec::VSpan {
            xmin: 0.12,
            xmax: 0.22,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: blue,
            alpha: 1.0,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(5),
        });
        fig.axes_mut(0).unwrap().twin_x = Some(Box::new(tx));

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();
        assert!(
            bbox_of(&direct, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3a: twin zorder=5 hline missing on CPU"
        );
        assert!(
            bbox_of(&direct, is_blue).map(|b| b.4).unwrap_or(0) > 500,
            "Audit #3a: twin zorder=5 vspan missing on CPU"
        );
        assert!(
            bbox_of(&fallback, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3a: twin zorder=5 hline missing on SVG"
        );
        assert!(
            bbox_of(&fallback, is_blue).map(|b| b.4).unwrap_or(0) > 500,
            "Audit #3a: twin zorder=5 vspan missing on SVG"
        );

        // Case 3b: default hline over twin Image raster
        let mut fig_img = make_bare_axes();
        let mut tx_img = AxesSpec::new(
            11,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx_img.twin_kind = Some(TwinKind::TwinX);
        tx_img.set_ylim(0.0, 1.0);
        tx_img.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        tx_img.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        tx_img.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        tx_img.add_series(SeriesSpec::Image {
            data: (0..25).map(|i| i as f64).collect(),
            nrows: 5,
            ncols: 5,
            extent: Some([0.0, 1.0, 0.0, 1.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(24.0),
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        tx_img.add_patch(PatchSpec::HLine {
            y: 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: red,
            linewidth: 3.0,
            linestyle: LineStyle::Solid,
            alpha: 1.0,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        fig_img.axes_mut(0).unwrap().twin_x = Some(Box::new(tx_img));
        let l_img = solve_layout(&fig_img).unwrap();
        let d_img = crate::cpu_direct::render_rgba_cpu_direct(&fig_img, &l_img, dpi).unwrap();
        let s_img = render_rgba_cpu_svg_fallback(&fig_img, &l_img, dpi).unwrap();
        assert!(
            bbox_of(&d_img, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3b: twin default hline hidden under Image on CPU"
        );
        assert!(
            bbox_of(&s_img, is_red).map(|b| b.4).unwrap_or(0) > 200,
            "Audit #3b: twin default hline hidden under Image on SVG"
        );
    }

    // --- Audit #4: Twin annotations use combined host+twin shared-axis transform ---
    for (case_name, xscale, xlim, invert_x, yscale, ylim, is_twin_y, data_pt, text_pt) in [
        (
            "log_shared_x",
            ScaleKind::Log { base: 10.0 },
            (1.0, 100.0),
            false,
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            (10.0, 0.5),
            (10.0, 0.6),
        ),
        (
            "invert_shared_x",
            ScaleKind::Linear,
            (0.0, 10.0),
            true,
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            (1.0, 0.5),
            (1.0, 0.6),
        ),
        (
            "symlog_shared_y",
            ScaleKind::Linear,
            (0.0, 1.0),
            false,
            ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            (-100.0, 100.0),
            true,
            (0.5, 10.0),
            (0.6, 10.0),
        ),
    ] {
        let mut fig = make_bare_axes();
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = xscale;
            ax.config.yscale = yscale;
            ax.set_xlim(xlim.0, xlim.1).set_ylim(ylim.0, ylim.1);
            ax.config.invert_x = invert_x;
        }
        let mut twin = AxesSpec::new(
            20,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        twin.config.spines = Some(SpineVisibility {
            left: false,
            right: false,
            top: false,
            bottom: false,
        });
        twin.config.xtick_label_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.ytick_label_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.xtick_loc = Some(plotato_core::TickLoc::Neither);
        twin.config.ytick_loc = Some(plotato_core::TickLoc::Neither);
        if is_twin_y {
            twin.twin_kind = Some(TwinKind::TwinY);
            twin.set_xlim(0.0, 1.0);
        } else {
            twin.twin_kind = Some(TwinKind::TwinX);
            twin.set_ylim(0.0, 1.0);
        }
        twin.add_series(SeriesSpec::Scatter {
            x: vec![data_pt.0],
            y: vec![data_pt.1],
            sizes: vec![64.0],
            color: red,
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            marker: plotato_style::MarkerShape::Circle,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            zorder: 2,
            source_len: None,
            source_indices: None,
        });
        twin.add_annotation(AnnotationSpec {
            text: "X".into(),
            x: text_pt.0,
            y: text_pt.1,
            color: Some(blue),
            font_size: Some(16.0),
            align: TextAlign::Center,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Bold,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: None,
            bbox_pad: 0.0,
            bbox_radius_pt: None,
            bbox_linewidth: None,
            italic: false,
            clip_on: None,
            font_family: None,
        });
        if is_twin_y {
            fig.axes_mut(0).unwrap().twin_y = Some(Box::new(twin));
        } else {
            fig.axes_mut(0).unwrap().twin_x = Some(Box::new(twin));
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let rb = bbox_of(&img, is_red).expect("missing red scatter");
            let bb = bbox_of(&img, is_blue).expect("missing blue twin annotation");
            let r_cx = 0.5 * (rb.0 + rb.2) as f64;
            let r_cy = 0.5 * (rb.1 + rb.3) as f64;
            let b_cx = 0.5 * (bb.0 + bb.2) as f64;
            let b_cy = 0.5 * (bb.1 + bb.3) as f64;
            if is_twin_y {
                assert!(
                    (r_cy - b_cy).abs() < 6.0,
                    "Audit #4 ({case_name}, {backend_name}): twin_y annotation y={b_cy:.1} != scatter y={r_cy:.1}"
                );
            } else {
                assert!(
                    (r_cx - b_cx).abs() < 6.0,
                    "Audit #4 ({case_name}, {backend_name}): twin_x annotation x={b_cx:.1} != scatter x={r_cx:.1}"
                );
            }
        }
    }

    // --- Audit #5: Rotated rich mathtext stays strictly inside its bbox ---
    for rot_deg in [-90.0_f64, 90.0_f64] {
        let mut fig = make_bare_axes();
        fig.axes_mut(0).unwrap().add_annotation(AnnotationSpec {
            text: r"$\frac{x^2}{y}$".into(),
            x: 0.5,
            y: 0.5,
            color: Some(red),
            font_size: Some(25.0),
            align: TextAlign::Center,
            valign: TextVAlign::Top,
            font_weight: FontWeight::Normal,
            linespacing: None,
            in_axes_fraction: false,
            rotation_deg: rot_deg,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: None,
            bbox_edgecolor: Some(blue),
            bbox_pad: 2.0,
            bbox_radius_pt: Some(0.0),
            bbox_linewidth: Some(1.5),
            italic: false,
            clip_on: None,
            font_family: None,
        });
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let (rx0, ry0, rx1, ry1, rcnt) = bbox_of(&img, is_red).expect("missing red rich math");
            let (bx0, by0, bx1, by1, bcnt) = bbox_of(&img, is_blue).expect("missing blue bbox");
            assert!(rcnt > 40 && bcnt > 40);
            assert!(
                rx0 >= bx0 && rx1 <= bx1 && ry0 >= by0 && ry1 <= by1,
                "Audit #5 (rot={rot_deg}, {backend_name}): rich math ({rx0}..{rx1}, {ry0}..{ry1}) escaped bbox ({bx0}..{bx1}, {by0}..{by1})"
            );
        }
    }

    // --- Audit #6: Inner title box respects active font stack ("Arial, DejaVu Sans Mono") ---
    {
        let _lock = TEST_FONT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let mut fig = make_bare_axes();
        fig.theme.font_families = vec!["Arial".into(), "DejaVu Sans Mono".into()];
        fig.theme.axes_edgecolor = blue;
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.config.uctitle = Some("i".repeat(24));
            ax.config.title_bbox = true;
            ax.config.title_color = Some(red);
        }
        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        for (backend_name, img) in [
            (
                "CPU",
                crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap(),
            ),
            (
                "SVG",
                render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap(),
            ),
        ] {
            let (rx0, ry0, rx1, ry1, rcnt) = bbox_of(&img, is_red).expect("missing red mono title");
            let (bx0, by0, bx1, by1, bcnt) =
                bbox_of(&img, is_blue).expect("missing blue title bbox");
            assert!(rcnt > 80 && bcnt > 80);
            assert!(
                rx0 >= bx0 && rx1 <= bx1 && ry0 >= by0 && ry1 <= by1,
                "Audit #6 ({backend_name}): mono title ({rx0}..{rx1}, {ry0}..{ry1}) escaped title bbox ({bx0}..{bx1}, {by0}..{by1})"
            );
        }
    }
}
