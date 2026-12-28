use super::*;
use crate::spec::{AnnotationSpec, AxesProjection, InsetSpec, PanelSpec};
use plotato_style::{Color, FontWeight, MarkerShape, TextAlign, TextVAlign};

fn line_fig_sized(title: &str, label: &str, color: Color, markersize: f64) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].set_title(title);
    fig.axes[0].add_series(SeriesSpec::Line {
        x: vec![0.0, 1.0, 2.0],
        y: vec![1.0, 2.0, 1.5],
        label: Some(label.to_string()),
        color,
        linewidth: 1.5,
        linestyle: plotato_style::LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        capstyle: None,
        marker: MarkerShape::Square,
        markersize,
        markerfacecolor: None,
        markeredgecolor: None,
        markeredgewidth: None,
        alpha: 1.0,
        step: crate::spec::StepMode::None,
        zorder: 1,
        bounds_override: None,
        exclude_from_bounds: false,
    });
    fig
}

fn line_fig(title: &str, label: &str, color: Color) -> FigureSpec {
    line_fig_sized(title, label, color, 6.0)
}

#[test]
fn nested_lcm_unification_and_non_destructive_semantics() {
    let a = line_fig("A", "a", Color::from_rgba8(31, 119, 180, 255));
    let b = line_fig("B", "b", Color::from_rgba8(255, 127, 14, 255));
    let c = line_fig("C", "c", Color::from_rgba8(44, 160, 44, 255));
    let d = line_fig("D", "d", Color::from_rgba8(214, 39, 40, 255));
    let e = line_fig("E", "e", Color::from_rgba8(148, 103, 189, 255));
    let f = line_fig("F", "f", Color::from_rgba8(140, 86, 75, 255));

    let a_snap = a.clone();
    // (a | (b / c)) / (d | e | f)
    let tree = (ComposeNode::from(&a) | (ComposeNode::from(&b) / ComposeNode::from(&c)))
        / (ComposeNode::from(&d) | ComposeNode::from(&e) | ComposeNode::from(&f));
    let opts = ComposeOptions::new()
        .with_abc("(a)")
        .with_suptitle("Nested Plate");
    let spec = compose_specs(&tree, &opts).expect("compose nested tree");

    assert_eq!(a, a_snap);
    assert_eq!(spec.grid.nrows, 3);
    assert_eq!(spec.grid.ncols, 6);
    assert_eq!(spec.axes.len(), 6);
    assert_eq!(spec.grid.share_x, ShareMode::None);
    assert_eq!(spec.grid.share_y, ShareMode::None);
    assert_eq!(spec.suptitle.as_deref(), Some("Nested Plate"));
    assert_eq!(spec.abc.as_ref().map(|x| x.style.as_str()), Some("(a)"));

    // Verify exact GridCells
    assert_eq!(
        spec.axes[0].cell,
        GridCell {
            row: 0,
            col: 0,
            rowspan: 2,
            colspan: 3
        }
    );
    assert_eq!(
        spec.axes[1].cell,
        GridCell {
            row: 0,
            col: 3,
            rowspan: 1,
            colspan: 3
        }
    );
    assert_eq!(
        spec.axes[2].cell,
        GridCell {
            row: 1,
            col: 3,
            rowspan: 1,
            colspan: 3
        }
    );
    assert_eq!(
        spec.axes[3].cell,
        GridCell {
            row: 2,
            col: 0,
            rowspan: 1,
            colspan: 2
        }
    );
    assert_eq!(
        spec.axes[4].cell,
        GridCell {
            row: 2,
            col: 2,
            rowspan: 1,
            colspan: 2
        }
    );
    assert_eq!(
        spec.axes[5].cell,
        GridCell {
            row: 2,
            col: 4,
            rowspan: 1,
            colspan: 2
        }
    );
}

#[test]
fn degenerate_extreme_ratios_return_clean_error_without_panic_or_overlap() {
    let a = FigureSpec::subplots(1, 1);
    let b = FigureSpec::subplots(1, 1);

    // Extreme horizontal ratios in jagged grid (both directions)
    for wr in [[1.0, 1e-12], [1e-12, 1.0]] {
        let err = compose_grid(
            &[vec![Some(&a), Some(&b)], vec![Some(&a)]],
            Some(&wr),
            None,
            &ComposeOptions::default(),
        )
        .expect_err("extreme width_ratios must return CoreError, not panic or overlap");
        assert!(err.to_string().contains("collapse"));
    }

    // Extreme vertical ratios in HStack of VStack
    for hr in [[1.0, 1e-12], [1e-12, 1.0]] {
        let left = ComposeNode::vstack_with_ratios(
            vec![ComposeNode::from(&a), ComposeNode::from(&b)],
            hr.to_vec(),
        );
        let root = left | ComposeNode::from(&a);
        let err = compose_specs(&root, &ComposeOptions::default())
            .expect_err("extreme height_ratios must return CoreError");
        assert!(err.to_string().contains("collapse"));
    }
}

#[test]
fn custom_colormap_does_not_shadow_sibling_builtin_and_dedups_across_three_children() {
    let make_img = |cmap: &str, custom_lut: Option<Vec<[u8; 4]>>| -> FigureSpec {
        let mut f = FigureSpec::subplots(1, 1);
        if let Some(lut) = custom_lut {
            f.custom_colormaps.insert(cmap.to_string(), lut);
        }
        f.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: cmap.to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        f
    };

    // 1. Sibling uses built-in "Viridis"/"Viridis_r"/"Viridis_s"/"Viridis_r_s",
    //    other defines custom colormap under the exact same literal name (both orders)
    for name in ["Viridis", "Viridis_r", "Viridis_s", "Viridis_r_s"] {
        let builtin_v = make_img(name, None);
        let custom_v = make_img(name, Some(vec![[0, 0, 0, 255], [255, 0, 0, 255]]));

        for pair in [[&builtin_v, &custom_v], [&custom_v, &builtin_v]] {
            let comp = compose_h(&pair, None, &ComposeOptions::default()).expect("compose");
            assert!(
                !comp
                    .custom_colormaps
                    .keys()
                    .any(|k| k.eq_ignore_ascii_case(name)),
                "custom {name} must be renamed so built-in {name} is not shadowed"
            );
            let cm0 = match &comp.axes[0].series[0] {
                SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                _ => unreachable!(),
            };
            let cm1 = match &comp.axes[1].series[0] {
                SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                _ => unreachable!(),
            };
            assert_ne!(cm0, cm1);
            assert!(cm0 == name || cm1 == name);
        }
    }

    // 2. compose([red, blue, blue]) with same-name custom colormaps stores only 2 LUTs
    let red = make_img("brand", Some(vec![[0, 0, 0, 255], [255, 0, 0, 255]]));
    let blue = make_img("brand", Some(vec![[0, 0, 0, 255], [0, 0, 255, 255]]));
    let comp3 =
        compose_h(&[&red, &blue, &blue], None, &ComposeOptions::default()).expect("compose 3");
    assert_eq!(
        comp3.custom_colormaps.len(),
        2,
        "expected exactly 2 distinct LUTs, got {:?}",
        comp3.custom_colormaps.keys().collect::<Vec<_>>()
    );
    let cm1 = match &comp3.axes[1].series[0] {
        SeriesSpec::Image { colormap, .. } => colormap.as_str(),
        _ => unreachable!(),
    };
    let cm2 = match &comp3.axes[2].series[0] {
        SeriesSpec::Image { colormap, .. } => colormap.as_str(),
        _ => unreachable!(),
    };
    assert_eq!(cm1, cm2);

    // 3. Custom modified reference ("brand_r") vs sibling literal custom ("brand_r")
    let make_custom = |key: &str, ref_name: &str, lut: Vec<[u8; 4]>| -> FigureSpec {
        let mut f = FigureSpec::subplots(1, 1);
        f.custom_colormaps.insert(key.to_string(), lut);
        f.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: ref_name.to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        f.add_colorbar(GuideTarget::Axes(0), Side::Right, ref_name, 0.0, 3.0, None);
        f
    };

    let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
    let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
    for suf in ["_r", "_s", "_r_s"] {
        let suffixed = format!("brand{suf}");
        let a = make_custom("brand", &suffixed, red_lut.clone());
        let b = make_custom(&suffixed, &suffixed, blue_lut.clone());
        for pair in [[&a, &b], [&b, &a]] {
            let comp = compose_h(&pair, None, &ComposeOptions::default())
                .expect("compose custom modified vs literal");
            comp.validate().expect("composed validates");
            let r0 = match &comp.axes[0].series[0] {
                SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                _ => unreachable!(),
            };
            let r1 = match &comp.axes[1].series[0] {
                SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                _ => unreachable!(),
            };
            assert_ne!(r0, r1);
            let lut0 = comp.resolve_colormap(r0).unwrap().lut;
            let lut1 = comp.resolve_colormap(r1).unwrap().lut;
            let exp0 = pair[0].resolve_colormap(&suffixed).unwrap().lut;
            let exp1 = pair[1].resolve_colormap(&suffixed).unwrap().lut;
            assert_eq!(lut0, exp0);
            assert_eq!(lut1, exp1);
        }
    }

    // 4. Identical LUT under literal "brand_r" + unsuffixed "other" used via "other_r"
    let lit_r = make_custom("brand_r", "brand_r", red_lut.clone());
    let mod_other = make_custom("other", "other_r", red_lut.clone());
    let comp_reuse = compose_h(&[&lit_r, &mod_other], None, &ComposeOptions::default())
        .expect("must not produce invalid brand_r_r");
    comp_reuse.validate().expect("validates cleanly");
    let r0 = match &comp_reuse.axes[0].series[0] {
        SeriesSpec::Image { colormap, .. } => colormap.as_str(),
        _ => unreachable!(),
    };
    let r1 = match &comp_reuse.axes[1].series[0] {
        SeriesSpec::Image { colormap, .. } => colormap.as_str(),
        _ => unreachable!(),
    };
    assert_eq!(
        comp_reuse.resolve_colormap(r0).unwrap().lut,
        lit_r.resolve_colormap("brand_r").unwrap().lut
    );
    assert_eq!(
        comp_reuse.resolve_colormap(r1).unwrap().lut,
        mod_other.resolve_colormap("other_r").unwrap().lut
    );

    // 5. Round 4 invariance: dedup-induced alias (`brand` RED + literal `brand_r` BLUE
    //    + `other` RED referenced as `other_r`) in ALL orders & nested compositions
    let green_lut = vec![[0, 0, 0, 255], [0, 255, 0, 255]];
    let make_multi = |regs: &[(&str, Vec<[u8; 4]>)], ref_name: &str| -> FigureSpec {
        let mut f = FigureSpec::subplots(1, 1);
        for (k, lut) in regs {
            f.custom_colormaps.insert((*k).to_string(), lut.clone());
        }
        f.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0, 2.0, 3.0],
            nrows: 2,
            ncols: 2,
            extent: None,
            colormap: ref_name.to_string(),
            vmin: None,
            vmax: None,
            origin_lower: true,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        f.add_colorbar(GuideTarget::Axes(0), Side::Right, ref_name, 0.0, 3.0, None);
        f
    };
    let verify_invariance = |comp: &FigureSpec, leaves: &[(&FigureSpec, &str)]| {
        comp.validate().expect("composed validates");
        for (idx, (leaf, orig_ref)) in leaves.iter().enumerate() {
            let comp_ref = match &comp.axes[idx].series[0] {
                SeriesSpec::Image { colormap, .. } => colormap.as_str(),
                _ => unreachable!(),
            };
            assert_eq!(
                comp.resolve_colormap(comp_ref).unwrap().lut,
                leaf.resolve_colormap(orig_ref).unwrap().lut,
                "panel {idx} LUT mismatch (orig={orig_ref}, comp={comp_ref})"
            );
        }
    };

    for suf in ["_r", "_s", "_r_s"] {
        let bs = format!("brand{suf}");
        let os = format!("other{suf}");
        let a = make_multi(&[("brand", red_lut.clone())], "brand");
        let b = make_multi(&[(&bs, blue_lut.clone())], &bs);
        let c = make_multi(&[("other", red_lut.clone())], &os);

        // All orders: abc, acb, cab
        for order in [
            vec![(&a, "brand"), (&b, bs.as_str()), (&c, os.as_str())],
            vec![(&a, "brand"), (&c, os.as_str()), (&b, bs.as_str())],
            vec![(&c, os.as_str()), (&a, "brand"), (&b, bs.as_str())],
        ] {
            let specs: Vec<&FigureSpec> = order.iter().map(|(s, _)| *s).collect();
            let comp = compose_h(&specs, None, &ComposeOptions::default()).unwrap();
            verify_invariance(&comp, &order);
        }

        // Nested ((a | b) | c) and (a | (b | c))
        let ab = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
        let ab_c = compose_h(&[&ab, &c], None, &ComposeOptions::default()).unwrap();
        verify_invariance(&ab_c, &[(&a, "brand"), (&b, &bs), (&c, &os)]);
        let bc = compose_h(&[&b, &c], None, &ComposeOptions::default()).unwrap();
        let a_bc = compose_h(&[&a, &bc], None, &ComposeOptions::default()).unwrap();
        verify_invariance(&a_bc, &[(&a, "brand"), (&b, &bs), (&c, &os)]);

        // Exact key in child whose base was renamed:
        // Child 0: {brand: RED} ref brand
        // Child 1: {brand: BLUE, brand+suf: GREEN} ref brand+suf
        let ex = make_multi(
            &[("brand", blue_lut.clone()), (&bs, green_lut.clone())],
            &bs,
        );
        let comp_ab = compose_h(&[&a, &ex], None, &ComposeOptions::default()).unwrap();
        verify_invariance(&comp_ab, &[(&a, "brand"), (&ex, &bs)]);
        let comp_ba = compose_h(&[&ex, &a], None, &ComposeOptions::default()).unwrap();
        verify_invariance(&comp_ba, &[(&ex, &bs), (&a, "brand")]);
    }
}

#[test]
fn exhaustive_nested_id_guide_colormap_and_annotation_remapping() {
    let mut f1 = FigureSpec::subplots(1, 1);
    f1.custom_colormaps
        .insert("brand".to_string(), vec![[0, 0, 0, 255], [255, 0, 0, 255]]);
    f1.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "brand".to_string(),
        vmin: None,
        vmax: None,
        origin_lower: true,
        interpolation: crate::spec::Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    let twin = AxesSpec::new(1, f1.axes[0].cell);
    f1.axes[0].twin_x = Some(Box::new(twin));
    let panel_ax = AxesSpec::new(2, f1.axes[0].cell);
    f1.axes[0].panels.push(PanelSpec {
        side: Side::Top,
        width_pt: 24.0,
        pad_pt: 4.0,
        axes: Box::new(panel_ax),
        share: true,
    });
    let inset_ax = AxesSpec::new(3, f1.axes[0].cell);
    f1.axes[0].insets.push(InsetSpec {
        bounds_frac: [0.55, 0.55, 0.35, 0.35],
        bounds_in_figure: false,
        is_figure_artist_overlay: false,
        is_positioned_axes: false,
        indicate_zoom: false,
        indicator_color: Color::BLACK,
        indicator_linewidth: None,
        indicator_facecolor: None,
        indicator_dashed: false,
        axes: Box::new(inset_ax),
    });
    f1.add_colorbar(GuideTarget::Axes(1), Side::Right, "brand_r", 0.0, 3.0, None);
    f1.add_colorbar(GuideTarget::Figure, Side::Bottom, "brand", 0.0, 3.0, None);
    f1.annotations.push(AnnotationSpec {
        text: "TopNote".to_string(),
        x: 0.5,
        y: 0.5,
        color: None,
        font_size: None,
        align: TextAlign::Center,
        valign: TextVAlign::Center,
        font_weight: FontWeight::Normal,
        italic: false,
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
        clip_on: None,
        font_family: None,
    });

    let mut f2 = FigureSpec::subplots(1, 1);
    f2.custom_colormaps
        .insert("brand".to_string(), vec![[0, 0, 0, 255], [0, 255, 0, 255]]);
    f2.axes[0].projection = AxesProjection::Polar;
    f2.axes[0].add_series(SeriesSpec::Image {
        data: vec![0.0, 1.0, 2.0, 3.0],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "brand_r".to_string(),
        vmin: None,
        vmax: None,
        origin_lower: true,
        interpolation: crate::spec::Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 0,
    });
    f2.add_colorbar(GuideTarget::Axes(0), Side::Right, "brand", 0.0, 3.0, None);

    let composed = compose_v(&[&f1, &f2], None, &ComposeOptions::default())
        .expect("compose_v with collisions");
    composed.validate().expect("composed validates cleanly");

    let ids = composed.all_axes_ids();
    assert_eq!(ids, vec![0, 1, 2, 3, 4]);

    assert!(composed.custom_colormaps.contains_key("brand"));
    assert!(composed.custom_colormaps.contains_key("brand__p1"));
    if let SeriesSpec::Image { colormap, .. } = &composed.axes[1].series[0] {
        assert_eq!(colormap, "brand__p1_r");
    } else {
        panic!("expected Image series");
    }

    assert!(matches!(
        composed.guides[1],
        GuideSpec::Colorbar {
            target: GuideTarget::GridSpan {
                row_start: 0,
                row_end: 0,
                col_start: 0,
                col_end: 0
            },
            ..
        }
    ));
    match &composed.guides[2] {
        GuideSpec::Colorbar {
            target, colormap, ..
        } => {
            assert_eq!(*target, GuideTarget::Axes(4));
            assert_eq!(colormap, "brand__p1");
        }
        _ => panic!("expected Colorbar"),
    }

    assert!((composed.annotations[0].x - 0.5).abs() < 1e-9);
    assert!((composed.annotations[0].y - 0.75).abs() < 1e-9);
}

#[test]
fn collect_legends_consistent_across_explicit_implicit_and_marker_sizes() {
    let c1 = Color::from_rgba8(31, 119, 180, 255);
    let c2 = Color::from_rgba8(214, 39, 40, 255);

    // Explicit legend on f1 + implicit labeled series on f2 -> both collected
    let mut f1 = line_fig("Left", "Model", c1);
    f1.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let f2 = line_fig("Right", "Control", c2);

    let opts = ComposeOptions::new().with_collect_legends(Side::Bottom);
    let comp = compose_h(&[&f1, &f2], None, &opts).expect("collect legends");
    assert_eq!(comp.guides.len(), 1);
    match &comp.guides[0] {
        GuideSpec::Legend {
            target,
            loc,
            entries,
            ..
        } => {
            assert_eq!(*target, GuideTarget::Figure);
            assert_eq!(*loc, LegendLocation::OuterBottom);
            let labels: Vec<&str> = entries.iter().map(|e| e.label.as_str()).collect();
            assert_eq!(labels, vec!["Model", "Control"]);
        }
        _ => panic!("expected collected Legend"),
    }

    // Different marker sizes with identical label+color+marker are NOT collapsed
    let mut s_small = line_fig_sized("S", "A", c1, 3.0);
    s_small.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let mut s_large = line_fig_sized("L", "A", c1, 12.0);
    s_large.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let comp_sz = compose_h(&[&s_small, &s_large], None, &opts).expect("collect sizes");
    match &comp_sz.guides[0] {
        GuideSpec::Legend { entries, .. } => {
            assert_eq!(entries.len(), 2);
            assert_eq!(entries[0].markersize, Some(3.0));
            assert_eq!(entries[1].markersize, Some(12.0));
        }
        _ => panic!("expected Legend"),
    }
}

#[test]
fn preserves_child_shared_groups_when_plate_has_share_none() {
    let mut shared = FigureSpec::subplots(2, 1);
    shared.grid.share_x = ShareMode::Auto;
    shared
        .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
        .unwrap();
    shared
        .add_line(1, vec![100.0, 200.0], vec![0.0, 1.0], None)
        .unwrap();

    let other = line_fig("Other", "O", Color::BLACK);
    let comp = compose_h(&[&shared, &other], None, &ComposeOptions::default())
        .expect("compose shared child");
    assert_eq!(comp.grid.share_x, ShareMode::None);
    // Both axes from `shared` share a non-None `share_group_x` ID; sibling `other` has None
    assert!(comp.axes[0].share_group_x.is_some());
    assert_eq!(comp.axes[0].share_group_x, comp.axes[1].share_group_x);
    assert_eq!(comp.axes[2].share_group_x, None);

    // Nested re-composition remaps pre-existing share_group_x without colliding with siblings
    let comp2 = compose_h(&[&comp, &comp], None, &ComposeOptions::default())
        .expect("nested compose preserves share_group_x");
    assert_eq!(comp2.axes[0].share_group_x, comp2.axes[1].share_group_x);
    assert_eq!(comp2.axes[3].share_group_x, comp2.axes[4].share_group_x);
    assert_ne!(comp2.axes[0].share_group_x, comp2.axes[3].share_group_x);
}

#[test]
fn mixed_light_and_dark_theme_preserves_contrast_and_dark_axes_facecolor() {
    let a = FigureSpec::subplots(1, 1);
    let mut dark = FigureSpec::subplots(1, 1).with_theme(Theme::dark());
    dark.axes[0].set_title("DARKTITLE").set_xlabel("DARKLABEL");
    dark.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

    let comp =
        compose_h(&[&a, &dark], None, &ComposeOptions::default()).expect("compose light | dark");
    // Dark plot box interior preserved
    assert_eq!(
        comp.axes[1].config.facecolor,
        Some(Theme::dark().axes_facecolor)
    );
    // Outer title_color must NOT be forced to near-white on the light plate canvas
    assert_eq!(comp.axes[1].config.title_color, None);
    assert_eq!(comp.axes[1].config.xlabel_color, None);
    // Inner legend keeps plate facecolor polarity (None -> light frame for black plate text)
    match &comp.guides[0] {
        GuideSpec::Legend { facecolor, .. } => assert_eq!(*facecolor, None),
        _ => panic!("expected Legend"),
    }
}

#[test]
fn validation_rejects_empty_bad_ratios_and_text_mode_mismatch() {
    assert!(compose_specs(&ComposeNode::Empty, &ComposeOptions::default()).is_err());
    assert!(compose_specs(&ComposeNode::hstack(vec![]), &ComposeOptions::default()).is_err());

    let a = FigureSpec::subplots(1, 1);
    let b = FigureSpec::subplots(1, 1);
    assert!(compose_h(&[&a, &b], Some(&[1.0]), &ComposeOptions::default()).is_err());
    assert!(compose_h(&[&a, &b], Some(&[1.0, 0.0]), &ComposeOptions::default()).is_err());
    assert!(
        compose_h(
            &[&a, &b],
            Some(&[1.0, f64::NAN]),
            &ComposeOptions::default()
        )
        .is_err()
    );

    let typ = FigureSpec::subplots(1, 1).with_text_mode(TextMode::Typst);
    let err = compose_h(&[&a, &typ], None, &ComposeOptions::default()).unwrap_err();
    assert!(err.to_string().contains("incompatible text_mode"));
}

#[test]
fn non_uniform_child_ratios_preserve_exact_proportions_across_vstack() {
    let mut top = FigureSpec::subplots(1, 2);
    top.grid.width_ratios = vec![1.0, 3.0];
    let bot = FigureSpec::subplots(1, 2);
    let composed =
        compose_v(&[&top, &bot], None, &ComposeOptions::default()).expect("vstack non-uniform");
    assert_eq!(composed.grid.ncols, 3);
    let sum: f64 = composed.grid.width_ratios.iter().sum();
    let fracs: Vec<f64> = composed.grid.width_ratios.iter().map(|w| w / sum).collect();
    assert!((fracs[0] - 0.25).abs() < 1e-9);
    assert!((fracs[1] - 0.25).abs() < 1e-9);
    assert!((fracs[2] - 0.50).abs() < 1e-9);
    assert_eq!(composed.axes[0].cell.colspan, 1);
    assert_eq!(composed.axes[1].cell.colspan, 2);
    assert_eq!(composed.axes[2].cell.colspan, 2);
    assert_eq!(composed.axes[3].cell.colspan, 1);
}

#[test]
fn typst_preamble_merging_and_theme_preservation() {
    let a = FigureSpec::subplots(1, 1)
        .with_text_mode(TextMode::Typst)
        .with_typst_preamble("#let foo = 1");
    let b = FigureSpec::subplots(1, 1)
        .with_text_mode(TextMode::Typst)
        .with_typst_preamble("#let bar = 2")
        .with_theme(Theme::dark());
    let composed = compose_h(&[&a, &b], None, &ComposeOptions::default())
        .expect("compose typst + mixed theme");
    assert_eq!(composed.text_mode, TextMode::Typst);
    assert_eq!(
        composed.typst_preamble.as_deref(),
        Some("#let foo = 1\n#let bar = 2")
    );
    assert_eq!(
        composed.axes[1].config.facecolor,
        Some(Theme::dark().axes_facecolor)
    );
}

#[test]
fn exact_case_custom_keys_stay_distinct_across_composition() {
    let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
    let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
    for (k0, k1) in [("Brand", "brand"), ("Brand_r", "brand_r")] {
        let mut f = FigureSpec::subplots(1, 2);
        f.custom_colormaps.insert(k0.to_string(), red_lut.clone());
        f.custom_colormaps.insert(k1.to_string(), blue_lut.clone());
        for (idx, k) in [(0, k0), (1, k1)] {
            f.axes[idx].add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0],
                nrows: 1,
                ncols: 2,
                extent: None,
                colormap: k.to_string(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                origin_lower: false,
                interpolation: crate::spec::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            });
        }
        let g = compose_h(&[&f, &f], None, &ComposeOptions::default()).unwrap();
        assert_eq!(g.axes.len(), 4);
        let extract = |spec: &FigureSpec, idx: usize| -> Vec<[u8; 4]> {
            match &spec.axes[idx].series[0] {
                SeriesSpec::Image { colormap, .. } => spec.resolve_colormap(colormap).unwrap().lut,
                _ => unreachable!(),
            }
        };
        assert_eq!(extract(&g, 0), red_lut);
        assert_eq!(extract(&g, 1), blue_lut);
        assert_eq!(extract(&g, 2), red_lut);
        assert_eq!(extract(&g, 3), blue_lut);
    }
}

#[test]
fn cancelled_modifier_suffixes_resolve_to_builtins_not_renamed_custom() {
    let red_lut = vec![[0, 0, 0, 255], [255, 0, 0, 255]];
    let blue_lut = vec![[0, 0, 0, 255], [0, 0, 255, 255]];
    for suffix in ["_r", "_s_r_s", "_r_r", "_s_s", "_r_s_R_S"] {
        let mut a = FigureSpec::subplots(1, 1);
        a.custom_colormaps
            .insert("Viridis".to_string(), blue_lut.clone());
        a.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0],
            nrows: 1,
            ncols: 2,
            extent: None,
            colormap: "Viridis".to_string(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: false,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let mut b = FigureSpec::subplots(1, 1);
        b.custom_colormaps
            .insert("Viridis".to_string(), red_lut.clone());
        let ref_name = format!("Viridis{suffix}");
        b.axes[0].add_series(SeriesSpec::Image {
            data: vec![0.0, 1.0],
            nrows: 1,
            ncols: 2,
            extent: None,
            colormap: ref_name.clone(),
            vmin: Some(0.0),
            vmax: Some(1.0),
            origin_lower: false,
            interpolation: crate::spec::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        });
        let expected_a = a.resolve_colormap("Viridis").unwrap().lut;
        let expected_b = b.resolve_colormap(&ref_name).unwrap().lut;
        let comp = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
        let cm_a = match &comp.axes[0].series[0] {
            SeriesSpec::Image { colormap, .. } => comp.resolve_colormap(colormap).unwrap().lut,
            _ => unreachable!(),
        };
        let cm_b = match &comp.axes[1].series[0] {
            SeriesSpec::Image { colormap, .. } => comp.resolve_colormap(colormap).unwrap().lut,
            _ => unreachable!(),
        };
        assert_eq!(cm_a, expected_a, "suffix={suffix}");
        assert_eq!(cm_b, expected_b, "suffix={suffix}");
    }
}

#[test]
fn compose_preserves_and_collects_legend_text_colors() {
    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let gold = Color::from_hex("#ddaa00").unwrap();
    let c1 = Color::from_rgba8(31, 119, 180, 255);
    let c2 = Color::from_rgba8(214, 39, 40, 255);

    let mut f1 = line_fig("Left", "Model", c1);
    f1.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        None,
        Some("T"),
    );
    let mut f2 = line_fig("Right", "Control", c2);
    f2.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);
    if let Some(GuideSpec::Legend {
        label_color,
        title_color,
        ..
    }) = f1.guides.last_mut()
    {
        *label_color = Some(pink);
        *title_color = Some(gold);
    }
    if let Some(GuideSpec::Legend { entries, .. }) = f2.guides.last_mut() {
        entries[0].text_color = Some(teal);
    }

    // Plain composition: legend guides are cloned with their colors.
    let comp = compose_h(&[&f1, &f2], None, &ComposeOptions::default()).unwrap();
    let legends: Vec<_> = comp
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend {
                entries,
                label_color,
                title_color,
                ..
            } => Some((entries.clone(), *label_color, *title_color)),
            _ => None,
        })
        .collect();
    assert_eq!(legends.len(), 2);
    assert_eq!(legends[0].1, Some(pink));
    assert_eq!(legends[0].2, Some(gold));
    assert_eq!(legends[1].0[0].text_color, Some(teal));

    // collect_legends: child legend label_color propagates onto collected entries.
    let opts = ComposeOptions::new().with_collect_legends(Side::Bottom);
    let comp = compose_h(&[&f1, &f2], None, &opts).unwrap();
    assert_eq!(comp.guides.len(), 1);
    match &comp.guides[0] {
        GuideSpec::Legend {
            entries,
            label_color,
            ..
        } => {
            assert_eq!(*label_color, None);
            let got: Vec<_> = entries
                .iter()
                .map(|e| (e.label.as_str(), e.text_color))
                .collect();
            assert_eq!(got, vec![("Model", Some(pink)), ("Control", Some(teal))]);
        }
        _ => panic!("expected collected legend"),
    }
}

#[test]
fn composed_child_legends_get_unique_ids() {
    let mut a = line_fig("A", "a", Color::BLACK);
    a.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    let mut b = line_fig("B", "b", Color::BLACK);
    b.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);
    // Both children carry legend id 1; the plate must remap them uniquely.
    let plate = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
    let ids: Vec<u64> = plate
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend { id, .. } => *id,
            _ => None,
        })
        .collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
}

#[test]
fn collected_auto_entries_get_remapped_sources_and_unique_ids() {
    let a = line_fig("A", "Left", Color::BLACK);
    let b = line_fig("B", "Right", Color::BLACK);
    let opts = ComposeOptions {
        collect_legends: Some(crate::spec::Side::Right),
        ..ComposeOptions::default()
    };
    let plate = compose_h(&[&a, &b], None, &opts).unwrap();
    let entries = plate
        .guides
        .iter()
        .find_map(|g| match g {
            GuideSpec::Legend { entries, .. } => Some(entries.clone()),
            _ => None,
        })
        .expect("collected legend");
    assert_eq!(entries.len(), 2);
    let ids: std::collections::HashSet<_> = entries.iter().map(|e| e.entry_id).collect();
    let sources: std::collections::HashSet<_> = entries.iter().map(|e| e.source.clone()).collect();
    assert_eq!(ids.len(), 2, "{entries:?}");
    assert_eq!(sources.len(), 2, "{entries:?}");
    assert!(entries.iter().all(|e| e.entry_id.is_some()));
    plate.validate().unwrap();
}

#[test]
fn child_legend_entry_ids_are_unique_across_the_plate() {
    use crate::spec::{GuideTarget, LegendLocation};
    let child = |labels: &[&str]| {
        let mut f = line_fig("T", "L", Color::BLACK);
        let entries = labels
            .iter()
            .enumerate()
            .map(|(i, l)| crate::LegendEntry {
                label: l.to_string(),
                color: Color::BLACK,
                kind: crate::LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                markerfacecolor: None,
                markeredgewidth: None,
                hatch: None,
                text_color: None,
                entry_id: Some(i as u64 + 1),
                source: None,
            })
            .collect();
        f.guides.clear();
        f.add_legend(
            GuideTarget::Axes(0),
            LegendLocation::UpperRight,
            Some(entries),
            None,
        );
        f
    };
    let a = child(&["Remove", "Keep"]);
    let b = child(&["Other"]);
    let plate = compose_h(&[&a, &b], None, &ComposeOptions::default()).unwrap();
    let per_legend: Vec<Vec<Option<u64>>> = plate
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend { entries, .. } => Some(entries.iter().map(|e| e.entry_id).collect()),
            _ => None,
        })
        .collect();
    assert_eq!(per_legend, vec![vec![Some(1), Some(2)], vec![Some(3)]]);
    plate.validate().unwrap();
}
