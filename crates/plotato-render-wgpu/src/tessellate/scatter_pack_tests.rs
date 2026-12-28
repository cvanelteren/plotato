use super::*;
use plotato_layout::Rect;
use plotato_style::MarkerShape;

/// Reference scalar scatter packer matching the pre-optimization `try_tessellate_scatter_instanced`.
fn pack_scatter_scalar_reference(
    m: &ScatterMark<'_>,
    resolved: &ScatterResolved,
    color_norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    shape_id: u32,
) -> Vec<MarkerInstance> {
    let mut out = Vec::new();
    let n = m.x.len().min(m.y.len());
    let default_area = resolved.default_area;
    let uniform_area = if m.sizes.is_empty() {
        Some(default_area)
    } else if m.sizes.len() == 1 {
        Some(m.sizes[0])
    } else {
        None
    };
    if let Some(a) = uniform_area
        && (!a.is_finite() || a <= 0.0)
    {
        return out;
    }
    let explicit_ec = m
        .edgecolor
        .map(|ec| color_to_arr(ec, m.alpha))
        .filter(|arr| arr[3] > 0.0);
    let ec_arr = explicit_ec
        .filter(|_| m.edgewidth.is_finite() && m.edgewidth > 0.0)
        .unwrap_or([0.0; 4]);
    let ew = if ec_arr[3] > 0.0 {
        m.edgewidth as f32
    } else {
        0.0
    };
    let stroke_only_ec = if m.marker.is_stroke_only() {
        explicit_ec
    } else {
        None
    };
    let uniform_fill = color_to_arr(m.color, m.alpha);
    let pb = mapper.plot_box;
    for i in 0..n {
        let Some((px, py)) = mapper.map_point(m.x[i], m.y[i]) else {
            continue;
        };
        let area = match uniform_area {
            Some(a) => a,
            None => m.sizes.get(i).copied().unwrap_or(default_area),
        };
        if !area.is_finite() || area <= 0.0 {
            continue;
        }
        let rad = 0.5 * area.sqrt();
        if px + rad + m.edgewidth < pb.x
            || px - rad - m.edgewidth > pb.right()
            || py + rad + m.edgewidth < pb.y
            || py - rad - m.edgewidth > pb.bottom()
        {
            continue;
        }
        let fill = if let Some(ec) = stroke_only_ec {
            ec
        } else if let (Some(cv), Some((cmap, lo, hi))) = (m.c_values, resolved.cmap.as_ref()) {
            let v = cv.get(i).copied().unwrap_or(f64::NAN);
            if !v.is_finite() {
                continue;
            }
            color_to_arr(cmap.sample(color_norm.normalize(v, *lo, *hi)), m.alpha)
        } else {
            uniform_fill
        };
        if fill[3] <= 0.0 && ec_arr[3] <= 0.0 {
            continue;
        }
        out.push(MarkerInstance {
            cx: px as f32,
            cy: py as f32,
            radius: rad as f32,
            shape_id,
            fill_color: fill,
            edge_color: ec_arr,
            edge_width: ew,
        });
    }
    out
}

fn assert_instances_bit_identical(actual: &[MarkerInstance], expected: &[MarkerInstance]) {
    assert_eq!(actual.len(), expected.len(), "instance count mismatch");
    let a_bytes: &[u8] = bytemuck::cast_slice(actual);
    let e_bytes: &[u8] = bytemuck::cast_slice(expected);
    if a_bytes != e_bytes {
        for (idx, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
            if bytemuck::bytes_of(a) != bytemuck::bytes_of(e) {
                panic!("instance {idx} differs:\n  actual:   {a:?}\n  expected: {e:?}");
            }
        }
    }
}

fn synth_data(n: usize) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut s = 0x517c_c1b7_2722_0a95_u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut c = Vec::with_capacity(n);
    for i in 0..n {
        if i % 997 == 13 {
            x.push(f64::NAN);
            y.push(0.5);
            c.push(0.5);
        } else if i % 997 == 29 {
            x.push(0.5);
            y.push(f64::INFINITY);
            c.push(0.5);
        } else if i % 997 == 41 {
            x.push(0.5);
            y.push(0.5);
            c.push(f64::NAN);
        } else {
            x.push(-0.2 + 1.4 * next());
            y.push(-0.2 + 1.4 * next());
            c.push(-0.1 + 1.2 * next());
        }
    }
    (x, y, c)
}

#[test]
fn fast_and_parallel_scatter_packing_is_bit_identical_to_scalar() {
    let cmap = Colormap::by_name("Viridis")
        .unwrap_or_else(|_| Colormap::from_stops("Viridis", &[Color::BLACK, Color::WHITE]));
    let semi_lut: Vec<[u8; 4]> = (0..256)
        .map(|i| {
            [
                i as u8,
                (255 - i) as u8,
                ((i * 3) & 255) as u8,
                (i / 2) as u8,
            ]
        })
        .collect();
    let semi_cmap = Colormap::from_rgba_lut("semi", semi_lut);
    let big_lut: Vec<[u8; 4]> = (0..300)
        .map(|i| [(i & 255) as u8, ((i * 2) & 255) as u8, 128, 255])
        .collect();
    let big_cmap = Colormap::from_rgba_lut("big", big_lut);

    let plot_box = Rect {
        x: 42.5,
        y: 18.25,
        width: 310.75,
        height: 220.5,
    };
    let lin = ScaleKind::Linear;
    let log10 = ScaleKind::Log { base: 10.0 };

    for n in [256usize, 16_384, 25_003] {
        let (x, y, c) = synth_data(n);
        let var_sizes: Vec<f64> = (0..n)
            .map(|i| {
                if i % 19 == 0 {
                    -1.0
                } else {
                    4.0 + (i % 25) as f64
                }
            })
            .collect();

        // 1. Dense colored linear scatter (specialized parallel & scalar fast path).
        let mapper_lin = DataMapper2D {
            plot_box,
            x_bounds: (0.0, 1.0),
            y_bounds: (0.0, 1.0),
            xscale: &lin,
            yscale: &lin,
            invert_x: false,
            invert_y: false,
        };
        let mark_c = ScatterMark {
            x: &x,
            y: &y,
            sizes: &[16.0],
            color: Color::rgb(0.2, 0.4, 0.7),
            c_values: Some(&c),
            colormap: Some("Viridis"),
            vmin: Some(0.0),
            vmax: Some(1.0),
            marker: MarkerShape::Circle,
            edgecolor: Some(Color::BLACK),
            edgewidth: 0.6,
            alpha: 0.75,
        };
        let resolved_c = ScatterResolved {
            cmap: Some((cmap.clone(), 0.0, 1.0)),
            default_area: 25.0,
        };
        let mut fast_out = Vec::new();
        pack_scatter_instances(
            &mut fast_out,
            &mark_c,
            &resolved_c,
            &ColorNorm::Linear,
            &mapper_lin,
            0,
        );
        let ref_out =
            pack_scatter_scalar_reference(&mark_c, &resolved_c, &ColorNorm::Linear, &mapper_lin, 0);
        assert_instances_bit_identical(&fast_out, &ref_out);

        // 2. Dense uniform-color linear scatter (specialized uniform path).
        let mark_u = ScatterMark {
            c_values: None,
            colormap: None,
            ..mark_c
        };
        let resolved_u = ScatterResolved {
            cmap: None,
            default_area: 25.0,
        };
        fast_out.clear();
        pack_scatter_instances(
            &mut fast_out,
            &mark_u,
            &resolved_u,
            &ColorNorm::Linear,
            &mapper_lin,
            0,
        );
        let ref_u =
            pack_scatter_scalar_reference(&mark_u, &resolved_u, &ColorNorm::Linear, &mapper_lin, 0);
        assert_instances_bit_identical(&fast_out, &ref_u);

        // 3. Inverted log axes + variable sizes + Log ColorNorm + semi-transparent LUT.
        let x_pos: Vec<f64> = x.iter().map(|&v| v.abs() + 0.01).collect();
        let y_pos: Vec<f64> = y.iter().map(|&v| v.abs() + 0.01).collect();
        let c_pos: Vec<f64> = c
            .iter()
            .map(|&v| if v.is_finite() { v + 0.2 } else { v })
            .collect();
        let mapper_log = DataMapper2D {
            plot_box,
            x_bounds: (0.01, 2.0),
            y_bounds: (0.01, 2.0),
            xscale: &log10,
            yscale: &log10,
            invert_x: true,
            invert_y: true,
        };
        let mark_var = ScatterMark {
            x: &x_pos,
            y: &y_pos,
            sizes: &var_sizes,
            c_values: Some(&c_pos),
            marker: MarkerShape::Diamond,
            ..mark_c
        };
        let resolved_semi = ScatterResolved {
            cmap: Some((semi_cmap.clone(), 0.05, 1.5)),
            default_area: 25.0,
        };
        fast_out.clear();
        pack_scatter_instances(
            &mut fast_out,
            &mark_var,
            &resolved_semi,
            &ColorNorm::Log,
            &mapper_log,
            2,
        );
        let ref_log = pack_scatter_scalar_reference(
            &mark_var,
            &resolved_semi,
            &ColorNorm::Log,
            &mapper_log,
            2,
        );
        assert_instances_bit_identical(&fast_out, &ref_log);

        // 4. Non-256 heap LUT + TwoSlope norm + stroke-only marker.
        let resolved_big = ScatterResolved {
            cmap: Some((big_cmap.clone(), 0.0, 1.0)),
            default_area: 16.0,
        };
        let norm_two = ColorNorm::TwoSlope { vcenter: 0.35 };
        fast_out.clear();
        pack_scatter_instances(
            &mut fast_out,
            &mark_c,
            &resolved_big,
            &norm_two,
            &mapper_lin,
            0,
        );
        let ref_two =
            pack_scatter_scalar_reference(&mark_c, &resolved_big, &norm_two, &mapper_lin, 0);
        assert_instances_bit_identical(&fast_out, &ref_two);

        let mark_plus = ScatterMark {
            marker: MarkerShape::Plus,
            ..mark_c
        };
        fast_out.clear();
        pack_scatter_instances(
            &mut fast_out,
            &mark_plus,
            &resolved_c,
            &ColorNorm::Linear,
            &mapper_lin,
            5,
        );
        let ref_plus = pack_scatter_scalar_reference(
            &mark_plus,
            &resolved_c,
            &ColorNorm::Linear,
            &mapper_lin,
            5,
        );
        assert_instances_bit_identical(&fast_out, &ref_plus);
    }
}

#[test]
fn parallel_scatter_preserves_prefix_and_handles_edge_cases() {
    let n = 20_000usize;
    let x = vec![0.5; n];
    let y = vec![0.5; n];
    let c = vec![0.25; n];
    let plot_box = Rect {
        x: 10.0,
        y: 10.0,
        width: 100.0,
        height: 100.0,
    };
    let lin = ScaleKind::Linear;
    let mapper_all_in = DataMapper2D {
        plot_box,
        x_bounds: (0.0, 1.0),
        y_bounds: (0.0, 1.0),
        xscale: &lin,
        yscale: &lin,
        invert_x: false,
        invert_y: false,
    };
    let cmap = Colormap::from_stops("Test", &[Color::BLACK, Color::WHITE]);
    let mark = ScatterMark {
        x: &x,
        y: &y,
        sizes: &[9.0],
        color: Color::rgb(0.1, 0.2, 0.3),
        c_values: Some(&c),
        colormap: Some("Test"),
        vmin: Some(0.0),
        vmax: Some(1.0),
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.0,
        alpha: 1.0,
    };
    let resolved = ScatterResolved {
        cmap: Some((cmap, 0.0, 1.0)),
        default_area: 9.0,
    };

    // Non-empty prefix must remain untouched when parallel packing appends.
    let sentinel = MarkerInstance {
        cx: -99.0,
        cy: -42.0,
        radius: 3.5,
        shape_id: 7,
        fill_color: [0.25, 0.5, 0.75, 1.0],
        edge_color: [0.0; 4],
        edge_width: 0.0,
    };
    let mut out = vec![sentinel];
    pack_scatter_instances(
        &mut out,
        &mark,
        &resolved,
        &ColorNorm::Linear,
        &mapper_all_in,
        0,
    );
    let expected =
        pack_scatter_scalar_reference(&mark, &resolved, &ColorNorm::Linear, &mapper_all_in, 0);
    assert_eq!(out.len(), 1 + n);
    assert_eq!(bytemuck::bytes_of(&out[0]), bytemuck::bytes_of(&sentinel));
    assert_instances_bit_identical(&out[1..], &expected);

    // All points culled out-of-bounds.
    let x_out = vec![10.0; n];
    let mark_culled = ScatterMark { x: &x_out, ..mark };
    out.clear();
    pack_scatter_instances(
        &mut out,
        &mark_culled,
        &resolved,
        &ColorNorm::Linear,
        &mapper_all_in,
        0,
    );
    assert!(out.is_empty());

    // Degenerate bounds + empty LUT.
    let mapper_degen = DataMapper2D {
        x_bounds: (5.0, 5.0),
        y_bounds: (5.0, 5.0),
        ..mapper_all_in
    };
    let empty_cmap = Colormap::from_rgba_lut("empty", Vec::new());
    let resolved_empty = ScatterResolved {
        cmap: Some((empty_cmap, 1.0, 1.0)),
        default_area: 9.0,
    };
    out.clear();
    pack_scatter_instances(
        &mut out,
        &mark,
        &resolved_empty,
        &ColorNorm::Linear,
        &mapper_degen,
        0,
    );
    let ref_degen =
        pack_scatter_scalar_reference(&mark, &resolved_empty, &ColorNorm::Linear, &mapper_degen, 0);
    assert_instances_bit_identical(&out, &ref_degen);
}
