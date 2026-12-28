//! Multi-backend deterministic render hash probe for Plotato.
//!
//! Renders figures spanning ErrorBar, BoxPlot, Tier 1 Cartesian series & patches,
//! DisplayList, 3D axes, Polar, Geo/Orthographic, Guides, and Tier 2 Cartesian
//! series across SVG, PDF, Typst, CPU (96 & 300 DPI), and WGPU GPU (150 DPI).
//!
//! Usage:
//!   cargo run -p plotato --example backend_hash_probe -- [--filter <substring>] [--list]

use plotato::{AxesHandle, subplots};
use plotato_core::{
    AxesProjection, BarbFlip, BoxGroupData, Camera3D, ColorNorm, ColorbarExtend, ColorbarInset,
    ColorbarInsetLoc, CoordSpace, DisplayListBuilder, DisplayRect, FigureSpec, FillStyle,
    GeoProjection, GuideSpec, GuideTarget, Interpolation, LegendLocation, LineJoin, PatchSpec as P,
    ScaleKind, SeriesSpec as S, Side, StepMode, StrokeStyle, TextStyle, ViolinGroupData,
    ViolinSide,
};
use plotato_style::{Color, HatchPattern, LineCap, LineStyle, MarkerShape, TextAlign, TextVAlign};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

struct Case(String, FigureSpec);
struct Rng(u64);

impl Rng {
    fn f64(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn fnv1a_64(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325_u64, |a, &x| {
        (a ^ u64::from(x)).wrapping_mul(0x0100_0000_01b3)
    })
}

fn pal() -> [Color; 4] {
    ["#2b5b84", "#c85a32", "#2a7b76", "#d4a03c"].map(|s| Color::from_hex(s).unwrap())
}

fn log10() -> ScaleKind {
    ScaleKind::Log { base: 10.0 }
}

fn add(cases: &mut Vec<Case>, name: impl Into<String>, build: impl FnOnce(&mut AxesHandle<'_>)) {
    let mut fig = subplots(1, 1);
    fig.size_in(3.3, 2.7).dpi(100.0);
    build(&mut fig.axes(0));
    cases.push(Case(name.into(), fig.spec().clone()));
}

fn set_log(ax: &mut AxesHandle<'_>, on: bool, horiz: bool, hi: f64) {
    if on && horiz {
        ax.xscale(log10()).xlim(1.0, hi);
    } else if on {
        ax.yscale(log10()).ylim(1.0, hi);
    }
}

fn push_errorbar_and_boxplot(cases: &mut Vec<Case>, rng: &mut Rng) {
    use HatchPattern as H;
    use MarkerShape as M;
    let [b, c2, _, _] = pal();
    let c1 = b.with_alpha(0.9);
    let alphas = [1.0_f32, 0.5, 0.8];
    let hatches = [H::None, H::Slash, H::Dots, H::Cross];
    let markers = [M::Circle, M::None, M::Square, M::Plus];
    for idx in 0..48_u32 {
        let (alpha, hatch) = (alphas[(idx % 3) as usize], hatches[(idx % 4) as usize]);
        let name = format!(
            "{}_{:02}",
            if idx < 24 { "errorbar" } else { "boxplot" },
            idx % 24
        );
        add(cases, name, |ax| {
            let cfg = &mut ax.spec_mut().config;
            (cfg.invert_x, cfg.invert_y) = (idx % 3 == 2, idx % 7 == 3);
            if idx % 5 == 4 && idx % 4 < 2 {
                cfg.yscale = log10();
            }
            if idx < 24 {
                let mut x: Vec<f64> = (0..12).map(|i| i as f64 + rng.f64() * 0.4 + 0.5).collect();
                let mut y: Vec<f64> = (0..12).map(|_| 1.0 + rng.f64() * 9.0).collect();
                if idx % 6 == 1 {
                    (y[4], x[7]) = (f64::NAN, f64::INFINITY);
                }
                let mut e = |k: f64| -> Vec<f64> {
                    (0..12)
                        .map(|i| if i == 3 { -1.0 } else { k * rng.f64() })
                        .collect()
                };
                let xerr = (idx % 3 != 0).then(|| e(0.4));
                let yerr = (idx % 4 != 1).then(|| e(0.9));
                let xerr_low = (idx % 5 == 2).then(|| e(0.3));
                let yerr_low = (idx % 4 == 2).then(|| e(0.5));
                ax.add_series(S::ErrorBar {
                    x,
                    y,
                    xerr,
                    yerr,
                    xerr_low,
                    yerr_low,
                    color: c1,
                    ecolor: (idx % 2 == 0).then_some(c2),
                    linewidth: if idx % 6 == 5 { 0.0 } else { 1.45 },
                    elinewidth: (idx % 4 == 3).then_some(2.2),
                    capsize: if idx % 8 == 7 { 0.0 } else { 2.5 },
                    capthick: (idx % 5 == 1).then_some(1.7),
                    marker: markers[(idx % 4) as usize],
                    markersize: 5.0,
                    alpha,
                    label: Some("e".into()),
                    zorder: 2,
                });
            } else {
                let groups = (0..4)
                    .map(|g| BoxGroupData {
                        label: None,
                        values: (0..40)
                            .map(|i| match (i, g) {
                                (0, _) => 30.0 + g as f64,
                                (1, 2) => f64::NAN,
                                _ => 2.0 + rng.f64() * 6.0 + rng.f64() * 3.0,
                            })
                            .collect(),
                    })
                    .collect();
                ax.add_series(S::BoxPlot {
                    groups,
                    positions: vec![1.0, 2.0, 3.5],
                    width: 0.7,
                    horizontal: idx % 2 == 1,
                    show_fliers: idx % 5 != 0,
                    show_means: idx % 3 != 1,
                    color: c1,
                    edgecolor: c2,
                    alpha,
                    label: None,
                    hatch,
                    zorder: 2,
                });
            }
        });
    }
}

fn push_tier1_series(cases: &mut Vec<Case>, rng: &mut Rng) {
    use HatchPattern as H;
    use ViolinSide as V;
    let [_, rust, _, _] = pal();
    for (name, hz, side, li) in [
        ("violin_vert_both", false, V::Both, false),
        ("violin_horiz_low", true, V::Low, false),
        ("violin_log_inv_high", false, V::High, true),
    ] {
        let g: Vec<_> = (0..3)
            .map(|k| ViolinGroupData {
                label: Some(format!("G{k}")),
                values: (0..32)
                    .map(|i| 2.0 + k as f64 * 1.5 + rng.f64() * 4.0 + (i as f64 * 0.25).sin())
                    .collect(),
            })
            .collect();
        add(cases, name, |ax| {
            if li {
                ax.yscale(log10()).invert_x();
            }
            ax.violin_with_side(g, side, None);
            if let S::ViolinPlot { horizontal, .. } = &mut ax.spec_mut().series[0] {
                *horizontal = hz;
            }
        });
    }
    let x: Vec<f64> = (0..12).map(|i| i as f64 * 0.5 + 0.5).collect();
    let y1_b: Vec<f64> = x.iter().map(|&t| 3.0 + (t * 0.9).sin() * 1.5).collect();
    let y2: Vec<f64> = x.iter().map(|&t| 1.2 + (t * 0.6).cos() * 0.4).collect();
    for (name, nan, log_y, ht) in [
        ("fill_lin_hatch", false, false, H::Slash),
        ("fill_nan_edge", true, false, H::None),
        ("fill_log_inv", false, true, H::Dots),
    ] {
        let mut y1 = y1_b.clone();
        if nan {
            y1[5] = f64::NAN;
        }
        add(cases, name, |ax| {
            if log_y {
                ax.yscale(log10()).invert_x();
            }
            ax.fill_between(&x, &y1, &y2, None);
            if let S::FillBetween {
                edgecolor, hatch, ..
            } = &mut ax.spec_mut().series[0]
            {
                (*edgecolor, *hatch) = (Some(rust), ht);
            }
            if let S::FillBetween { edgewidth, .. } = &mut ax.spec_mut().series[0] {
                *edgewidth = 1.0;
            }
        });
    }
    for (name, hz, lg, inv, st, ht) in [
        ("bar_lin_vert", false, false, false, false, H::None),
        ("bar_lin_horiz_stk", true, false, false, true, H::Slash),
        ("bar_log_vert", false, true, false, false, H::None),
        ("bar_log_horiz", true, true, false, false, H::None),
        ("bar_log_inv_hatch", false, true, true, false, H::Cross),
    ] {
        add(cases, name, |ax| {
            set_log(ax, lg, hz, 2000.0);
            ax.spec_mut().config.invert_y = inv;
            let h = [[2.5, 4.8, 3.2], [10.0, 100.0, 1000.0]][usize::from(lg)];
            if hz {
                ax.barh([0.0, 1.0, 2.0], h, None);
            } else {
                ax.bar_with_width([0.0, 1.0, 2.0], h, 0.6, None);
            }
            if let S::Bar { bottoms, hatch, .. } = &mut ax.spec_mut().series[0] {
                (*bottoms, *hatch) = (st.then(|| vec![1.0, 2.0, 1.5]), ht);
            }
        });
    }
    let mut hv = Vec::with_capacity(180);
    for &(c, n) in &[(0.5, 4usize), (1.5, 18), (2.5, 52), (3.5, 106)] {
        hv.extend((0..n).map(|_| c + (rng.f64() - 0.5) * 0.6));
    }
    for (name, hz, d, cu, lg, ht) in [
        ("hist_lin_vert", false, false, false, false, H::None),
        ("hist_lin_hz_dens", true, true, false, false, H::None),
        ("hist_cum_hatch", false, false, true, false, H::BackSlash),
        ("hist_log_vert", false, false, false, true, H::None),
        ("hist_log_horiz", true, false, false, true, H::Dots),
    ] {
        add(cases, name, |ax| {
            set_log(ax, lg, hz, 200.0);
            ax.histogram(&hv, 4, None);
            if let S::Histogram {
                range,
                density,
                cumulative,
                horizontal,
                hatch,
                ..
            } = &mut ax.spec_mut().series[0]
            {
                (*range, *density, *cumulative, *horizontal, *hatch) =
                    (Some((0.0, 4.0)), d, cu, hz, ht);
            }
        });
    }
    for (name, col) in [("barbs_basic", false), ("barbs_colored_inv", true)] {
        add(cases, name, |ax| {
            ax.xlim(-0.5, 3.5).ylim(-0.5, 2.5);
            ax.spec_mut().config.invert_x = col;
            let bx = [0.5, 1.5, 2.5, 0.5, 1.5, 2.5];
            let by = [0.5, 0.5, 0.5, 1.5, 1.5, 1.5];
            let bu = [5.0, 15.0, 25.0, -10.0, 35.0, 50.0];
            let bv = [10.0, 5.0, -15.0, 20.0, 25.0, -10.0];
            ax.barbs(bx, by, bu, bv);
            if col
                && let S::Barbs {
                    flip_barb,
                    c_values,
                    colormap,
                    vmin,
                    vmax,
                    ..
                } = &mut ax.spec_mut().series[0]
            {
                *flip_barb = Some(BarbFlip::Uniform(true));
                *c_values = Some(vec![11.0, 16.0, 29.0, 22.0, 43.0, 51.0]);
                (*colormap, *vmin, *vmax) = (Some("Viridis".into()), Some(5.0), Some(55.0));
            }
        });
    }
    let hx: Vec<f64> = (0..120).map(|_| rng.f64() * 4.0).collect();
    let hy: Vec<f64> = (0..120).map(|_| rng.f64() * 4.0).collect();
    for (name, norm, inv) in [
        ("hexbin_linear", ColorNorm::Linear, false),
        ("hexbin_log_inv", ColorNorm::Log, true),
    ] {
        add(cases, name, |ax| {
            ax.spec_mut().config.invert_y = inv;
            ax.add_series(S::HexBin {
                x: hx.clone(),
                y: hy.clone(),
                gridsize: 7,
                colormap: "Fire".into(),
                vmin: None,
                vmax: None,
                norm,
                alpha: 0.9,
                label: None,
                zorder: 2,
            });
        });
    }
}

fn push_tier1_patches(cases: &mut Vec<Case>) {
    use HatchPattern as H;
    let ([b, r, t, g], blk) = (pal(), Color::BLACK);
    for (name, ix, iy, lg) in [
        ("patch_all_linear", false, false, false),
        ("patch_all_inverted", true, true, false),
        ("patch_all_log_inv", true, false, true),
    ] {
        add(cases, name, |ax| {
            ax.xlim(0.0, 10.0)
                .ylim(if lg { 1.0 } else { 0.0 }, if lg { 1000.0 } else { 10.0 });
            let cfg = &mut ax.spec_mut().config;
            (cfg.invert_x, cfg.invert_y) = (ix, iy);
            if lg {
                cfg.yscale = log10();
            }
            let y = if lg {
                [50.0, 10.0, 100.0, 3.0, 20.0, 30.0]
            } else {
                [3.0, 6.0, 8.5, 1.2, 2.5, 3.5]
            };
            let py = if lg {
                [20.0, 400.0, 150.0, 60.0]
            } else {
                [6.0, 9.0, 7.2, 5.5]
            };
            ax.axhline(y[0], Some("#2b5b84"), 1.2)
                .axvline(6.5, Some("#c85a32"), 1.3);
            if let P::HLine { linestyle, .. } = &mut ax.spec_mut().patches[0] {
                *linestyle = [LineStyle::Dashed, LineStyle::Dotted][usize::from(lg)];
            }
            let pts = vec![[2.0, py[0]], [5.5, py[1]], [8.0, py[2]], [6.2, py[3]]];
            ax.spec_mut().patches.extend([
                P::HSpan {
                    ymin: y[1],
                    ymax: y[2],
                    xmin_frac: 0.0,
                    xmax_frac: 1.0,
                    color: t,
                    alpha: 0.25,
                    edgecolor: Some(t),
                    label: None,
                    hatch: H::Slash,
                    linewidth: Some(0.8),
                    zorder: Some(1),
                },
                P::VSpan {
                    xmin: 1.5,
                    xmax: 3.5,
                    ymin_frac: 0.1,
                    ymax_frac: 0.9,
                    color: g,
                    alpha: 0.3,
                    edgecolor: Some(blk),
                    label: None,
                    hatch: H::Dots,
                    linewidth: Some(0.6),
                    zorder: Some(1),
                },
                P::Rect {
                    x: 1.0,
                    y: y[3],
                    width: 3.0,
                    height: y[4],
                    facecolor: b,
                    edgecolor: Some(blk),
                    edgewidth: 0.9,
                    alpha: 0.7,
                    hatch: H::Slash,
                    zorder: Some(2),
                },
                P::Circle {
                    cx: 7.0,
                    cy: y[5],
                    radius: 1.5,
                    facecolor: t,
                    edgecolor: Some(r),
                    edgewidth: 1.1,
                    alpha: 0.7,
                    hatch: H::Dots,
                    zorder: Some(3),
                },
                P::Polygon {
                    points: pts,
                    facecolor: g,
                    edgecolor: Some(blk),
                    edgewidth: 1.0,
                    alpha: 0.75,
                    hatch: H::Cross,
                    zorder: Some(2),
                    exclude_from_bounds: false,
                },
            ]);
        });
    }
}

fn push_display_list(cases: &mut Vec<Case>) {
    let ([b, r, t, g], blk) = (pal(), Color::BLACK);
    let (st, dr) = (StrokeStyle::solid, DisplayRect::new);
    let fl = |c, a| Some(FillStyle::solid(c).with_alpha(a));
    let mut dl = DisplayListBuilder::new();
    dl.bounds_override([0.0, 10.0], [0.0, 10.0]);
    dl.group(Some("bg"), Some(-1), true, |gr| {
        let off = CoordSpace::PointsOffsetFromData { x: 5.0, y: 5.0 };
        let tri = vec![[-10.0, -8.0], [0.0, 12.0], [10.0, -8.0]];
        let bg_r = dr(0.05, 0.05, 0.9, 0.9);
        gr.rect_in(
            CoordSpace::AxesFraction,
            bg_r,
            fl(g, 0.18),
            Some(st(t, 0.7)),
        )
        .polyline_in(off, tri, st(t, 1.2), true);
    });
    dl.group(Some("fg"), Some(5), true, |gr| {
        let ds = st(r, 1.6)
            .with_dashes(vec![4.0, 2.0])
            .with_cap(LineCap::Round)
            .with_join(LineJoin::Round);
        let hf = Some(
            FillStyle::solid(b)
                .with_alpha(0.55)
                .with_hatch(HatchPattern::Slash),
        );
        let pl = vec![[0.5, 2.0], [3.5, 6.5], [6.5, 3.0], [9.0, 7.5]];
        gr.push_clip(dr(1.0, 1.0, 7.0, 7.0))
            .rect(0.5, 0.5, 8.0, 4.0, hf, Some(st(blk, 0.9)))
            .polyline(pl, ds)
            .pop_clip();
    });
    let rgba: Vec<u8> = (0..16_u8)
        .flat_map(|i| [40 + (i % 4) * 60, 60 + (i / 4) * 50, 200, 220])
        .collect();
    let ts = TextStyle::new(9.0, blk).with_bold(true).with_rotation(15.0);
    let outer = vec![[1.0, 1.0], [5.0, 1.0], [5.0, 5.0], [1.0, 5.0]];
    let hole = vec![vec![[2.2, 2.2], [2.2, 3.8], [3.8, 3.8], [3.8, 2.2]]];
    let (rb, wf, ws) = (dr(6.0, 1.0, 3.0, 3.0), fl(r, 0.65), Some(st(blk, 0.7)));
    dl.raster_in(
        CoordSpace::Data,
        rb,
        4,
        4,
        rgba,
        0.9,
        Interpolation::Nearest,
    )
    .polygon_with_holes(outer, hole, fl(t, 0.75), Some(st(blk, 0.8)))
    .circle(7.5, 7.2, 1.4, fl(g, 0.7), Some(st(r, 1.0)))
    .arc(7.5, 7.2, 1.8, 20.0, 210.0, st(b, 1.5))
    .annular_wedge(3.0, 7.5, 1.6, 0.7, 0.0, 240.0, wf, ws)
    .text(5.0, 5.5, "DL Text", ts);
    let built = dl.build();
    add(cases, "dl_groups_clips_shapes_raster", |ax| {
        ax.spec_mut().add_display_list(built, None, None);
    });
}

fn push_3d_polar_geo_guides(cases: &mut Vec<Case>) {
    let [b, r, t, g] = pal();
    let xs: Vec<f64> = (0..6).map(|i| -1.0 + 2.0 * i as f64 / 5.0).collect();
    let zs: Vec<f64> = xs
        .iter()
        .flat_map(|&y| xs.iter().map(move |&x| (x * x + y * y).cos()))
        .collect();
    for (name, ix, iy, lz, kind) in [
        ("axes3d_linear_surface", false, false, false, 0u8),
        ("axes3d_log_scatter", false, false, true, 1),
        ("axes3d_invert_x_surface", true, false, false, 0),
        ("axes3d_invert_y_mesh", false, true, false, 2),
    ] {
        add(cases, name, |ax| {
            ax.projection_3d(Camera3D::default());
            let cfg = &mut ax.spec_mut().config;
            (cfg.invert_x, cfg.invert_y) = (ix, iy);
            if lz {
                cfg.zscale = log10();
            }
            match kind {
                0 => {
                    let (lx, ly, lz) = ([-1.0, 0.0, 1.0], [-1.0, 0.5, 1.0], [0.2, 1.0, 0.1]);
                    ax.surface3d(&xs, &xs, &zs, 6, 6, "Viridis")
                        .plot3d(lx, ly, lz, None);
                }
                1 => {
                    let (sx, sy) = ([0.0, 1.0, 2.0, 3.0], [1.0, 2.5, 1.5, 3.5]);
                    ax.scatter3d(sx, sy, [1.0, 10.0, 100.0, 1000.0], None)
                        .plot3d([0.0, 1.5, 3.0], [1.0, 2.0, 3.5], [1.0, 50.0, 1000.0], None);
                }
                _ => {
                    let v = [[0., 0., 0.], [1., 0., 0.], [0.5, 1., 0.], [0.5, 0.5, 1.]].into();
                    let i = [[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]].into();
                    ax.add_series(S::Mesh3D {
                        vertices: v,
                        indices: i,
                        vertex_colors: Some(vec![b, r, t, g]),
                        face_color: b,
                        alpha: 0.85,
                        label: None,
                    });
                    ax.scatter3d([0.2, 0.8, 0.5], [0.2, 0.3, 0.85], [0.4, 0.6, 0.9], None);
                }
            }
        });
    }
    add(cases, "polar_rose_bars_fill", |ax| {
        let th: Vec<f64> = (0..=48).map(|i| TAU * i as f64 / 48.0).collect();
        let rv: Vec<f64> = th.iter().map(|&v| 1.0 + 0.45 * (3.0 * v).cos()).collect();
        ax.spec_mut().projection = AxesProjection::Polar;
        ax.fill_between(&th, &rv, vec![0.2; 49], None)
            .plot(&th, &rv, None)
            .bar_with_width([0.4, 2.0, 4.1], [0.7, 1.1, 0.85], 0.35, None)
            .scatter([0.0, FRAC_PI_2, PI], [1.4, 1.0, 0.6], None);
    });
    let ortho = GeoProjection::Orthographic {
        center_lon: -20.0,
        center_lat: 35.0,
    };
    for (name, proj, line) in [
        ("geo_robinson_routes", GeoProjection::Robinson, true),
        ("geo_orthographic_horizon", ortho, false),
    ] {
        add(cases, name, |ax| {
            ax.geo(proj);
            if line {
                ax.plot([-74.0, -0.1, 139.7], [40.7, 51.5, 35.7], None);
            } else {
                ax.scatter([-74.0, -0.1, 12.5], [40.7, 51.5, 41.9], None);
            }
        });
    }
    let grid: Vec<f64> = (0..16).map(|i| i as f64).collect();
    add(cases, "guides_colorbar_inset_legend", |ax| {
        ax.heatmap(&grid, 4, 4, "Viridis")
            .plot([0.5, 2.0, 3.5], [1.0, 3.0, 2.2], Some("Trace"))
            .plot([0.5, 2.0, 3.5], [3.2, 1.4, 2.8], Some("Ref"))
            .colorbar(Side::Right, "Viridis", 0.0, 15.0, Some("Intensity ($I$)"))
            .colorbar(Side::Bottom, "Fire", 0.0, 10.0, Some("Scale"))
            .legend(LegendLocation::UpperLeft);
    });
    let gs = &mut cases.last_mut().unwrap().1;
    if let GuideSpec::Colorbar { extend, .. } = &mut gs.guides[0] {
        *extend = ColorbarExtend::Both;
    }
    if let GuideSpec::Colorbar { inset, .. } = &mut gs.guides[1] {
        *inset = Some(ColorbarInset {
            loc: ColorbarInsetLoc::LowerRight,
            length_frac: Some(0.4),
            frameon: true,
            framealpha: 0.85,
        });
    }
    gs.add_legend(GuideTarget::Figure, LegendLocation::OuterTop, None, None);
}

fn push_tier2_cartesian(cases: &mut Vec<Case>) {
    let [b, r, t, g] = pal();
    add(cases, "tier2_line_and_scatter", |ax| {
        let lx = [0.0, 1.0, 2.0, f64::NAN, 3.0, 4.0];
        let ly = [1.0, 2.6, 1.9, f64::NAN, 3.1, 2.4];
        ax.step(lx, ly, StepMode::Post, None).scatter(
            [0.5, 1.2, 2.1, 2.9, 3.7],
            [1.1, 2.4, 1.8, 3.2, 2.6],
            None,
        );
        if let S::Line {
            linestyle,
            dash_pattern,
            dash_offset,
            capstyle,
            marker,
            markersize,
            markerfacecolor,
            ..
        } = &mut ax.spec_mut().series[0]
        {
            (*linestyle, *dash_offset, *capstyle) =
                (LineStyle::Dashed, Some(1.0), Some(LineCap::Round));
            *dash_pattern = Some(vec![5.0, 2.0, 1.5, 2.0]);
            (*marker, *markersize, *markerfacecolor) = (MarkerShape::TriangleUp, 5.0, Some(g));
        }
        if let S::Scatter {
            sizes,
            c_values,
            colormap,
            vmin,
            vmax,
            ..
        } = &mut ax.spec_mut().series[1]
        {
            *sizes = vec![18.0, 32.0, 48.0, 24.0, 56.0];
            *c_values = Some(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
            (*colormap, *vmin, *vmax) = (Some("Viridis".into()), Some(0.0), Some(1.0));
        }
    });
    add(cases, "tier2_contour_filled_lines", |ax| {
        let xs = [0.0_f64, 1.0, 2.0, 3.0, 4.0];
        let mut zs = Vec::with_capacity(25);
        for y in xs {
            zs.extend(xs.iter().map(|&x| (x - 2.0).powi(2) + (y - 2.0).powi(2)));
        }
        ax.contourf(
            xs,
            xs,
            &zs,
            5,
            5,
            [0.5, 2.0, 4.0, 6.0],
            "Ice",
            ColorbarExtend::Both,
        )
        .contour(xs, xs, &zs, 5, 5, [1.0, 3.0, 5.0], "Greys");
    });
    add(cases, "tier2_tricontour", |ax| {
        let tx = vec![0.0, 2.0, 4.0, 1.0, 3.0, 0.0, 2.0, 4.0];
        let ty = vec![0.0, 0.0, 0.0, 2.0, 2.0, 4.0, 4.0, 4.0];
        let tz = vec![0.0, 1.5, 0.5, 3.0, 2.5, 1.0, 4.0, 1.2];
        for (filled, levels, cmap, z) in [
            (true, vec![0.5, 1.5, 2.5, 3.5], "Plasma", 1),
            (false, vec![1.0, 2.0, 3.0], "Greys", 2),
        ] {
            ax.add_series(S::TriContour {
                x: tx.clone(),
                y: ty.clone(),
                z: tz.clone(),
                triangles: None,
                levels,
                filled,
                colormap: cmap.into(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 0.8,
                alpha: if filled { 0.85 } else { 1.0 },
                label: None,
                zorder: z,
            });
        }
    });
    add(cases, "tier2_pie_exploded", |ax| {
        ax.add_series(S::Pie {
            values: vec![35.0, 25.0, 22.0, 18.0],
            labels: vec!["A".into(), "B".into(), "C".into(), "D".into()],
            colors: vec![b, r, t, g],
            explode: vec![0.0, 0.12, 0.0, 0.0],
            start_angle_deg: 30.0,
            show_pct: true,
            alpha: 0.9,
            zorder: 2,
        });
    });
    add(cases, "tier2_patch_arrow", |ax| {
        ax.xlim(0.0, 10.0)
            .ylim(0.0, 10.0)
            .annotate("Peak", (7.5, 7.0), (2.0, 2.5))
            .annotate("", (3.0, 8.0), (8.0, 3.0));
        if let P::Arrow {
            text,
            clip_text,
            clip_ha,
            clip_va,
            clip_bold,
            color,
            ..
        } = &mut ax.spec_mut().patches[1]
        {
            (*text, *clip_text, *clip_bold, *color) = (None, Some("Clip".into()), true, b);
            (*clip_ha, *clip_va) = (Some(TextAlign::Center), Some(TextVAlign::Center));
        }
    });
}

fn hash_gpu_150(spec: &FigureSpec, gpu_enabled: &mut bool) -> String {
    #[cfg(feature = "wgpu")]
    {
        if !*gpu_enabled {
            return "SKIP_NO_GPU".into();
        }
        match plotato_render_wgpu::render_rgba(spec, 150.0) {
            Ok(img) => format!("{:016x}", fnv1a_64(&img.pixels)),
            Err(err) if plotato_render_wgpu::is_gpu_unavailable_error(&err) => {
                *gpu_enabled = false;
                "SKIP_NO_GPU".into()
            }
            Err(err) => panic!("gpu150 render failed: {err}"),
        }
    }
    #[cfg(not(feature = "wgpu"))]
    {
        let _ = (spec, gpu_enabled);
        "SKIP_NO_GPU".into()
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (mut filter, mut list_only) = (None, false);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--filter" => filter = Some(args.next().unwrap_or_else(|| std::process::exit(2))),
            "--list" => list_only = true,
            "-h" | "--help" => {
                return eprintln!("Usage: backend_hash_probe [--filter <pat>] [--list]");
            }
            other => {
                eprintln!("error: unknown argument: {other}");
                std::process::exit(2);
            }
        }
    }
    let (mut rng, mut cases) = (Rng(0x9E37_79B9_7F4A_7C15), Vec::with_capacity(96));
    push_errorbar_and_boxplot(&mut cases, &mut rng);
    push_tier1_series(&mut cases, &mut rng);
    push_tier1_patches(&mut cases);
    push_display_list(&mut cases);
    push_3d_polar_geo_guides(&mut cases);
    push_tier2_cartesian(&mut cases);
    let selected: Vec<&Case> = cases
        .iter()
        .filter(|c| filter.as_deref().is_none_or(|f| c.0.contains(f)))
        .collect();
    if list_only {
        selected.iter().for_each(|c| println!("{}", c.0));
        return eprintln!("listed {} cases", selected.len());
    }
    let mut gpu_enabled = cfg!(feature = "wgpu");
    for Case(name, spec) in &selected {
        let svg = fnv1a_64(plotato_export_svg::render_svg(spec).unwrap().as_bytes());
        let pdf = fnv1a_64(&plotato_export_pdf::render_pdf(spec).unwrap());
        let typst = fnv1a_64(plotato_export_typst::render_typst(spec).unwrap().as_bytes());
        let cpu = |d| {
            fnv1a_64(
                &plotato_render_wgpu::render_rgba_cpu(spec, d)
                    .unwrap()
                    .pixels,
            )
        };
        let (c96, c300, g150) = (cpu(96.0), cpu(300.0), hash_gpu_150(spec, &mut gpu_enabled));
        println!(
            "{name} svg={svg:016x} pdf={pdf:016x} typst={typst:016x} cpu96={c96:016x} cpu300={c300:016x} gpu150={g150}"
        );
    }
    eprintln!("hashed {} cases", selected.len());
}
