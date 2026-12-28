use super::*;

#[test]
#[ignore]
fn bench_wave2_cpu_direct_and_png_encode() {
    let dpi = 150.0;
    let runs = 7usize;

    let median = |mut v: Vec<f64>| -> f64 {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };

    // 1. Publication figure CPU PNG (150 DPI): SVG fallback vs cpu_direct
    let fig_pub = make_publication_benchmark_figure();
    let layout_pub = solve_layout(&fig_pub).unwrap();
    assert!(crate::cpu_direct::can_render_direct_cpu(
        &fig_pub,
        &layout_pub
    ));

    // Warmup
    let direct_img = crate::cpu_direct::render_rgba_cpu_direct(&fig_pub, &layout_pub, dpi).unwrap();
    let svg_img = render_rgba_cpu_svg_fallback(&fig_pub, &layout_pub, dpi).unwrap();
    let _ = encode_png(&direct_img).unwrap();
    let _ = encode_png(&svg_img).unwrap();
    let (pub_ssim, pub_mad) = compute_luminance_ssim(&direct_img, &svg_img);

    let mut t_pub_svg = Vec::with_capacity(runs);
    let mut t_pub_direct = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        let img = render_rgba_cpu_svg_fallback(&fig_pub, &layout_pub, dpi).unwrap();
        let _png = encode_png(&img).unwrap();
        t_pub_svg.push(t0.elapsed().as_secs_f64() * 1000.0);

        let t1 = Instant::now();
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig_pub, &layout_pub, dpi).unwrap();
        let _png = encode_png(&img).unwrap();
        t_pub_direct.push(t1.elapsed().as_secs_f64() * 1000.0);
    }
    eprintln!(
        "[BENCH pub_figure 150DPI] svg_fallback={:.2}ms | cpu_direct={:.2}ms | speedup={:.2}x | SSIM={pub_ssim:.4} MAD={pub_mad:.2}",
        median(t_pub_svg.clone()),
        median(t_pub_direct.clone()),
        median(t_pub_svg) / median(t_pub_direct)
    );

    // 2. 1k and 100k CPU PNG encode time (encode_png Fast + Balanced + full render_png_cpu)
    for (label, n) in [("1k", 1_000usize), ("100k", 100_000usize)] {
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(6.0, 4.0);
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n as f64)).collect();
        let ys: Vec<f64> = xs
            .iter()
            .map(|&x| (x * 20.0).sin() + 0.25 * (x * 97.0).cos())
            .collect();
        fig.add_line(0, xs, ys, Some("Signal")).unwrap();
        fig.axes_mut(0).unwrap().set_title(format!("{label} Line"));
        let layout = solve_layout(&fig).unwrap();
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();

        // Warmup
        let _ = encode_png(&img).unwrap();
        let _ = render_png_cpu_with_layout(&fig, &layout, dpi).unwrap();

        let mut t_enc_fast = Vec::with_capacity(runs);
        let mut t_enc_bal = Vec::with_capacity(runs);
        let mut t_full = Vec::with_capacity(runs);
        let mut len_fast = 0usize;
        let mut len_bal = 0usize;
        for _ in 0..runs {
            let t0 = Instant::now();
            let b = encode_png(&img).unwrap();
            t_enc_fast.push(t0.elapsed().as_secs_f64() * 1000.0);
            len_fast = b.len();

            let t1 = Instant::now();
            let mut out = Vec::with_capacity(img.pixels.len() / 4);
            {
                let mut enc = png::Encoder::new(&mut out, img.width, img.height);
                enc.set_color(png::ColorType::Rgba);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Balanced);
                let mut w = enc.write_header().unwrap();
                w.write_image_data(&img.pixels).unwrap();
            }
            t_enc_bal.push(t1.elapsed().as_secs_f64() * 1000.0);
            len_bal = out.len();

            let t2 = Instant::now();
            let _ = render_png_cpu_with_layout(&fig, &layout, dpi).unwrap();
            t_full.push(t2.elapsed().as_secs_f64() * 1000.0);
        }
        eprintln!(
            "[BENCH {label} PNG 150DPI ({}x{})] encode_fast={:.2}ms ({len_fast}B) | encode_balanced={:.2}ms ({len_bal}B) | full_cpu_png={:.2}ms",
            img.width,
            img.height,
            median(t_enc_fast),
            median(t_enc_bal),
            median(t_full)
        );
    }
}
