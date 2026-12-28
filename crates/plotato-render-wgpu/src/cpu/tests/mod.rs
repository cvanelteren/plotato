use super::*;
use plotato_layout::solve_layout;
use std::time::Instant;

use plotato_core::{
    AxesProjection, Camera3D, CardSpec, GeoProjection, GuideTarget, LegendLocation, SeriesSpec,
    Side, apply_card,
};
use plotato_style::{Color, Theme, pt_to_px};

mod publication;
mod strokes;

fn count_non_bg_pixels(img: &RgbaImage, bg: [u8; 4]) -> usize {
    img.pixels
        .as_chunks::<4>()
        .0
        .iter()
        .filter(|px| {
            (px[0] as i16 - bg[0] as i16).abs() > 3
                || (px[1] as i16 - bg[1] as i16).abs() > 3
                || (px[2] as i16 - bg[2] as i16).abs() > 3
        })
        .count()
}

fn count_red_pixels_in_rect(img: &RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> usize {
    let mut count = 0usize;
    let x1 = x1.min(img.width);
    let y1 = y1.min(img.height);
    for y in y0..y1 {
        for x in x0..x1 {
            let idx = ((y * img.width + x) * 4) as usize;
            let r = img.pixels[idx];
            let g = img.pixels[idx + 1];
            let b = img.pixels[idx + 2];
            // Distinctly red line/marker ink against white background
            if r > 150 && (r as i16 - g as i16) > 60 && (r as i16 - b as i16) > 60 {
                count += 1;
            }
        }
    }
    count
}

fn make_2x2_benchmark_figure() -> FigureSpec {
    let mut fig = FigureSpec::subplots(2, 2).with_suptitle("CPU Raster 2x2 Benchmark");
    let xs: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
    let ys1: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
    let ys2: Vec<f64> = xs.iter().map(|&x| x.cos()).collect();
    fig.add_line(0, xs.clone(), ys1, Some("sin(x)")).unwrap();
    fig.add_line(0, xs.clone(), ys2, Some("cos(x)")).unwrap();
    fig.axes_mut(0)
        .unwrap()
        .set_title("Waves")
        .set_xlabel("x")
        .set_ylabel("y");
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    fig.add_scatter(
        1,
        vec![1.0, 2.0, 3.0, 4.0, 5.0],
        vec![1.2, 2.8, 1.9, 3.7, 4.2],
        Some("Obs"),
    )
    .unwrap();
    fig.axes_mut(1).unwrap().set_title("Scatter");

    fig.axes_mut(2)
        .unwrap()
        .add_bar(
            vec![0.0, 1.0, 2.0, 3.0],
            vec![2.5, 4.1, 1.8, 3.3],
            0.6,
            Some("Counts"),
            &Theme::ultraplot(),
        )
        .set_title("Bars");

    fig.axes_mut(3)
        .unwrap()
        .add_series(SeriesSpec::Image {
            data: (0..25).map(|i| i as f64).collect(),
            nrows: 5,
            ncols: 5,
            extent: Some([0.0, 5.0, 0.0, 5.0]),
            colormap: "Viridis".into(),
            vmin: Some(0.0),
            vmax: Some(24.0),
            origin_lower: true,
            interpolation: plotato_core::Interpolation::Nearest,
            alpha: 1.0,
            label: None,
            zorder: 0,
        })
        .set_title("Heatmap");
    fig.add_colorbar(
        GuideTarget::Axes(3),
        Side::Right,
        "Viridis",
        0.0,
        24.0,
        Some("Value"),
    );
    fig
}

fn compute_luminance_ssim(a: &RgbaImage, b: &RgbaImage) -> (f64, f64) {
    assert_eq!(a.width, b.width);
    assert_eq!(a.height, b.height);
    assert_eq!(a.pixels.len(), b.pixels.len());
    let n = (a.width as usize) * (a.height as usize);
    let mut lum_a = Vec::with_capacity(n);
    let mut lum_b = Vec::with_capacity(n);
    let mut sum_abs = 0.0_f64;
    for (pa, pb) in a
        .pixels
        .as_chunks::<4>()
        .0
        .iter()
        .zip(b.pixels.as_chunks::<4>().0.iter())
    {
        let la = 0.299 * pa[0] as f64 + 0.587 * pa[1] as f64 + 0.114 * pa[2] as f64;
        let lb = 0.299 * pb[0] as f64 + 0.587 * pb[1] as f64 + 0.114 * pb[2] as f64;
        lum_a.push(la);
        lum_b.push(lb);
        sum_abs += (pa[0] as f64 - pb[0] as f64).abs()
            + (pa[1] as f64 - pb[1] as f64).abs()
            + (pa[2] as f64 - pb[2] as f64).abs()
            + (pa[3] as f64 - pb[3] as f64).abs();
    }
    let mad = sum_abs / ((n * 4) as f64);

    // Global + 8x8 windowed luminance SSIM (standard Wang et al. constants for [0, 255])
    let c1 = (0.01_f64 * 255.0).powi(2);
    let c2 = (0.03_f64 * 255.0).powi(2);
    let w = a.width as usize;
    let h = a.height as usize;
    let win = 8usize;
    let mut ssim_sum = 0.0_f64;
    let mut win_count = 0usize;
    for by in (0..h).step_by(win) {
        let y1 = (by + win).min(h);
        for bx in (0..w).step_by(win) {
            let x1 = (bx + win).min(w);
            let mut cnt = 0.0_f64;
            let mut mu_a = 0.0_f64;
            let mut mu_b = 0.0_f64;
            for y in by..y1 {
                let row = y * w;
                for x in bx..x1 {
                    mu_a += lum_a[row + x];
                    mu_b += lum_b[row + x];
                    cnt += 1.0;
                }
            }
            mu_a /= cnt;
            mu_b /= cnt;
            let mut var_a = 0.0_f64;
            let mut var_b = 0.0_f64;
            let mut cov = 0.0_f64;
            for y in by..y1 {
                let row = y * w;
                for x in bx..x1 {
                    let da = lum_a[row + x] - mu_a;
                    let db = lum_b[row + x] - mu_b;
                    var_a += da * da;
                    var_b += db * db;
                    cov += da * db;
                }
            }
            var_a /= cnt;
            var_b /= cnt;
            cov /= cnt;
            let num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2);
            let den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
            ssim_sum += num / den;
            win_count += 1;
        }
    }
    (ssim_sum / (win_count.max(1) as f64), mad)
}

fn assert_direct_matches_svg_fallback(name: &str, fig: &FigureSpec, dpi: f64, min_ssim: f64) {
    let layout = solve_layout(fig).unwrap();
    assert!(
        crate::cpu_direct::can_render_direct_cpu(fig, &layout),
        "{name}: expected can_render_direct_cpu == true"
    );
    let t_direct = Instant::now();
    let direct = crate::cpu_direct::render_rgba_cpu_direct(fig, &layout, dpi).unwrap();
    let direct_ms = t_direct.elapsed().as_secs_f64() * 1000.0;

    let t_svg = Instant::now();
    let fallback = render_rgba_cpu_svg_fallback(fig, &layout, dpi).unwrap();
    let svg_ms = t_svg.elapsed().as_secs_f64() * 1000.0;

    assert_eq!(direct.width, fallback.width, "{name}: width mismatch");
    assert_eq!(direct.height, fallback.height, "{name}: height mismatch");

    let (ssim, mad) = compute_luminance_ssim(&direct, &fallback);
    eprintln!(
        "[cpu-direct parity] {name}: direct={direct_ms:.2}ms vs svg={svg_ms:.2}ms | SSIM={ssim:.4}, MAD={mad:.2}"
    );
    assert!(
        ssim >= min_ssim,
        "{name}: SSIM {ssim:.4} < {min_ssim:.2} (MAD={mad:.2})"
    );
}

mod direct;
mod raster;
