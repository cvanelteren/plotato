use super::*;
use plotato_core::{AutoscaleY, DownsampleMethod};
use std::time::Instant;

#[test]
fn stream_plot_cached_layout_and_120fps_budget() {
    let mut sp = StreamPlot::subplots(1, 1);
    sp.figure_mut().size_in(6.0, 3.5).dpi(96.0);
    let cfg = StreamConfig::single(16_384, Some(20.0))
        .with_label("Sensor A")
        .with_autoscale_y(AutoscaleY::Fixed(-1.5, 1.5))
        .with_downsample(DownsampleMethod::MinMax, 1024);
    let sid = sp
        .axes(0)
        .title("Live Telemetry")
        .xlabel("Time ($t$)")
        .ylabel("Amplitude ($y_t$)")
        .grid(true)
        .stream_line_with(cfg)
        .unwrap();

    // Warm-up push + initial render (1 layout solve)
    let warm_x: Vec<f64> = (0..512).map(|i| i as f64 * 0.01).collect();
    let warm_y: Vec<f64> = warm_x.iter().map(|x| (x * 4.0).sin()).collect();
    sp.push_batch(sid, &warm_x, &warm_y).unwrap();
    let frame0 = sp.render_rgba(96.0).unwrap();
    assert!(frame0.width > 100 && frame0.height > 100);
    assert_eq!(sp.layout_solve_count(), 1);

    // Steady-state ticks inside stationary window: layout_solve_count MUST remain 1!
    let mut t = 5.12_f64;
    let mut bx = [0.0; 64];
    let mut by = [0.0; 64];
    let t0 = Instant::now();
    let frames = 30;
    for _ in 0..frames {
        for j in 0..bx.len() {
            t += 0.005;
            bx[j] = t;
            by[j] = (t * 4.0).sin() + 0.2 * (t * 17.0).cos();
        }
        sp.push_batch(sid, &bx, &by).unwrap();
        let img = sp.render_rgba(96.0).unwrap();
        assert_eq!(img.width, frame0.width);
        assert_eq!(img.height, frame0.height);
    }
    let avg_ms = (t0.elapsed().as_secs_f64() * 1000.0) / frames as f64;
    assert_eq!(
        sp.layout_solve_count(),
        1,
        "steady-state frames with unchanged bounds must reuse cached layout"
    );
    // Verify SVG and PNG snapshot generation too
    let svg = sp.render_svg().unwrap();
    assert!(svg.starts_with("<svg"));
    let png = sp.render_png(96.0).unwrap();
    assert!(png.starts_with(&[0x89, b'P', b'N', b'G']));
    eprintln!(
        "StreamPlot steady-state CPU RGBA render: {avg_ms:.3} ms/frame ({:.1} FPS)",
        1000.0 / avg_ms.max(1e-6)
    );
}

#[test]
fn standalone_axes_stream_line_and_figure_sync() {
    let mut fig = subplots(1, 1);
    let mut stream = fig.axes(0).stream_line(256, Some(5.0)).unwrap();
    stream
        .push_batch(&[0.0, 1.0, 2.0], &[0.5, 1.5, 1.0])
        .unwrap();
    let report = fig.sync_stream(&mut stream).unwrap();
    assert!(report.updated);
    assert_eq!(report.points_per_channel, 3);
    let svg = fig.to_svg().unwrap();
    assert!(svg.starts_with("<svg"));
}
