//! Microbenchmark comparing GPU compute-shader datashader binning against CPU aggregation.
//!
//! Run with: `cargo run --release -p plotato-render-wgpu --example bench_datashade`

#[cfg(feature = "wgpu")]
fn main() {
    use plotato_core::ScaleKind;
    use plotato_core::datashade::binner::{RetainedPointCloud, aggregate_points_with_binner};
    use plotato_core::datashade::{DatashadeAgg, DatashadeConfig, aggregate_points};
    use plotato_render_wgpu::compute::GpuPointBinner;
    use std::sync::Arc;
    use std::time::Instant;

    let n = 4_000_000usize;
    let mut state = 0xdead_beef_cafe_babe_u64;
    let mut next_f64 = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((state >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut x = Vec::with_capacity(n);
    let mut y = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        x.push(next_f64() * 100.0);
        y.push(next_f64() * 100.0);
        v.push(next_f64() * 50.0 - 25.0);
    }

    let binner = match GpuPointBinner::shared() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("No GPU adapter available: {e}");
            return;
        }
    };

    for agg in [
        DatashadeAgg::Count,
        DatashadeAgg::Sum,
        DatashadeAgg::Min,
        DatashadeAgg::Max,
        DatashadeAgg::Std,
    ] {
        let cfg = DatashadeConfig {
            nx: 600,
            ny: 400,
            x_range: Some((0.0, 100.0)),
            y_range: Some((0.0, 100.0)),
            agg,
            ..DatashadeConfig::default()
        };
        let vals = agg.requires_values().then_some(v.as_slice());

        let t0 = Instant::now();
        let cpu = aggregate_points(&x, &y, vals, &cfg).expect("cpu bin");
        let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let gpu = aggregate_points_with_binner(&x, &y, vals, &cfg, Some(&binner)).expect("gpu bin");
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0;

        println!(
            "{agg:<6} | n={n} | CPU={cpu_ms:7.2} ms | GPU={gpu_ms:7.2} ms | binned cpu={} gpu={}",
            cpu.total_binned, gpu.total_binned
        );
    }

    // Measure zoom rebin latency on retained point buffer.
    let cloud = RetainedPointCloud::new(
        Arc::from(x),
        Arc::from(y),
        None,
        ScaleKind::Linear,
        ScaleKind::Linear,
        DatashadeAgg::Count,
    )
    .expect("retained cloud");
    let zoom_cfg = DatashadeConfig {
        nx: 600,
        ny: 400,
        agg: DatashadeAgg::Count,
        ..DatashadeConfig::default()
    };
    let tz = Instant::now();
    let _ = cloud
        .rebin(Some(&binner), ((25.0, 75.0), (25.0, 75.0)), &zoom_cfg)
        .expect("rebin");
    println!(
        "rebin  | n={n} | GPU={:7.2} ms",
        tz.elapsed().as_secs_f64() * 1000.0
    );
}

#[cfg(not(feature = "wgpu"))]
fn main() {
    eprintln!("bench_datashade requires the `wgpu` feature");
}
