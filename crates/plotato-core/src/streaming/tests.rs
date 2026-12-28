use super::*;
use crate::spec::{FigureSpec, SeriesSpec};
use std::time::Instant;

#[test]
fn ring_buffer_wrap_around_and_contiguous_slices() {
    let mut rb = RingBuffer::new(4);
    assert!(rb.is_empty());
    assert_eq!(rb.capacity(), 4);
    assert_eq!(rb.as_contiguous_slices(), (&[][..], &[][..]));

    rb.push(1.0);
    rb.push(2.0);
    assert_eq!(rb.len(), 2);
    assert_eq!(rb.as_contiguous_slices(), (&[1.0, 2.0][..], &[][..]));

    rb.push(3.0);
    rb.push(4.0);
    assert!(rb.is_full());
    assert_eq!(
        rb.as_contiguous_slices(),
        (&[1.0, 2.0, 3.0, 4.0][..], &[][..])
    );

    // Wrap around
    rb.push(5.0);
    assert_eq!(rb.len(), 4);
    assert_eq!(
        rb.as_contiguous_slices(),
        (&[2.0, 3.0, 4.0][..], &[5.0][..])
    );
    assert_eq!(rb.first(), Some(&2.0));
    assert_eq!(rb.last(), Some(&5.0));
    assert_eq!(rb.get(0), Some(&2.0));
    assert_eq!(rb.get(3), Some(&5.0));
    assert_eq!(rb.get(4), None);

    // Batch push wrapping across boundary
    rb.push_batch(&[6.0, 7.0, 8.0]);
    let collected: Vec<f64> = rb.iter().copied().collect();
    assert_eq!(collected, vec![5.0, 6.0, 7.0, 8.0]);

    // Batch larger than capacity keeps only the newest `capacity` samples
    rb.push_batch(&[10.0, 11.0, 12.0, 13.0, 14.0, 15.0]);
    assert_eq!(
        rb.as_contiguous_slices(),
        (&[12.0, 13.0, 14.0, 15.0][..], &[][..])
    );

    // Clear preserves backing capacity
    let backing_before = rb.backing_capacity();
    rb.clear();
    assert!(rb.is_empty());
    assert_eq!(rb.backing_capacity(), backing_before);
}

#[test]
fn ring_buffer_zero_heap_growth_steady_state() {
    let cap = 4096;
    let mut rb = RingBuffer::new(cap);
    let initial_backing = rb.backing_capacity();
    let batch_x: Vec<f64> = (0..256).map(|i| i as f64).collect();

    // Warm up past capacity and continue for 200 wraps.
    for _ in 0..200 {
        rb.push_batch(&batch_x);
        assert_eq!(rb.backing_capacity(), initial_backing);
    }
    assert_eq!(rb.len(), cap);
    assert_eq!(rb.backing_capacity(), initial_backing);
}

#[test]
fn sliding_window_monotonic_bounds_and_hysteresis() {
    let mut stream = StreamSeries::single(1, 0, 1024, Some(10.0)).unwrap();
    let mut prev_xlim = (f64::NEG_INFINITY, f64::NEG_INFINITY);

    for i in 0..50 {
        let x = i as f64 * 0.5;
        let y = (x * 0.5).sin();
        stream.push(x, y).unwrap();
        let b = stream.window_bounds().unwrap();
        assert!(
            b.xlim.0 >= prev_xlim.0 - 1e-12,
            "xlim.0 must be monotonic: {:?} vs {:?}",
            b.xlim,
            prev_xlim
        );
        assert!(
            b.xlim.1 >= prev_xlim.1 - 1e-12,
            "xlim.1 must be monotonic: {:?} vs {:?}",
            b.xlim,
            prev_xlim
        );
        assert!(((b.xlim.1 - b.xlim.0) - 10.0).abs() < 1e-9);
        prev_xlim = b.xlim;
    }

    // Now test hysteresis: small oscillation inside bounds should NOT change ylim.
    let mut fig = FigureSpec::subplots(1, 1);
    let mut reg = StreamRegistry::new();
    let cfg = StreamConfig::single(512, Some(10.0)).with_autoscale_y(AutoscaleY::Auto {
        pad_frac: 0.1,
        hysteresis: 0.3,
    });
    let sid = reg.register_stream(&mut fig, 0, cfg).unwrap();

    // Establish range [-10, 10]
    reg.push_batch(sid, &[0.0, 1.0, 2.0], &[-10.0, 0.0, 10.0])
        .unwrap();
    let rep1 = reg.sync_into_spec(&mut fig, None).unwrap();
    assert!(rep1.layout_dirty);
    let ylim1 = fig.axes_ref(0).unwrap().config.ylim.unwrap();

    // Push points well inside [-10, 10] while still inside the initial 10s window
    reg.push_batch(sid, &[3.0, 4.0], &[-8.0, 8.0]).unwrap();
    let rep2 = reg.sync_into_spec(&mut fig, None).unwrap();
    assert!(rep2.any_updated);
    assert!(
        !rep2.layout_dirty,
        "unchanged x/y bounds within hysteresis deadband should skip layout"
    );
    assert_eq!(fig.axes_ref(0).unwrap().config.ylim.unwrap(), ylim1);

    // Spike outside current range expands immediately without clipping.
    reg.push(sid, 5.0, 25.0).unwrap();
    let rep3 = reg.sync_into_spec(&mut fig, None).unwrap();
    assert!(rep3.layout_dirty);
    let ylim3 = fig.axes_ref(0).unwrap().config.ylim.unwrap();
    assert!(ylim3.1 >= 25.0);
}

#[test]
fn nan_handling_and_downsampling_minmax_and_lttb() {
    let n = 10_000;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for i in 0..n {
        let x = i as f64 * 0.001;
        let mut y = (x * 15.0).sin() + 0.25 * (x * 73.0).cos();
        if i == 2500 {
            y = 99.5; // Sharp peak that MinMax MUST preserve
        }
        if (5000..5010).contains(&i) {
            y = f64::NAN; // Telemetry dropout gap
        }
        xs.push(x);
        ys.push(y);
    }

    // MinMax preserves sharp peak and NaN break
    let cfg_mm = StreamConfig::single(n, None).with_downsample(DownsampleMethod::MinMax, 400);
    let mut s_mm = StreamSeries::try_new(1, 0, cfg_mm).unwrap();
    s_mm.push_batch(&xs, &ys).unwrap();
    s_mm.prepare_frame(None).unwrap();
    let px = s_mm.channels()[0].prepared_x();
    let py = s_mm.channels()[0].prepared_y();
    assert!(px.len() <= 405 && px.len() >= 100, "got {} pts", px.len());
    assert!(
        py.iter().copied().any(|v| (v - 99.5).abs() < 1e-9),
        "MinMax must preserve extreme spike"
    );
    assert!(
        py.iter().any(|v| v.is_nan()),
        "MinMax must preserve NaN pen-up break"
    );

    // LTTB respects budget and preserves NaN break
    let cfg_lttb = StreamConfig::single(n, None).with_downsample(DownsampleMethod::Lttb, 400);
    let mut s_lttb = StreamSeries::try_new(2, 0, cfg_lttb).unwrap();
    s_lttb.push_batch(&xs, &ys).unwrap();
    s_lttb.prepare_frame(None).unwrap();
    let lpx = s_lttb.channels()[0].prepared_x();
    let lpy = s_lttb.channels()[0].prepared_y();
    assert!(
        lpx.len() <= 405 && lpx.len() >= 100,
        "got {} pts",
        lpx.len()
    );
    assert!(
        lpy.iter().any(|v| v.is_nan()),
        "LTTB must preserve NaN pen-up break"
    );
}

#[test]
fn unchanged_axes_skip_re_layout_and_zero_steady_state_heap_growth() {
    let mut fig = FigureSpec::subplots(1, 2);
    let mut reg = StreamRegistry::new();

    let cfg0 = StreamConfig::single(16_384, Some(100.0))
        .with_autoscale_y(AutoscaleY::Fixed(-2.0, 2.0))
        .with_downsample(DownsampleMethod::MinMax, 1024);
    let cfg1 =
        StreamConfig::single(16_384, Some(100.0)).with_autoscale_y(AutoscaleY::Fixed(-2.0, 2.0));

    let s0 = reg.register_stream(&mut fig, 0, cfg0).unwrap();
    let s1 = reg.register_stream(&mut fig, 1, cfg1).unwrap();

    // Warm up both streams
    let warm_x: Vec<f64> = (0..1000).map(|i| i as f64 * 0.05).collect();
    let warm_y: Vec<f64> = warm_x.iter().map(|x| x.sin()).collect();
    reg.push_batch(s0, &warm_x, &warm_y).unwrap();
    reg.push_batch(s1, &warm_x, &warm_y).unwrap();
    let _ = reg.sync_into_spec(&mut fig, None).unwrap();

    // Snapshot heap capacities after warmup
    let (x_ring_cap, y_ring_cap, scratch_caps) = {
        let st = reg.get(s0).unwrap();
        (
            st.x_backing_capacity(),
            st.channels()[0].y_backing_capacity(),
            st.channels()[0].scratch_capacities(),
        )
    };
    let (spec_x_cap, spec_y_cap) = match &fig.axes_ref(0).unwrap().series[0] {
        SeriesSpec::Line { x, y, .. } => (x.capacity(), y.capacity()),
        _ => panic!("expected line series"),
    };

    // Push ONLY to stream 0 within the initial 100s window -> axes 1 stays untouched,
    // axes 0 layout stays clean, and ZERO vector capacities grow!
    let mut t = 50.0_f64;
    let batch_len = 64;
    let mut bx = vec![0.0; batch_len];
    let mut by = vec![0.0; batch_len];
    let start = Instant::now();
    let ticks = 120;
    for _ in 0..ticks {
        for j in 0..batch_len {
            t += 0.005;
            bx[j] = t;
            by[j] = (t * 2.0).sin();
        }
        reg.push_batch(s0, &bx, &by).unwrap();
        assert_eq!(reg.dirty_axes(), vec![0]);
        let rep = reg.sync_into_spec(&mut fig, None).unwrap();
        assert_eq!(rep.updated_axes, vec![0]);
        assert!(
            !rep.layout_dirty,
            "fixed Y and stationary X window must skip layout"
        );
    }
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let per_tick_ms = elapsed_ms / ticks as f64;
    assert!(
        per_tick_ms < 8.3,
        "steady-state push_batch + sync exceeded 120 FPS budget: {per_tick_ms:.3} ms/tick"
    );

    // Verify zero heap growth across ring buffer, scratch buffers, and FigureSpec Line vecs.
    let st = reg.get(s0).unwrap();
    assert_eq!(st.x_backing_capacity(), x_ring_cap);
    assert_eq!(st.channels()[0].y_backing_capacity(), y_ring_cap);
    assert_eq!(st.channels()[0].scratch_capacities(), scratch_caps);
    match &fig.axes_ref(0).unwrap().series[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_eq!(x.capacity(), spec_x_cap);
            assert_eq!(y.capacity(), spec_y_cap);
        }
        _ => panic!("expected line series"),
    }
}

#[test]
fn multi_channel_and_delta_payload_roundtrip() {
    let mut fig = FigureSpec::subplots(1, 1);
    let mut reg = StreamRegistry::new();
    let mut cfg = StreamConfig::multi(64, Some(5.0), 3);
    cfg.channels[0].label = Some("Ch A".to_string());
    cfg.channels[1].label = Some("Ch B".to_string());
    cfg.channels[2].label = Some("Ch C".to_string());

    let sid = reg.register_stream(&mut fig, 0, cfg).unwrap();
    assert_eq!(fig.axes_ref(0).unwrap().series.len(), 3);

    reg.push_multi(sid, 0.0, &[1.0, 2.0, 3.0]).unwrap();
    reg.push_batch_multi(
        sid,
        &[1.0, 2.0, 3.0],
        &[&[1.5, 2.0, 2.5], &[2.5, 3.0, 3.5], &[3.5, 4.0, 4.5]],
    )
    .unwrap();

    let batch = reg.take_frame_deltas(&mut fig, None).unwrap();
    assert_eq!(batch.protocol_version, 1);
    assert_eq!(batch.streams.len(), 1);
    assert_eq!(batch.streams[0].channels.len(), 3);
    assert_eq!(batch.streams[0].channels[2].y, vec![3.0, 3.5, 4.0, 4.5]);

    let json = serde_json::to_string(&batch).unwrap();
    let parsed: StreamDeltaBatch = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed, batch);

    // Subsequent take_frame_deltas without new pushes emits zero dirty streams
    let empty = reg.take_frame_deltas(&mut fig, None).unwrap();
    assert!(empty.streams.is_empty());
    assert!(!empty.layout_dirty);
}
