use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use plotato::{
    Aes, AnimationBackend, AnimationConfig, AnimationFormat, AxisScaleSpec, ColorScaleSpec,
    EmbedHtmlOptions, FacetScales, Grammar, LegendLocation, PlotatoError, Position, SmoothMethod,
    StreamPlot, Table, TypstExportOptions, embed_html_runtime_js, encode_apng, encode_gif,
    render_animation_frames, save_animation, subplots,
};
#[cfg(unix)]
use plotato::{export_animation_ffmpeg_with_bin, export_rgba_frames_ffmpeg_with_bin};
use plotato_render_wgpu::RgbaImage;
use plotato_style::Color;

static TEMP_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

struct ScopedTempDir(PathBuf);

impl ScopedTempDir {
    fn new(prefix: &str) -> Self {
        let id = TEMP_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{prefix}_{}_{}", std::process::id(), id));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for ScopedTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn assert_decoded_gif(bytes: &[u8], expected_frames: usize, expected_w: u16, expected_h: u16) {
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = opts
        .read_info(Cursor::new(bytes))
        .expect("valid GIF89a header");
    assert_eq!(decoder.width(), expected_w);
    assert_eq!(decoder.height(), expected_h);
    let mut frames = Vec::new();
    while let Some(frame) = decoder.read_next_frame().expect("valid GIF frame") {
        assert!(frame.width > 0 && frame.height > 0);
        assert!(frame.delay > 0, "GIF frame delay must be positive");
        let first = &frame.buffer[0..4];
        assert!(
            frame
                .buffer
                .as_chunks::<4>()
                .0
                .iter()
                .any(|px| px.as_slice() != first),
            "GIF frame pixels must not be uniform"
        );
        frames.push(frame.buffer.to_vec());
    }
    assert_eq!(frames.len(), expected_frames, "GIF frame count mismatch");
    if expected_frames > 1 {
        assert_ne!(
            frames[0],
            frames[expected_frames - 1],
            "animated GIF frames should differ"
        );
    }
}

fn assert_decoded_apng(bytes: &[u8], expected_frames: u32, expected_w: u32, expected_h: u32) {
    let decoder = png::Decoder::new(Cursor::new(bytes));
    let mut reader = decoder.read_info().expect("valid APNG header");
    let info = reader.info();
    assert_eq!(info.width, expected_w);
    assert_eq!(info.height, expected_h);
    let actl = info
        .animation_control()
        .expect("APNG must include acTL animation control chunk");
    assert_eq!(actl.num_frames, expected_frames);
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let out = reader.next_frame(&mut buf).expect("valid APNG first frame");
    let px = &buf[..out.buffer_size()];
    let first = &px[0..4];
    assert!(
        px.as_chunks::<4>().0.iter().any(|p| p.as_slice() != first),
        "APNG frame must not be blank"
    );
}

fn sample_frames(count: usize) -> Vec<plotato_core::FigureSpec> {
    (0..count)
        .map(|k| {
            let mut fig = subplots(1, 1);
            fig.size_in(4.0, 3.0);
            let phase = k as f64 * 0.5;
            let xs: Vec<f64> = (0..16).map(|i| i as f64 * 0.25).collect();
            let ys: Vec<f64> = xs.iter().map(|&x| (x + phase).sin()).collect();
            fig.axes(0)
                .title(format!("Frame {k}"))
                .plot(&xs, &ys, Some("Wave"));
            fig.into_spec()
        })
        .collect()
}

#[test]
fn animation_formats_backends_apng_gif_and_ffmpeg_pipe_paths() {
    assert_eq!(
        AnimationFormat::from_path("a.apng").unwrap(),
        AnimationFormat::Apng
    );
    assert_eq!(
        AnimationFormat::from_path("a.gif").unwrap(),
        AnimationFormat::Gif
    );
    assert_eq!(
        AnimationFormat::from_path("a.mp4").unwrap(),
        AnimationFormat::Mp4
    );
    assert_eq!(
        AnimationFormat::from_path("a.webm").unwrap(),
        AnimationFormat::Webm
    );
    assert_eq!(
        AnimationFormat::from_extension(".mov").unwrap(),
        AnimationFormat::Mp4
    );
    assert!(matches!(
        AnimationFormat::from_extension("bmp"),
        Err(PlotatoError::UnsupportedFormat(_))
    ));

    assert_eq!(AnimationBackend::parse("").unwrap(), AnimationBackend::Cpu);
    assert_eq!(
        AnimationBackend::parse("cpu").unwrap(),
        AnimationBackend::Cpu
    );
    assert_eq!(
        AnimationBackend::parse("wgpu").unwrap(),
        AnimationBackend::WgpuFast
    );
    assert_eq!(
        AnimationBackend::parse("wgpu-quality").unwrap(),
        AnimationBackend::WgpuQuality
    );
    assert!(AnimationBackend::parse("vulkan-magic").is_err());

    let specs = sample_frames(3);
    let frames = render_animation_frames(&specs, 48.0, "cpu").unwrap();
    assert_eq!(frames.len(), 3);
    assert!(frames[0].width > 0 && frames[0].height > 0);
    assert!(render_animation_frames(&[], 48.0, "cpu").is_err());
    assert!(render_animation_frames(&specs, 0.0, "cpu").is_err());

    // APNG encoding (infinite & finite loop) + full decode verification + error cases.
    let apng = encode_apng(&frames, 12.0, 0).unwrap();
    assert_decoded_apng(&apng, 3, frames[0].width, frames[0].height);
    assert!(encode_apng(&[], 12.0, 0).is_err());
    assert!(encode_apng(&frames, -1.0, 0).is_err());

    // GIF89a encoding (global palette quantization + NETSCAPE2.0 loop) + full decode verification.
    let gif_bytes = encode_gif(&frames, 10.0, 0).unwrap();
    assert!(gif_bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));
    assert_decoded_gif(
        &gif_bytes,
        3,
        frames[0].width as u16,
        frames[0].height as u16,
    );
    let gif_once = encode_gif(&frames[..1], 10.0, 1).unwrap();
    assert_decoded_gif(
        &gif_once,
        1,
        frames[0].width as u16,
        frames[0].height as u16,
    );
    assert!(encode_gif(&[], 10.0, 0).is_err());

    // Mismatched frame dimensions fail validation.
    let bad_frames = vec![
        RgbaImage {
            width: 4,
            height: 4,
            pixels: vec![255; 64],
        },
        RgbaImage {
            width: 6,
            height: 4,
            pixels: vec![255; 96],
        },
    ];
    assert!(encode_gif(&bad_frames, 10.0, 0).is_err());

    // save_animation for .apng and .gif with RAII temp directory cleanup.
    let tmp = ScopedTempDir::new("plotato_anim");

    let cfg = AnimationConfig {
        dpi: 48.0,
        fps: 10.0,
        loops: 0,
        backend: AnimationBackend::Cpu,
    };
    let apng_path = tmp.path().join("out.apng");
    let gif_path = tmp.path().join("out.gif");
    save_animation(&specs, &apng_path, &cfg).unwrap();
    save_animation(&specs, &gif_path, &cfg).unwrap();
    assert_decoded_apng(
        &std::fs::read(&apng_path).unwrap(),
        3,
        frames[0].width,
        frames[0].height,
    );
    assert_decoded_gif(
        &std::fs::read(&gif_path).unwrap(),
        3,
        frames[0].width as u16,
        frames[0].height as u16,
    );

    // Mock ffmpeg executable tests (success with odd & even dimensions, failure with stderr, not found).
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let ok_bin = tmp.path().join("mock_ffmpeg_ok.sh");
        std::fs::write(
            &ok_bin,
            "#!/bin/sh\ncat > /dev/null\nlast=\"\"\nfor a in \"$@\"; do last=\"$a\"; done\nprintf 'MOCKVIDEO' > \"$last\"\n",
        )
        .unwrap();
        let mut perms = std::fs::metadata(&ok_bin).unwrap().permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&ok_bin, perms).unwrap();

        let fail_bin = tmp.path().join("mock_ffmpeg_fail.sh");
        std::fs::write(
            &fail_bin,
            "#!/bin/sh\necho 'mock codec error' >&2\nexit 1\n",
        )
        .unwrap();
        let mut fperms = std::fs::metadata(&fail_bin).unwrap().permissions();
        fperms.set_mode(0o755);
        std::fs::set_permissions(&fail_bin, fperms).unwrap();

        let mp4_out = tmp.path().join("nested/out.mp4");
        let odd_frames = vec![
            RgbaImage {
                width: 5,
                height: 3,
                pixels: vec![128; 5 * 3 * 4],
            },
            RgbaImage {
                width: 5,
                height: 3,
                pixels: vec![200; 5 * 3 * 4],
            },
        ];
        export_rgba_frames_ffmpeg_with_bin(
            &odd_frames,
            &mp4_out,
            AnimationFormat::Mp4,
            24.0,
            ok_bin.to_str().unwrap(),
            None,
            Some("2M"),
            &["-crf".to_string(), "23".to_string()],
        )
        .unwrap();
        assert_eq!(std::fs::read(&mp4_out).unwrap(), b"MOCKVIDEO");

        let webm_out = tmp.path().join("out.webm");
        export_animation_ffmpeg_with_bin(
            &specs,
            &webm_out,
            AnimationFormat::Webm,
            15.0,
            48.0,
            "cpu",
            ok_bin.to_str().unwrap(),
            None,
            Some("1M"),
            &[],
        )
        .unwrap();
        assert_eq!(std::fs::read(&webm_out).unwrap(), b"MOCKVIDEO");

        // Failure propagates stderr message.
        let err = export_rgba_frames_ffmpeg_with_bin(
            &odd_frames,
            tmp.path().join("fail.mp4"),
            AnimationFormat::Mp4,
            24.0,
            fail_bin.to_str().unwrap(),
            None,
            None,
            &[],
        )
        .unwrap_err();
        assert!(err.to_string().contains("mock codec error"));

        // Non-existent binary returns helpful error.
        let nf = export_rgba_frames_ffmpeg_with_bin(
            &odd_frames,
            tmp.path().join("nf.mp4"),
            AnimationFormat::Mp4,
            24.0,
            "__plotato_nonexistent_ffmpeg_bin__",
            None,
            None,
            &[],
        )
        .unwrap_err();
        assert!(nf.to_string().contains("not found"));
    }
}

#[test]
fn figure_embed_typst_save_and_fluent_grammar_facade() {
    let mut fig = subplots(1, 1);
    fig.suptitle("Embed & Export");
    fig.axes(0)
        .title("Panel")
        .xlabel("Time ($t$)")
        .ylabel("Signal ($y_t$)")
        .plot([0.0, 1.0, 2.0], [1.0, 2.5, 1.8], Some("Curve"));

    assert!(!embed_html_runtime_js().is_empty());
    assert!(fig.to_html().unwrap().contains("<svg"));
    assert!(fig.to_embed_html().unwrap().contains("plotato-embed"));
    assert!(
        fig.to_embed_html_with_options(false, Some(Color::WHITE))
            .unwrap()
            .contains("<svg")
    );
    assert!(
        fig.to_embed_html_configured(&EmbedHtmlOptions {
            include_js: true,
            linked_brush: true,
            ..EmbedHtmlOptions::default()
        })
        .unwrap()
        .contains("<svg")
    );
    assert!(fig.to_typst().unwrap().contains("#set page("));
    assert!(
        fig.to_typst_with_options(TypstExportOptions {
            standalone: false,
            svg_passthrough: false,
        })
        .unwrap()
        .contains("#box(")
    );
    assert!(
        fig.to_typst_svg_passthrough(true)
            .unwrap()
            .contains("#image(bytes(")
    );

    let tmp = ScopedTempDir::new("plotato_save");
    for ext in ["svg", "pdf", "png", "html", "typ", "json"] {
        let p = tmp.path().join(format!("fig.{ext}"));
        fig.save(&p)
            .unwrap_or_else(|e| panic!("save(.{ext}) failed: {e}"));
        assert!(std::fs::metadata(&p).unwrap().len() > 20);
    }
    assert!(fig.save(tmp.path().join("fig.unsupported")).is_err());

    // Fluent Grammar facade exercising grammar/mod.rs + grammar/scales.rs.
    let table = Table::new()
        .with_f64("x", vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .with_f64("y", vec![1.2, 2.1, 2.9, 4.2, 1.5, 2.8, 3.6, 4.9])
        .unwrap()
        .with_f64("ymin", vec![1.0, 1.9, 2.7, 4.0, 1.3, 2.6, 3.4, 4.7])
        .unwrap()
        .with_f64("ymax", vec![1.4, 2.3, 3.1, 4.4, 1.7, 3.0, 3.8, 5.1])
        .unwrap()
        .with_str("g", vec!["A", "A", "A", "A", "B", "B", "B", "B"])
        .unwrap();

    let g = Grammar::new(table.clone())
        .aes(
            Aes::new()
                .x("x")
                .y("y")
                .color("g")
                .ymin("ymin")
                .ymax("ymax"),
        )
        .geom_point()
        .geom_point_with(Some(20.0), Some("o"), Some(0.8), None)
        .geom_line()
        .geom_ribbon()
        .geom_smooth(SmoothMethod::Ols, true)
        .geom_hline(2.5)
        .geom_vline(2.5)
        .facet_wrap("g", Some(2), FacetScales::Fixed)
        .title("Grammar Facade")
        .xlabel("X")
        .ylabel("Y")
        .scale_x(AxisScaleSpec::Linear)
        .scale_y(AxisScaleSpec::Linear)
        .scale_color(ColorScaleSpec {
            palette: Some("tab10".to_string()),
            ..ColorScaleSpec::default()
        })
        .scale_size_range(10.0, 50.0)
        .theme("ultraplot")
        .size_in(6.0, 4.0)
        .dpi(96.0)
        .legend_loc("right")
        .show_legend(true)
        .abc("(a)");
    assert_eq!(g.table().nrows(), 8);
    assert!(!g.spec().layers.is_empty());
    let gfig = g.render().unwrap();
    assert_eq!(gfig.spec().axes.len(), 2);

    let g2 = Grammar::new(table)
        .aes(Aes::new().x("x").y("y").color("g"))
        .geom_bar()
        .geom_bar_position(Position::Dodge)
        .geom_area()
        .geom_hist(4)
        .geom_box()
        .geom_violin()
        .facet_grid(None, Some("g"), true, true)
        .render()
        .unwrap();
    assert_eq!(g2.spec().axes.len(), 2);
}

#[test]
fn stream_plot_and_stream_axes_handle_cover_caching_deltas_and_exports() {
    let mut sp = StreamPlot::subplots(1, 2);
    assert_eq!(sp.layout_solve_count(), 0);
    assert_eq!(sp.axes(0).id(), 0);
    assert_eq!(sp.axes(1).id(), 1);

    let sid = sp
        .axes(0)
        .title("Live Sensor")
        .xlabel("Time ($t$, s)")
        .ylabel("Signal ($V$)")
        .xlim(0.0, 10.0)
        .ylim(-2.0, 2.0)
        .grid(true)
        .legend(LegendLocation::UpperRight)
        .stream_line(256, Some(10.0))
        .unwrap();
    let multi_sid = sp
        .axes(1)
        .title("Multi Channel")
        .stream_lines(128, Some(10.0), &["Ch0", "Ch1"])
        .unwrap();

    sp.push(sid, 0.0, 0.2).unwrap();
    sp.push_batch(sid, &[1.0, 2.0, 3.0], &[0.8, -0.4, 1.1])
        .unwrap();
    sp.push_multi(multi_sid, 0.0, &[0.5, -0.5]).unwrap();
    sp.push_batch_multi(multi_sid, &[1.0, 2.0], &[&[0.9, 1.2], &[-0.2, 0.1]])
        .unwrap();

    assert!(sp.registry().is_dirty());
    let deltas = sp.take_frame_deltas(None).unwrap();
    assert!(!deltas.streams.is_empty());
    sp.push(sid, 4.0, 0.6).unwrap();
    let deltas_json = sp.take_frame_deltas_json(None).unwrap();
    assert!(deltas_json.contains("streams"));

    let svg1 = sp.render_svg().unwrap();
    assert!(svg1.starts_with("<svg"));
    assert_eq!(sp.layout_solve_count(), 1);

    // Steady-state push inside fixed xlim/ylim reuses cached layout!
    sp.push(sid, 5.0, 0.3).unwrap();
    let svg2 = sp.render_svg_with_budget(Some(64)).unwrap();
    assert!(svg2.starts_with("<svg"));
    assert_eq!(sp.layout_solve_count(), 1);

    let rgba = sp.render_rgba(48.0).unwrap();
    assert!(rgba.width > 0 && rgba.height > 0);
    let png = sp.render_png(48.0).unwrap();
    assert!(png.starts_with(b"\x89PNG"));

    sp.invalidate_layout();
    sp.figure_mut().suptitle("Updated Stream");
    sp.clear_stream(sid).unwrap();
    let _ = sp.sync(None).unwrap();
    let _ = sp.render_svg().unwrap();
    assert!(sp.layout_solve_count() >= 2);

    let tmp_stream = ScopedTempDir::new("plotato_stream");
    let tmp_svg = tmp_stream.path().join("stream.svg");
    sp.save(&tmp_svg).unwrap();
    assert!(
        std::fs::read_to_string(&tmp_svg)
            .unwrap()
            .starts_with("<svg")
    );
}
