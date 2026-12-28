use super::*;

/// Render a slice of [`FigureSpec`] frames natively in Rust using either the multi-core CPU
/// fast path (`cpu_direct` + `rayon`) or `wgpu`.
///
/// # Arguments
/// - `specs`: Non-empty slice of [`FigureSpec`] snapshots representing sequential frames.
/// - `dpi`: Output resolution in dots per inch (must be finite and positive).
/// - `backend`: Backend selector string (`"cpu"`, `"wgpu-fast"`, `"wgpu-quality"`, or `"auto"`).
///
/// # Examples
/// ```
/// use plotato::{render_animation_frames, subplots};
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.1, 0.8, 0.4], Some("Wave"));
/// let frames = render_animation_frames(&[fig.into_spec()], 72.0, "cpu").unwrap();
/// assert_eq!(frames.len(), 1);
/// assert!(frames[0].width > 0);
/// ```
pub fn render_animation_frames(
    specs: &[FigureSpec],
    dpi: f64,
    backend: &str,
) -> Result<Vec<RgbaImage>, PlotatoError> {
    validate_dpi(dpi)?;
    if specs.is_empty() {
        return Err(PlotatoError::Animation(
            "cannot render animation with 0 figure specs".to_string(),
        ));
    }
    let kind = AnimationBackend::parse(backend)?;
    match kind {
        AnimationBackend::Cpu => specs
            .par_iter()
            .map(|spec| plotato_render_wgpu::render_rgba_cpu(spec, dpi).map_err(PlotatoError::Wgpu))
            .collect(),
        AnimationBackend::WgpuFast => {
            #[cfg(feature = "wgpu")]
            {
                let opts = RenderOptions::fast(dpi);
                specs
                    .iter()
                    .map(|spec| {
                        plotato_render_wgpu::render_rgba_with_options(spec, &opts)
                            .map_err(PlotatoError::Wgpu)
                    })
                    .collect()
            }
            #[cfg(not(feature = "wgpu"))]
            {
                Err(PlotatoError::Animation(
                    "animation backend 'wgpu-fast' requires the `wgpu` feature; enable `wgpu` or use backend 'cpu'".to_string(),
                ))
            }
        }
        AnimationBackend::WgpuQuality => {
            #[cfg(feature = "wgpu")]
            {
                let opts = RenderOptions::quality(dpi);
                specs
                    .iter()
                    .map(|spec| {
                        plotato_render_wgpu::render_rgba_with_options(spec, &opts)
                            .map_err(PlotatoError::Wgpu)
                    })
                    .collect()
            }
            #[cfg(not(feature = "wgpu"))]
            {
                Err(PlotatoError::Animation(
                    "animation backend 'wgpu-quality' requires the `wgpu` feature; enable `wgpu` or use backend 'cpu'".to_string(),
                ))
            }
        }
    }
}

struct FfmpegPipeConfig<'a> {
    ffmpeg_bin: &'a str,
    width: u32,
    height: u32,
    fps: f64,
    format: AnimationFormat,
    out_path: &'a Path,
    codec: Option<&'a str>,
    bitrate: Option<&'a str>,
    extra_args: &'a [String],
}

fn spawn_ffmpeg_rgba_pipe(cfg: &FfmpegPipeConfig<'_>) -> Result<std::process::Child, PlotatoError> {
    let FfmpegPipeConfig {
        ffmpeg_bin,
        width,
        height,
        fps,
        format,
        out_path,
        codec,
        bitrate,
        extra_args,
    } = *cfg;
    if let Some(parent) = out_path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    let eff_codec = codec.unwrap_or(match format {
        AnimationFormat::Mp4 => "libx264",
        AnimationFormat::Webm => "libvpx-vp9",
        AnimationFormat::Apng => "apng",
        AnimationFormat::Gif => "gif",
    });

    let mut cmd = Command::new(ffmpeg_bin);
    cmd.args([
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgba",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &format!("{fps}"),
        "-i",
        "pipe:0",
    ]);
    if !eff_codec.is_empty() {
        cmd.args(["-c:v", eff_codec]);
    }

    let codec_low = eff_codec.to_ascii_lowercase();
    if matches!(
        codec_low.as_str(),
        "libx264" | "h264" | "libx265" | "hevc" | "libvpx-vp9" | "vp9" | "libvpx" | "mpeg4"
    ) {
        if !width.is_multiple_of(2) || !height.is_multiple_of(2) {
            cmd.args(["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]);
        }
        if codec_low == "libx264" {
            cmd.args(["-preset", "fast", "-movflags", "+faststart"]);
        }
        cmd.args(["-pix_fmt", "yuv420p"]);
    }

    if let Some(br) = bitrate
        && !br.is_empty()
    {
        cmd.args(["-b:v", br]);
    }
    for arg in extra_args {
        cmd.arg(arg);
    }
    cmd.arg(out_path);

    cmd.stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::piped());

    cmd.spawn().map_err(|e| {
        if e.kind() == ErrorKind::NotFound {
            PlotatoError::Animation(format!(
                "ffmpeg executable `{ffmpeg_bin}` not found on PATH; install ffmpeg to export video animations"
            ))
        } else {
            PlotatoError::Animation(format!("failed to spawn `{ffmpeg_bin}`: {e}"))
        }
    })
}

fn finish_ffmpeg_child(
    mut child: std::process::Child,
    stderr_handle: std::thread::JoinHandle<String>,
    pipe_err: Option<std::io::Error>,
) -> Result<(), PlotatoError> {
    let status = child
        .wait()
        .map_err(|e| PlotatoError::Animation(format!("failed waiting for ffmpeg: {e}")))?;
    let stderr_text = stderr_handle.join().unwrap_or_default();
    if !status.success() || pipe_err.is_some() {
        let trimmed = stderr_text.trim();
        let detail = if !trimmed.is_empty() {
            format!(": {trimmed}")
        } else if let Some(err) = pipe_err {
            format!(": {err}")
        } else {
            String::new()
        };
        return Err(PlotatoError::Animation(format!(
            "ffmpeg exited with status {status}{detail}"
        )));
    }
    Ok(())
}

/// Stream pre-rendered `RgbaImage` frames directly into `ffmpeg` (zero temporary files on disk).
///
/// # Arguments
/// - `frames`: Non-empty slice of identically sized RGBA8 frames.
/// - `path`: Output video file path (e.g. `.mp4` or `.webm`).
/// - `format`: Target container [`AnimationFormat`].
/// - `fps`: Target video frame rate in frames per second.
/// - `ffmpeg_bin`: Executable name or path to `ffmpeg`.
/// - `codec`: Optional video codec override (defaults to `libx264` for MP4, `libvpx-vp9` for WebM).
/// - `bitrate`: Optional target video bitrate string (e.g. `"4M"`).
/// - `extra_args`: Additional command-line flags appended before the output path.
///
/// # Examples
/// ```no_run
/// use plotato::{AnimationFormat, export_rgba_frames_ffmpeg_with_bin, render_animation_frames, subplots};
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.2, 0.9, 0.5], Some("Pulse"));
/// let frames = render_animation_frames(&[fig.into_spec()], 120.0, "cpu").unwrap();
/// export_rgba_frames_ffmpeg_with_bin(&frames, "pulse.mp4", AnimationFormat::Mp4, 24.0, "ffmpeg", None, Some("4M"), &[]).unwrap();
/// ```
#[allow(clippy::too_many_arguments)]
pub fn export_rgba_frames_ffmpeg_with_bin(
    frames: &[RgbaImage],
    path: impl AsRef<Path>,
    format: AnimationFormat,
    fps: f64,
    ffmpeg_bin: &str,
    codec: Option<&str>,
    bitrate: Option<&str>,
    extra_args: &[String],
) -> Result<(), PlotatoError> {
    validate_fps(fps)?;
    let (width, height) = validate_frames(frames)?;
    let mut child = spawn_ffmpeg_rgba_pipe(&FfmpegPipeConfig {
        ffmpeg_bin,
        width,
        height,
        fps,
        format,
        out_path: path.as_ref(),
        codec,
        bitrate,
        extra_args,
    })?;

    let mut stderr = child.stderr.take();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(ref mut s) = stderr {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    });

    let mut pipe_err: Option<std::io::Error> = None;
    if let Some(mut stdin) = child.stdin.take() {
        for frame in frames {
            if let Err(err) = stdin.write_all(&frame.pixels) {
                pipe_err = Some(err);
                break;
            }
        }
        let _ = stdin.flush();
    }

    finish_ffmpeg_child(child, stderr_handle, pipe_err)
}

/// Render `FigureSpec` frames and stream raw RGBA bytes directly into `ffmpeg` (`pipe:0`)
/// with zero temporary PNG files on disk.
///
/// # Arguments
/// - `specs`: Non-empty slice of sequential [`FigureSpec`] frames.
/// - `path`: Destination video file path.
/// - `format`: Target container [`AnimationFormat`] (`Mp4` or `Webm`).
/// - `fps`: Target video frame rate in frames per second.
/// - `dpi`: Rasterization resolution in dots per inch.
/// - `backend`: Raster backend string (`"cpu"`, `"wgpu-fast"`, or `"wgpu-quality"`).
///
/// # Examples
/// ```no_run
/// use plotato::{AnimationFormat, export_animation_ffmpeg, subplots};
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.2, 0.9, 0.5], Some("Pulse"));
/// export_animation_ffmpeg(&[fig.into_spec()], "pulse.mp4", AnimationFormat::Mp4, 30.0, 120.0, "cpu").unwrap();
/// ```
pub fn export_animation_ffmpeg(
    specs: &[FigureSpec],
    path: impl AsRef<Path>,
    format: AnimationFormat,
    fps: f64,
    dpi: f64,
    backend: &str,
) -> Result<(), PlotatoError> {
    export_animation_ffmpeg_with_bin(
        specs,
        path,
        format,
        fps,
        dpi,
        backend,
        "ffmpeg",
        None,
        None,
        &[],
    )
}

/// Render `FigureSpec` frames in bounded parallel chunks (on CPU) and stream raw RGBA bytes
/// directly into `ffmpeg_bin` (`pipe:0`) with zero temporary files on disk.
///
/// # Arguments
/// - `specs`: Non-empty slice of sequential [`FigureSpec`] frames.
/// - `path`: Destination video file path.
/// - `format`: Target container [`AnimationFormat`].
/// - `fps`: Target video frame rate in frames per second.
/// - `dpi`: Rasterization resolution in dots per inch.
/// - `backend`: Raster backend string (`"cpu"`, `"wgpu-fast"`, or `"wgpu-quality"`).
/// - `ffmpeg_bin`: Executable name or path to `ffmpeg`.
/// - `codec`: Optional video codec override.
/// - `bitrate`: Optional target video bitrate string (e.g. `"4M"`).
/// - `extra_args`: Additional CLI arguments passed to `ffmpeg`.
///
/// # Examples
/// ```no_run
/// use plotato::{AnimationFormat, export_animation_ffmpeg_with_bin, subplots};
///
/// let mut fig = subplots(1, 1);
/// fig.axes(0).plot(&[0.0, 1.0, 2.0], &[0.2, 0.9, 0.5], Some("Pulse"));
/// export_animation_ffmpeg_with_bin(&[fig.into_spec()], "pulse.webm", AnimationFormat::Webm, 30.0, 120.0, "cpu", "ffmpeg", None, Some("2M"), &[]).unwrap();
/// ```
#[allow(clippy::too_many_arguments)]
pub fn export_animation_ffmpeg_with_bin(
    specs: &[FigureSpec],
    path: impl AsRef<Path>,
    format: AnimationFormat,
    fps: f64,
    dpi: f64,
    backend: &str,
    ffmpeg_bin: &str,
    codec: Option<&str>,
    bitrate: Option<&str>,
    extra_args: &[String],
) -> Result<(), PlotatoError> {
    validate_fps(fps)?;
    validate_dpi(dpi)?;
    if specs.is_empty() {
        return Err(PlotatoError::Animation(
            "cannot export animation with 0 frames".to_string(),
        ));
    }
    let kind = AnimationBackend::parse(backend)?;

    // Render frame 0 first to determine exact pixel dimensions before spawning ffmpeg
    let first_frame = match kind {
        AnimationBackend::Cpu => plotato_render_wgpu::render_rgba_cpu(&specs[0], dpi)?,
        AnimationBackend::WgpuFast => {
            #[cfg(feature = "wgpu")]
            {
                plotato_render_wgpu::render_rgba_with_options(&specs[0], &RenderOptions::fast(dpi))?
            }
            #[cfg(not(feature = "wgpu"))]
            {
                return Err(PlotatoError::Animation(
                    "animation backend 'wgpu-fast' requires the `wgpu` feature; enable `wgpu` or use backend 'cpu'".to_string(),
                ));
            }
        }
        AnimationBackend::WgpuQuality => {
            #[cfg(feature = "wgpu")]
            {
                plotato_render_wgpu::render_rgba_with_options(
                    &specs[0],
                    &RenderOptions::quality(dpi),
                )?
            }
            #[cfg(not(feature = "wgpu"))]
            {
                return Err(PlotatoError::Animation(
                    "animation backend 'wgpu-quality' requires the `wgpu` feature; enable `wgpu` or use backend 'cpu'".to_string(),
                ));
            }
        }
    };
    let width = first_frame.width;
    let height = first_frame.height;

    let mut child = spawn_ffmpeg_rgba_pipe(&FfmpegPipeConfig {
        ffmpeg_bin,
        width,
        height,
        fps,
        format,
        out_path: path.as_ref(),
        codec,
        bitrate,
        extra_args,
    })?;

    let mut stderr = child.stderr.take();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = String::new();
        if let Some(ref mut s) = stderr {
            let _ = s.read_to_string(&mut buf);
        }
        buf
    });

    let mut pipe_err: Option<std::io::Error> = None;
    let mut render_err: Option<PlotatoError> = None;

    if let Some(mut stdin) = child.stdin.take() {
        if let Err(err) = stdin.write_all(&first_frame.pixels) {
            pipe_err = Some(err);
        } else {
            let rest = &specs[1..];
            match kind {
                AnimationBackend::Cpu => {
                    // Render in parallel chunks of 8 to overlap CPU rasterization & ffmpeg encoding
                    for chunk in rest.chunks(8) {
                        let rendered: Result<Vec<RgbaImage>, PlotatoError> = chunk
                            .par_iter()
                            .map(|s| {
                                plotato_render_wgpu::render_rgba_cpu(s, dpi)
                                    .map_err(PlotatoError::Wgpu)
                            })
                            .collect();
                        match rendered {
                            Ok(imgs) => {
                                for img in imgs {
                                    if img.width != width || img.height != height {
                                        render_err = Some(PlotatoError::Animation(format!(
                                            "frame dimensions {}x{} do not match frame 0 {width}x{height}",
                                            img.width, img.height
                                        )));
                                        break;
                                    }
                                    if let Err(err) = stdin.write_all(&img.pixels) {
                                        pipe_err = Some(err);
                                        break;
                                    }
                                }
                            }
                            Err(err) => {
                                render_err = Some(err);
                                break;
                            }
                        }
                        if pipe_err.is_some() || render_err.is_some() {
                            break;
                        }
                    }
                }
                AnimationBackend::WgpuFast | AnimationBackend::WgpuQuality => {
                    #[cfg(feature = "wgpu")]
                    {
                        let opts = if kind == AnimationBackend::WgpuFast {
                            RenderOptions::fast(dpi)
                        } else {
                            RenderOptions::quality(dpi)
                        };
                        for spec in rest {
                            match plotato_render_wgpu::render_rgba_with_options(spec, &opts) {
                                Ok(img) => {
                                    if img.width != width || img.height != height {
                                        render_err = Some(PlotatoError::Animation(format!(
                                            "frame dimensions {}x{} do not match frame 0 {width}x{height}",
                                            img.width, img.height
                                        )));
                                        break;
                                    }
                                    if let Err(err) = stdin.write_all(&img.pixels) {
                                        pipe_err = Some(err);
                                        break;
                                    }
                                }
                                Err(err) => {
                                    render_err = Some(PlotatoError::Wgpu(err));
                                    break;
                                }
                            }
                        }
                    }
                    #[cfg(not(feature = "wgpu"))]
                    {
                        let _ = rest;
                    }
                }
            }
        }
        let _ = stdin.flush();
    }

    if let Some(err) = render_err {
        let _ = child.kill();
        let _ = child.wait();
        let _ = stderr_handle.join();
        return Err(err);
    }

    finish_ffmpeg_child(child, stderr_handle, pipe_err)
}

/// Render `specs` and save an animation to `path`, dispatching by file extension
/// (`.apng`, `.gif`, `.mp4`, `.webm`).
///
/// # Arguments
/// - `specs`: Non-empty slice of sequential [`FigureSpec`] frames.
/// - `path`: Output file path whose extension selects the animation format.
/// - `config`: [`AnimationConfig`] specifying DPI, FPS, loop count, and raster backend.
///
/// # Examples
/// ```no_run
/// use plotato::{AnimationConfig, FigureSpec, save_animation, subplots};
///
/// let frames: Vec<FigureSpec> = (0..12)
///     .map(|step| {
///         let phase = step as f64 * 0.25;
///         let x: Vec<f64> = (0..50).map(|i| i as f64 * 0.1).collect();
///         let y: Vec<f64> = x.iter().map(|t| (t + phase).sin()).collect();
///         let mut fig = subplots(1, 1);
///         fig.axes(0).plot(&x, &y, Some("Wave")).ylim(-1.2, 1.2);
///         fig.into_spec()
///     })
///     .collect();
/// save_animation(&frames, "wave.gif", &AnimationConfig::default()).unwrap();
/// ```
pub fn save_animation(
    specs: &[FigureSpec],
    path: impl AsRef<Path>,
    config: &AnimationConfig,
) -> Result<(), PlotatoError> {
    let path = path.as_ref();
    let format = AnimationFormat::from_path(path)?;
    let backend_name = match config.backend {
        AnimationBackend::Cpu => "cpu",
        AnimationBackend::WgpuFast => "wgpu-fast",
        AnimationBackend::WgpuQuality => "wgpu-quality",
    };

    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }

    match format {
        AnimationFormat::Apng => {
            let frames = render_animation_frames(specs, config.dpi, backend_name)?;
            let bytes = encode_apng(&frames, config.fps, config.loops)?;
            std::fs::write(path, bytes)?;
            Ok(())
        }
        AnimationFormat::Gif => {
            let frames = render_animation_frames(specs, config.dpi, backend_name)?;
            let bytes = encode_gif(&frames, config.fps, config.loops)?;
            std::fs::write(path, bytes)?;
            Ok(())
        }
        AnimationFormat::Mp4 | AnimationFormat::Webm => {
            export_animation_ffmpeg(specs, path, format, config.fps, config.dpi, backend_name)
        }
    }
}
