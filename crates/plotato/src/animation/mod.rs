//! Fast native Rust animation rendering and encoding (APNG, GIF89a, and zero-copy `ffmpeg` MP4/WebM).

mod export;
mod gif_encode;

pub use export::{
    export_animation_ffmpeg, export_animation_ffmpeg_with_bin, export_rgba_frames_ffmpeg_with_bin,
    render_animation_frames, save_animation,
};
pub use gif_encode::encode_gif;

use std::borrow::Cow;
use std::collections::HashMap;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};

use plotato_core::FigureSpec;
#[cfg(feature = "wgpu")]
use plotato_core::RenderOptions;
use plotato_render_wgpu::RgbaImage;
use rayon::prelude::*;

use crate::error::PlotatoError;

/// Supported native animation output formats.
///
/// Covers lossless animated PNG, palette-quantized GIF89a, and zero-copy
/// `ffmpeg`-piped H.264 MP4 and VP9 WebM containers.
///
/// # Examples
/// ```
/// use plotato::AnimationFormat;
///
/// let fmt = AnimationFormat::from_path("wave_propagation.apng").unwrap();
/// assert_eq!(fmt, AnimationFormat::Apng);
/// assert_eq!(AnimationFormat::from_extension("gif").unwrap(), AnimationFormat::Gif);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AnimationFormat {
    /// Animated PNG (lossless RGBA8 via `png` 0.18 `acTL`/`fcTL`/`fdAT`).
    Apng,
    /// Animated GIF89a (fast global-palette 256-color LZW with `NETSCAPE2.0` looping).
    Gif,
    /// H.264 MP4 streamed as zero-copy raw RGBA into `ffmpeg`.
    Mp4,
    /// VP9 WebM streamed as zero-copy raw RGBA into `ffmpeg`.
    Webm,
}

impl AnimationFormat {
    /// Infer an [`AnimationFormat`] from a file path extension.
    ///
    /// # Arguments
    /// - `path`: Output file path whose extension is inspected (`.apng`, `.gif`, `.mp4`, `.webm`).
    ///
    /// # Examples
    /// ```
    /// use plotato::AnimationFormat;
    ///
    /// let mp4 = AnimationFormat::from_path("simulation.mp4").unwrap();
    /// let gif = AnimationFormat::from_path("simulation.gif").unwrap();
    /// assert_eq!((mp4, gif), (AnimationFormat::Mp4, AnimationFormat::Gif));
    /// ```
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, PlotatoError> {
        let ext = path
            .as_ref()
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        Self::from_extension(&ext)
    }

    /// Parse an [`AnimationFormat`] from an extension string (with or without leading `.`).
    ///
    /// # Arguments
    /// - `ext`: File extension string such as `"apng"`, `"gif"`, `"mp4"`, or `"webm"`.
    ///
    /// # Examples
    /// ```
    /// use plotato::AnimationFormat;
    ///
    /// let fmt_a = AnimationFormat::from_extension(".apng").unwrap();
    /// let fmt_b = AnimationFormat::from_extension("webm").unwrap();
    /// assert_eq!((fmt_a, fmt_b), (AnimationFormat::Apng, AnimationFormat::Webm));
    /// ```
    pub fn from_extension(ext: &str) -> Result<Self, PlotatoError> {
        match ext
            .trim()
            .trim_start_matches('.')
            .to_ascii_lowercase()
            .as_str()
        {
            "apng" | "png" => Ok(Self::Apng),
            "gif" => Ok(Self::Gif),
            "mp4" | "m4v" | "mov" | "mkv" | "avi" => Ok(Self::Mp4),
            "webm" => Ok(Self::Webm),
            other => Err(PlotatoError::UnsupportedFormat(format!(
                "unsupported animation format `.{other}` (expected .apng, .gif, .mp4, or .webm)"
            ))),
        }
    }
}

/// Raster backend used when rendering animation frames.
///
/// Defaults to [`AnimationBackend::Cpu`] for deterministic multi-core frame rendering.
///
/// # Examples
/// ```
/// use plotato::AnimationBackend;
///
/// let backend = AnimationBackend::parse("cpu").unwrap();
/// assert_eq!(backend, AnimationBackend::Cpu);
/// assert_eq!(AnimationBackend::default(), AnimationBackend::Cpu);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AnimationBackend {
    /// Pure-Rust CPU rasterizer (automatically uses `cpu_direct` fast path + `rayon` parallelism).
    #[default]
    Cpu,
    /// Hardware `wgpu` fast pipeline (1x analytical SDF AA).
    WgpuFast,
    /// Hardware `wgpu` quality pipeline (4x MSAA).
    WgpuQuality,
}

impl AnimationBackend {
    /// Parse a backend name string (`"cpu"`, `"wgpu"`, `"wgpu-fast"`, `"wgpu-quality"`, `"auto"`).
    ///
    /// # Arguments
    /// - `name`: Case-insensitive raster backend identifier.
    ///
    /// # Examples
    /// ```
    /// use plotato::AnimationBackend;
    ///
    /// let cpu = AnimationBackend::parse("cpu").unwrap();
    /// let auto = AnimationBackend::parse("auto").unwrap();
    /// assert_eq!(cpu, auto);
    /// ```
    pub fn parse(name: &str) -> Result<Self, PlotatoError> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | "cpu" | "auto" => Ok(Self::Cpu),
            "wgpu" | "wgpu-fast" | "gpu" | "fast" => Ok(Self::WgpuFast),
            "wgpu-quality" | "quality" => Ok(Self::WgpuQuality),
            other => Err(PlotatoError::Animation(format!(
                "unknown animation backend {other:?}; expected 'cpu', 'wgpu', 'wgpu-fast', or 'wgpu-quality'"
            ))),
        }
    }
}

/// Configuration for native animation rendering and encoding.
///
/// Controls output resolution (`dpi`), frame rate (`fps`), loop count (`loops`),
/// and rasterizer selection (`backend`).
///
/// # Examples
/// ```
/// use plotato::{AnimationBackend, AnimationConfig};
///
/// let cfg = AnimationConfig { dpi: 120.0, fps: 24.0, loops: 0, backend: AnimationBackend::Cpu };
/// assert_eq!(cfg.fps, 24.0);
/// assert_eq!(cfg.loops, 0);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct AnimationConfig {
    /// Rasterization resolution in dots per inch for each animation frame.
    pub dpi: f64,
    /// Target playback frame rate in frames per second.
    pub fps: f64,
    /// Number of animation loops (`0` = infinite loop).
    pub loops: u32,
    /// Raster backend used to render each frame ([`AnimationBackend::Cpu`], `WgpuFast`, or `WgpuQuality`).
    pub backend: AnimationBackend,
}

impl Default for AnimationConfig {
    fn default() -> Self {
        Self {
            dpi: 144.0,
            fps: 30.0,
            loops: 0,
            backend: AnimationBackend::Cpu,
        }
    }
}

pub(super) fn validate_fps(fps: f64) -> Result<(), PlotatoError> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(PlotatoError::Animation(format!(
            "fps must be positive and finite, got {fps}"
        )));
    }
    Ok(())
}

pub(super) fn validate_dpi(dpi: f64) -> Result<(), PlotatoError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PlotatoError::Animation(format!(
            "dpi must be positive and finite, got {dpi}"
        )));
    }
    Ok(())
}

pub(super) fn validate_frames(frames: &[RgbaImage]) -> Result<(u32, u32), PlotatoError> {
    if frames.is_empty() {
        return Err(PlotatoError::Animation(
            "cannot encode animation with 0 frames".to_string(),
        ));
    }
    let width = frames[0].width;
    let height = frames[0].height;
    if width == 0 || height == 0 {
        return Err(PlotatoError::Animation(format!(
            "invalid frame dimensions {width}x{height}"
        )));
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| PlotatoError::Animation("frame dimensions overflow".to_string()))?;

    for (idx, frame) in frames.iter().enumerate() {
        if frame.width != width || frame.height != height {
            return Err(PlotatoError::Animation(format!(
                "frame {idx} dimensions {}x{} do not match frame 0 dimensions {width}x{height}",
                frame.width, frame.height
            )));
        }
        if frame.pixels.len() != expected {
            return Err(PlotatoError::Animation(format!(
                "frame {idx} pixel buffer length {} != expected {expected} ({width}x{height}x4)",
                frame.pixels.len()
            )));
        }
    }
    Ok((width, height))
}

pub(super) fn apng_frame_delay(fps: f64) -> Result<(u16, u16), PlotatoError> {
    validate_fps(fps)?;
    let min_fps = 1.0 / f64::from(u16::MAX);
    let max_fps = f64::from(u16::MAX);
    if fps < min_fps || fps > max_fps {
        return Err(PlotatoError::Animation(format!(
            "fps {fps} is outside APNG representable range [{min_fps:.6}, {max_fps:.0}]"
        )));
    }

    let target = 1.0 / fps;
    let max_u = u64::from(u16::MAX);

    // Continued-fraction best rational approximation num / den ≈ 1 / fps with 1 <= num, den <= 65535.
    let mut best_num: u64 = 1;
    let mut best_den: u64 = 1;
    let mut best_err: f64 = f64::INFINITY;

    let mut consider = |n: u64, d: u64| -> f64 {
        if (1..=max_u).contains(&n) && (1..=max_u).contains(&d) {
            let approx = (n as f64) / (d as f64);
            let rel_err = (approx - target).abs() / target;
            if rel_err < best_err {
                best_err = rel_err;
                best_num = n;
                best_den = d;
            }
        }
        best_err
    };

    let mut x = target;
    let (mut p_prev, mut q_prev): (u64, u64) = (0, 1);
    let (mut p_curr, mut q_curr): (u64, u64) = (1, 0);

    for _ in 0..64 {
        let a = x.floor();
        if !a.is_finite() || a < 0.0 || a > (max_u as f64) * 2.0 {
            break;
        }
        let a_u = a as u64;
        let p_next = a_u.saturating_mul(p_curr).saturating_add(p_prev);
        let q_next = a_u.saturating_mul(q_curr).saturating_add(q_prev);

        if p_next > max_u || q_next > max_u {
            // Check largest valid semiconvergent (k * p_curr + p_prev) / (k * q_curr + q_prev)
            let k_p = max_u
                .saturating_sub(p_prev)
                .checked_div(p_curr)
                .unwrap_or(max_u);
            let k_q = max_u
                .saturating_sub(q_prev)
                .checked_div(q_curr)
                .unwrap_or(max_u);
            let k = k_p.min(k_q);
            if k > 0 {
                consider(
                    k.saturating_mul(p_curr).saturating_add(p_prev),
                    k.saturating_mul(q_curr).saturating_add(q_prev),
                );
            }
            break;
        }

        let cur_err = consider(p_next, q_next);
        p_prev = p_curr;
        q_prev = q_curr;
        p_curr = p_next;
        q_curr = q_next;

        let rem = x - a;
        if rem <= 1e-12 || cur_err <= 1e-12 {
            break;
        }
        x = 1.0 / rem;
    }

    Ok((best_num as u16, best_den as u16))
}

/// Encode a sequence of identically sized `RgbaImage` frames into APNG bytes using `png` 0.18.
///
/// `loops` specifies total plays: `0` = infinite loop, `1` = play once (no repeat),
/// `k >= 2` = play `k` times total.
///
/// # Arguments
/// - `frames`: Non-empty slice of identically sized RGBA8 frames.
/// - `fps`: Target playback speed in frames per second (must be finite and positive).
/// - `loops`: Total playback loop count (`0` for infinite looping).
///
/// # Examples
/// ```
/// use plotato::{encode_apng, render_animation_frames, subplots};
///
/// let specs: Vec<_> = [0.0_f64, 1.0].iter().map(|&p| {
///     let mut fig = subplots(1, 1);
///     fig.axes(0).plot(&[0.0, 1.0, 2.0], &[p, p + 0.5, p + 0.2], None);
///     fig.into_spec()
/// }).collect();
/// let frames = render_animation_frames(&specs, 72.0, "cpu").unwrap();
/// let bytes = encode_apng(&frames, 12.0, 0).unwrap();
/// assert!(bytes.starts_with(b"\x89PNG"));
/// ```
pub fn encode_apng(frames: &[RgbaImage], fps: f64, loops: u32) -> Result<Vec<u8>, PlotatoError> {
    let (delay_num, delay_den) = apng_frame_delay(fps)?;
    let (width, height) = validate_frames(frames)?;
    let num_frames = u32::try_from(frames.len())
        .map_err(|_| PlotatoError::Animation("too many frames for APNG".to_string()))?;

    let est_cap = ((width as usize * height as usize) / 2)
        .saturating_mul(frames.len().min(16))
        .max(4096);
    let mut out = Vec::with_capacity(est_cap);

    {
        let mut encoder = png::Encoder::new(&mut out, width, height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        encoder
            .set_animated(num_frames, loops)
            .map_err(|e| PlotatoError::Animation(format!("failed to configure APNG: {e}")))?;
        encoder
            .set_frame_delay(delay_num, delay_den)
            .map_err(|e| PlotatoError::Animation(format!("failed to set APNG frame delay: {e}")))?;

        let mut writer = encoder
            .write_header()
            .map_err(|e| PlotatoError::Animation(format!("failed to write APNG header: {e}")))?;

        for (idx, frame) in frames.iter().enumerate() {
            writer.write_image_data(&frame.pixels).map_err(|e| {
                PlotatoError::Animation(format!("failed to write APNG frame {idx}: {e}"))
            })?;
        }
        writer
            .finish()
            .map_err(|e| PlotatoError::Animation(format!("failed to finish APNG stream: {e}")))?;
    }

    Ok(out)
}

#[cfg(test)]
mod tests;
