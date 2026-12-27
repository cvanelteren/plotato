//! Fast native Rust animation rendering and encoding (APNG, GIF89a, and zero-copy `ffmpeg` MP4/WebM).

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

fn validate_fps(fps: f64) -> Result<(), PlotatoError> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(PlotatoError::Animation(format!(
            "fps must be positive and finite, got {fps}"
        )));
    }
    Ok(())
}

fn validate_dpi(dpi: f64) -> Result<(), PlotatoError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(PlotatoError::Animation(format!(
            "dpi must be positive and finite, got {dpi}"
        )));
    }
    Ok(())
}

fn validate_frames(frames: &[RgbaImage]) -> Result<(u32, u32), PlotatoError> {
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

fn apng_frame_delay(fps: f64) -> Result<(u16, u16), PlotatoError> {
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

/// Pixel-to-palette lookup strategy for GIF89a encoding.
enum GifColorLookup {
    /// Lossless exact 24-bit RGB -> palette index map when all frames fit in <= 256 (or 255) colors.
    Exact(HashMap<u32, u8>),
    /// Fast 32x32x32 (5-bit/channel) RGB lookup table used only on palette overflow (>256 colors).
    Lut5(Vec<u8>),
}

/// Global 256-color GIF89a palette covering every pixel of every frame.
struct GlobalGifPalette {
    /// Flat RGB palette bytes `[r0, g0, b0, r1, g1, b1, ...]` (up to 256 * 3 bytes).
    palette: Vec<u8>,
    lookup: GifColorLookup,
    /// Optional palette index reserved for transparent pixels (`alpha < 128`).
    transparent_idx: Option<u8>,
}

struct FrameScanSummary {
    has_transparency: bool,
    exact_overflow: bool,
    exact_colors: Vec<(u32, u32)>,
}

fn scan_frame_exact(frame: &RgbaImage) -> FrameScanSummary {
    let mut has_transparency = false;
    let mut exact_overflow = false;
    let mut counts: HashMap<u32, u32> = HashMap::with_capacity(64);
    let mut last_rgb: u32 = u32::MAX;
    let mut last_run: u32 = 0;

    for chunk in frame.pixels.as_chunks::<4>().0 {
        if chunk[3] < 128 {
            has_transparency = true;
            continue;
        }
        if exact_overflow {
            continue;
        }
        let rgb = ((chunk[0] as u32) << 16) | ((chunk[1] as u32) << 8) | (chunk[2] as u32);
        if rgb == last_rgb {
            last_run = last_run.saturating_add(1);
            continue;
        }
        if last_rgb != u32::MAX {
            let e = counts.entry(last_rgb).or_insert(0);
            *e = e.saturating_add(last_run);
        }
        last_rgb = rgb;
        last_run = 1;
        if !counts.contains_key(&rgb) && counts.len() >= 256 {
            exact_overflow = true;
        }
    }
    if !exact_overflow && last_rgb != u32::MAX {
        let e = counts.entry(last_rgb).or_insert(0);
        *e = e.saturating_add(last_run);
        if counts.len() > 256 {
            exact_overflow = true;
        }
    }

    FrameScanSummary {
        has_transparency,
        exact_overflow,
        exact_colors: if exact_overflow {
            Vec::new()
        } else {
            counts.into_iter().collect()
        },
    }
}

fn build_global_gif_palette(frames: &[RgbaImage]) -> GlobalGifPalette {
    // 1. Scan EVERY pixel of EVERY frame in parallel for transparency and exact unique colors.
    let scans: Vec<FrameScanSummary> = frames.par_iter().map(scan_frame_exact).collect();
    let has_transparency = scans.iter().any(|s| s.has_transparency);
    let max_opaque = if has_transparency { 255usize } else { 256usize };

    let mut exact_overflow = scans.iter().any(|s| s.exact_overflow);
    let mut merged_exact: HashMap<u32, u64> = HashMap::with_capacity(256);
    if !exact_overflow {
        'merge: for s in &scans {
            for &(rgb, cnt) in &s.exact_colors {
                let entry = merged_exact.entry(rgb).or_insert(0);
                *entry = entry.saturating_add(u64::from(cnt));
                if merged_exact.len() > max_opaque {
                    exact_overflow = true;
                    break 'merge;
                }
            }
        }
    }

    // 2. Exact lossless palette mode when all unique opaque colors across ALL frames fit!
    if !exact_overflow {
        let mut sorted: Vec<(u32, u64)> = merged_exact.into_iter().collect();
        sorted.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut colors: Vec<[u8; 3]> =
            Vec::with_capacity(sorted.len() + usize::from(has_transparency));
        let mut exact_map: HashMap<u32, u8> = HashMap::with_capacity(sorted.len());
        for (rgb, _) in sorted {
            let idx = colors.len() as u8;
            colors.push([
                ((rgb >> 16) & 0xff) as u8,
                ((rgb >> 8) & 0xff) as u8,
                (rgb & 0xff) as u8,
            ]);
            exact_map.insert(rgb, idx);
        }
        if colors.is_empty() {
            colors.push([255, 255, 255]);
        }
        let transparent_idx = if has_transparency {
            let idx = colors.len() as u8;
            colors.push([0, 0, 0]);
            Some(idx)
        } else {
            None
        };
        let mut palette = Vec::with_capacity(colors.len() * 3);
        for c in &colors {
            palette.extend_from_slice(c);
        }
        return GlobalGifPalette {
            palette,
            lookup: GifColorLookup::Exact(exact_map),
            transparent_idx,
        };
    }

    // 3. Overflow mode (>256 opaque colors): accumulate exact 5-bit RGB histogram across EVERY pixel of EVERY frame.
    let hist: Vec<u64> = frames
        .par_iter()
        .fold(
            || vec![0u64; 32 * 32 * 32],
            |mut local, frame| {
                let mut last_key = usize::MAX;
                let mut last_run = 0u64;
                for chunk in frame.pixels.as_chunks::<4>().0 {
                    if chunk[3] < 128 {
                        continue;
                    }
                    let key = (((chunk[0] >> 3) as usize) << 10)
                        | (((chunk[1] >> 3) as usize) << 5)
                        | ((chunk[2] >> 3) as usize);
                    if key == last_key {
                        last_run += 1;
                    } else {
                        if last_key != usize::MAX {
                            local[last_key] = local[last_key].saturating_add(last_run);
                        }
                        last_key = key;
                        last_run = 1;
                    }
                }
                if last_key != usize::MAX {
                    local[last_key] = local[last_key].saturating_add(last_run);
                }
                local
            },
        )
        .reduce(
            || vec![0u64; 32 * 32 * 32],
            |mut acc, part| {
                for (a, p) in acc.iter_mut().zip(part.iter()) {
                    *a = a.saturating_add(*p);
                }
                acc
            },
        );

    #[derive(Clone, Copy)]
    struct Bin {
        r: u8,
        g: u8,
        b: u8,
        count: u64,
    }

    let mut bins: Vec<Bin> = Vec::with_capacity(4096);
    for (idx, &count) in hist.iter().enumerate() {
        if count > 0 {
            let r5 = ((idx >> 10) & 31) as u8;
            let g5 = ((idx >> 5) & 31) as u8;
            let b5 = (idx & 31) as u8;
            bins.push(Bin {
                r: (r5 << 3) | (r5 >> 2),
                g: (g5 << 3) | (g5 >> 2),
                b: (b5 << 3) | (b5 >> 2),
                count,
            });
        }
    }

    let mut colors: Vec<[u8; 3]> = Vec::with_capacity(256);
    if bins.is_empty() {
        colors.push([255, 255, 255]);
    } else if bins.len() <= max_opaque {
        for bin in bins {
            colors.push([bin.r, bin.g, bin.b]);
        }
    } else {
        let mut boxes: Vec<Vec<Bin>> = vec![bins];
        while boxes.len() < max_opaque {
            let mut best_i = None;
            let mut best_score: u128 = 0;
            let mut best_axis = 0u8;

            for (bi, b) in boxes.iter().enumerate() {
                if b.len() < 2 {
                    continue;
                }
                let (mut rmin, mut rmax) = (255u8, 0u8);
                let (mut gmin, mut gmax) = (255u8, 0u8);
                let (mut bmin, mut bmax) = (255u8, 0u8);
                let mut weight: u128 = 0;
                for item in b {
                    rmin = rmin.min(item.r);
                    rmax = rmax.max(item.r);
                    gmin = gmin.min(item.g);
                    gmax = gmax.max(item.g);
                    bmin = bmin.min(item.b);
                    bmax = bmax.max(item.b);
                    weight = weight.saturating_add(u128::from(item.count));
                }
                let dr = rmax - rmin;
                let dg = gmax - gmin;
                let db = bmax - bmin;
                let (axis, range) = if dr >= dg && dr >= db {
                    (0u8, dr)
                } else if dg >= db {
                    (1u8, dg)
                } else {
                    (2u8, db)
                };
                if range == 0 {
                    continue;
                }
                let score = u128::from(range) * weight.max(1);
                if score > best_score {
                    best_score = score;
                    best_i = Some(bi);
                    best_axis = axis;
                }
            }

            let Some(bi) = best_i else {
                break;
            };
            let mut target = boxes.swap_remove(bi);
            match best_axis {
                0 => target.sort_unstable_by_key(|x| x.r),
                1 => target.sort_unstable_by_key(|x| x.g),
                _ => target.sort_unstable_by_key(|x| x.b),
            }
            let total_w: u128 = target.iter().map(|x| u128::from(x.count)).sum();
            let half_w = total_w / 2;
            let mut acc = 0u128;
            let mut split = 1usize;
            for (i, item) in target.iter().enumerate() {
                acc += u128::from(item.count);
                if acc >= half_w {
                    split = (i + 1).clamp(1, target.len() - 1);
                    break;
                }
            }
            let right = target.split_off(split);
            boxes.push(target);
            boxes.push(right);
        }

        for b in boxes {
            let (mut sr, mut sg, mut sb, mut sw) = (0u128, 0u128, 0u128, 0u128);
            for item in b {
                let w = u128::from(item.count);
                sr += u128::from(item.r) * w;
                sg += u128::from(item.g) * w;
                sb += u128::from(item.b) * w;
                sw += w;
            }
            if let Some(r) = (sr + sw / 2).checked_div(sw) {
                colors.push([
                    r as u8,
                    ((sg + sw / 2) / sw) as u8,
                    ((sb + sw / 2) / sw) as u8,
                ]);
            }
        }
    }

    if colors.is_empty() {
        colors.push([255, 255, 255]);
    }

    let transparent_idx = if has_transparency {
        let idx = colors.len().min(255) as u8;
        if colors.len() < 256 {
            colors.push([0, 0, 0]);
        }
        Some(idx)
    } else {
        None
    };

    let opaque_count = if let Some(ti) = transparent_idx {
        ti as usize
    } else {
        colors.len()
    };

    let mut palette = Vec::with_capacity(colors.len() * 3);
    for c in &colors {
        palette.extend_from_slice(c);
    }

    // Build 32x32x32 LUT for O(1) per-pixel quantization across all frames
    let mut lut = vec![0u8; 32 * 32 * 32];
    for r5 in 0..32usize {
        let r = ((r5 << 3) | (r5 >> 2)) as i32;
        for g5 in 0..32usize {
            let g = ((g5 << 3) | (g5 >> 2)) as i32;
            for b5 in 0..32usize {
                let b = ((b5 << 3) | (b5 >> 2)) as i32;
                let mut best_idx = 0u8;
                let mut best_d = i32::MAX;
                for (ci, c) in colors[..opaque_count.max(1)].iter().enumerate() {
                    let dr = r - i32::from(c[0]);
                    let dg = g - i32::from(c[1]);
                    let db = b - i32::from(c[2]);
                    let d = dr * dr + dg * dg + db * db;
                    if d < best_d {
                        best_d = d;
                        best_idx = ci as u8;
                        if d == 0 {
                            break;
                        }
                    }
                }
                lut[(r5 << 10) | (g5 << 5) | b5] = best_idx;
            }
        }
    }

    GlobalGifPalette {
        palette,
        lookup: GifColorLookup::Lut5(lut),
        transparent_idx,
    }
}

/// Encode a sequence of identically sized `RgbaImage` frames into standard GIF89a bytes.
///
/// `loops` specifies total plays (matching APNG `num_plays`):
/// - `0`: infinite loop (`NETSCAPE2.0` repeat = infinite)
/// - `1`: play once / no repeat (no `NETSCAPE2.0` loop extension emitted)
/// - `k >= 2`: play `k` times total (`NETSCAPE2.0` repeat = `k - 1` additional repeats)
///
/// # Arguments
/// - `frames`: Non-empty slice of identically sized RGBA8 frames.
/// - `fps`: Target playback speed in frames per second (must be finite and positive).
/// - `loops`: Total playback loop count (`0` for infinite looping).
///
/// # Examples
/// ```
/// use plotato::{encode_gif, render_animation_frames, subplots};
///
/// let specs: Vec<_> = [0.0_f64, 1.0].iter().map(|&p| {
///     let mut fig = subplots(1, 1);
///     fig.axes(0).plot(&[0.0, 1.0, 2.0], &[p, p + 0.4, p + 0.1], None);
///     fig.into_spec()
/// }).collect();
/// let frames = render_animation_frames(&specs, 72.0, "cpu").unwrap();
/// let bytes = encode_gif(&frames, 10.0, 0).unwrap();
/// assert!(bytes.starts_with(b"GIF89a"));
/// ```
pub fn encode_gif(frames: &[RgbaImage], fps: f64, loops: u32) -> Result<Vec<u8>, PlotatoError> {
    validate_fps(fps)?;
    let (width, height) = validate_frames(frames)?;
    let w16 = u16::try_from(width)
        .map_err(|_| PlotatoError::Animation(format!("GIF width {width} exceeds 65535 maximum")))?;
    let h16 = u16::try_from(height).map_err(|_| {
        PlotatoError::Animation(format!("GIF height {height} exceeds 65535 maximum"))
    })?;

    let delay_cs = ((100.0 / fps).round() as u32).clamp(1, u32::from(u16::MAX)) as u16;
    let gp = build_global_gif_palette(frames);
    let n_pix = (width as usize) * (height as usize);

    // Map all frames to palette indices in parallel via rayon
    let indexed_frames: Vec<Vec<u8>> = frames
        .par_iter()
        .map(|frame| {
            let mut buf = Vec::with_capacity(n_pix);
            let transp = gp.transparent_idx;
            match &gp.lookup {
                GifColorLookup::Exact(exact_map) => {
                    let mut last_rgb = u32::MAX;
                    let mut last_idx = 0u8;
                    for chunk in frame.pixels.as_chunks::<4>().0 {
                        if let Some(ti) = transp
                            && chunk[3] < 128
                        {
                            buf.push(ti);
                        } else {
                            let rgb = ((chunk[0] as u32) << 16)
                                | ((chunk[1] as u32) << 8)
                                | (chunk[2] as u32);
                            if rgb != last_rgb {
                                last_rgb = rgb;
                                last_idx = *exact_map.get(&rgb).unwrap_or(&0);
                            }
                            buf.push(last_idx);
                        }
                    }
                }
                GifColorLookup::Lut5(lut) => {
                    for chunk in frame.pixels.as_chunks::<4>().0 {
                        if let Some(ti) = transp
                            && chunk[3] < 128
                        {
                            buf.push(ti);
                        } else {
                            let key = (((chunk[0] >> 3) as usize) << 10)
                                | (((chunk[1] >> 3) as usize) << 5)
                                | ((chunk[2] >> 3) as usize);
                            buf.push(lut[key]);
                        }
                    }
                }
            }
            buf
        })
        .collect();

    let dispose = if gp.transparent_idx.is_some() {
        gif::DisposalMethod::Background
    } else {
        gif::DisposalMethod::Keep
    };

    let mut out = Vec::with_capacity((n_pix / 4).saturating_mul(frames.len().min(16)).max(4096));
    {
        let mut encoder = gif::Encoder::new(&mut out, w16, h16, &gp.palette).map_err(|e| {
            PlotatoError::Animation(format!("failed to initialize GIF encoder: {e}"))
        })?;
        if loops == 0 {
            encoder
                .set_repeat(gif::Repeat::Infinite)
                .map_err(|e| PlotatoError::Animation(format!("failed to set GIF repeat: {e}")))?;
        } else if loops >= 2 {
            let repeats = (loops - 1).min(u32::from(u16::MAX)) as u16;
            encoder
                .set_repeat(gif::Repeat::Finite(repeats))
                .map_err(|e| PlotatoError::Animation(format!("failed to set GIF repeat: {e}")))?;
        }

        for (idx, buf) in indexed_frames.iter().enumerate() {
            let frame = gif::Frame {
                delay: delay_cs,
                dispose,
                transparent: gp.transparent_idx,
                needs_user_input: false,
                top: 0,
                left: 0,
                width: w16,
                height: h16,
                interlaced: false,
                palette: None,
                buffer: Cow::Borrowed(buf.as_slice()),
            };
            encoder.write_frame(&frame).map_err(|e| {
                PlotatoError::Animation(format!("failed to write GIF frame {idx}: {e}"))
            })?;
        }
    }

    Ok(out)
}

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

#[allow(clippy::too_many_arguments)]
fn spawn_ffmpeg_rgba_pipe(
    ffmpeg_bin: &str,
    width: u32,
    height: u32,
    fps: f64,
    format: AnimationFormat,
    out_path: &Path,
    codec: Option<&str>,
    bitrate: Option<&str>,
    extra_args: &[String],
) -> Result<std::process::Child, PlotatoError> {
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
    let mut child = spawn_ffmpeg_rgba_pipe(
        ffmpeg_bin,
        width,
        height,
        fps,
        format,
        path.as_ref(),
        codec,
        bitrate,
        extra_args,
    )?;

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

    let mut child = spawn_ffmpeg_rgba_pipe(
        ffmpeg_bin,
        width,
        height,
        fps,
        format,
        path.as_ref(),
        codec,
        bitrate,
        extra_args,
    )?;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subplots;

    fn solid_frame(w: u32, h: u32, rgba: [u8; 4]) -> RgbaImage {
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            pixels.extend_from_slice(&rgba);
        }
        RgbaImage {
            width: w,
            height: h,
            pixels,
        }
    }

    #[test]
    fn encode_apng_produces_valid_actl_fctl_and_frames() {
        let frames = vec![
            solid_frame(16, 12, [220, 40, 40, 255]),
            solid_frame(16, 12, [40, 180, 60, 255]),
            solid_frame(16, 12, [40, 80, 220, 255]),
        ];
        let bytes = encode_apng(&frames, 24.0, 0).expect("encode_apng");
        assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
        assert!(bytes.windows(4).any(|w| w == b"acTL"), "missing acTL chunk");
        assert!(bytes.windows(4).any(|w| w == b"fcTL"), "missing fcTL chunk");
        assert!(bytes.windows(4).any(|w| w == b"fdAT"), "missing fdAT chunk");

        let decoder = png::Decoder::new(std::io::Cursor::new(&bytes));
        let reader = decoder.read_info().expect("decode APNG header");
        let info = reader.info();
        assert_eq!(info.width, 16);
        assert_eq!(info.height, 12);
        let ac = info.animation_control.expect("animation_control present");
        assert_eq!(ac.num_frames, 3);
        assert_eq!(ac.num_plays, 0);
    }

    #[test]
    fn encode_gif_produces_valid_gif89a_with_netscape_loop_and_decodes() {
        let frames = vec![
            solid_frame(20, 14, [255, 255, 255, 255]),
            solid_frame(20, 14, [30, 100, 200, 255]),
            solid_frame(20, 14, [200, 60, 40, 255]),
        ];
        let bytes = encode_gif(&frames, 20.0, 0).expect("encode_gif");
        assert!(bytes.starts_with(b"GIF89a"));
        assert!(
            bytes.windows(11).any(|w| w == b"NETSCAPE2.0"),
            "missing NETSCAPE2.0 loop extension"
        );

        let mut opts = gif::DecodeOptions::new();
        opts.set_color_output(gif::ColorOutput::RGBA);
        let mut decoder = opts
            .read_info(std::io::Cursor::new(&bytes))
            .expect("decode GIF header");
        assert_eq!(decoder.width(), 20);
        assert_eq!(decoder.height(), 14);
        let mut decoded = Vec::new();
        while let Some(fr) = decoder.read_next_frame().expect("read GIF frame") {
            assert_eq!(fr.delay, 5); // 100 / 20fps = 5 cs
            decoded.push(fr.buffer.to_vec());
        }
        assert_eq!(decoded.len(), 3);
        assert_ne!(decoded[0], decoded[1]);
        assert_ne!(decoded[1], decoded[2]);
    }

    #[test]
    fn animation_validation_rejects_mismatched_dimensions_and_bad_fps() {
        let f1 = solid_frame(16, 12, [10, 20, 30, 255]);
        let f2 = solid_frame(18, 12, [10, 20, 30, 255]);
        assert!(encode_apng(&[], 30.0, 0).is_err());
        assert!(encode_gif(&[], 30.0, 0).is_err());
        assert!(encode_apng(std::slice::from_ref(&f1), 0.0, 0).is_err());
        assert!(encode_apng(std::slice::from_ref(&f1), -5.0, 0).is_err());
        assert!(encode_gif(std::slice::from_ref(&f1), f64::NAN, 0).is_err());
        assert!(encode_apng(&[f1.clone(), f2.clone()], 24.0, 0).is_err());
        assert!(encode_gif(&[f1, f2], 24.0, 0).is_err());
    }

    #[test]
    fn render_animation_frames_cpu_produces_distinct_frames() {
        let mut specs = Vec::new();
        for k in 0..4 {
            let mut fig = subplots(1, 1);
            fig.size_in(3.0, 2.0);
            let phase = (k as f64) * 0.8;
            let xs: Vec<f64> = (0..25).map(|i| i as f64 * 0.25).collect();
            let ys: Vec<f64> = xs.iter().map(|&x| (x + phase).sin()).collect();
            fig.axes(0)
                .plot(&xs, &ys, Some("Wave"))
                .xlim(0.0, 6.0)
                .ylim(-1.2, 1.2)
                .title(format!("Frame {k}"));
            specs.push(fig.into_spec());
        }
        let frames = render_animation_frames(&specs, 72.0, "cpu").expect("render cpu frames");
        assert_eq!(frames.len(), 4);
        assert!(frames[0].width > 50 && frames[0].height > 50);
        assert_ne!(frames[0].pixels, frames[1].pixels);
        assert_ne!(frames[1].pixels, frames[2].pixels);

        let apng = encode_apng(&frames, 15.0, 0).expect("apng from rendered frames");
        assert_eq!(&apng[..8], b"\x89PNG\r\n\x1a\n");

        let gif_bytes = encode_gif(&frames, 15.0, 0).expect("gif from rendered frames");
        assert!(gif_bytes.starts_with(b"GIF89a"));
    }

    #[test]
    fn gif_preserves_frame7_transparency_single_pixel_and_exact_dark_shades() {
        // 1. Nine 8x8 white frames with frame 7 red + 1 transparent pixel
        let mut frames = vec![solid_frame(8, 8, [255, 255, 255, 255]); 9];
        frames[7] = solid_frame(8, 8, [220, 20, 30, 255]);
        frames[7].pixels[0] = 0;
        frames[7].pixels[1] = 0;
        frames[7].pixels[2] = 0;
        frames[7].pixels[3] = 0; // transparent pixel at (0, 0)

        let bytes = encode_gif(&frames, 10.0, 1).expect("encode_gif");
        // loops=1 (play once) must NOT emit NETSCAPE2.0 loop extension
        assert!(!bytes.windows(11).any(|w| w == b"NETSCAPE2.0"));

        let mut opts = gif::DecodeOptions::new();
        opts.set_color_output(gif::ColorOutput::RGBA);
        let mut dec = opts.read_info(std::io::Cursor::new(&bytes)).unwrap();
        let mut decoded = Vec::new();
        while let Some(fr) = dec.read_next_frame().unwrap() {
            decoded.push(fr.buffer.to_vec());
        }
        assert_eq!(decoded.len(), 9);
        // Frame 7 pixel (0,0) is transparent, pixel (1,0) is exact red [220, 20, 30, 255]
        assert_eq!(decoded[7][3], 0);
        assert_eq!(&decoded[7][4..8], &[220, 20, 30, 255]);

        // 2. Single black pixel at (1, 1) in 128x128 white image
        let mut f_single = solid_frame(128, 128, [255, 255, 255, 255]);
        let off = (128 + 1) * 4;
        f_single.pixels[off..off + 4].copy_from_slice(&[0, 0, 0, 255]);
        let bytes2 = encode_gif(&[f_single], 10.0, 0).expect("encode single pixel");
        let mut opts2 = gif::DecodeOptions::new();
        opts2.set_color_output(gif::ColorOutput::RGBA);
        let mut dec2 = opts2.read_info(std::io::Cursor::new(&bytes2)).unwrap();
        let fr2 = dec2.read_next_frame().unwrap().unwrap();
        assert_eq!(&fr2.buffer[off..off + 4], &[0, 0, 0, 255]);

        // 3. Distinct #000000 and #070707 preserved exactly (never collapsed by 5-bit LUT)
        let mut f_shades = solid_frame(4, 1, [255, 255, 255, 255]);
        f_shades.pixels[0..4].copy_from_slice(&[0, 0, 0, 255]);
        f_shades.pixels[4..8].copy_from_slice(&[7, 7, 7, 255]);
        let bytes3 = encode_gif(&[f_shades], 10.0, 0).expect("encode dark shades");
        let mut opts3 = gif::DecodeOptions::new();
        opts3.set_color_output(gif::ColorOutput::RGBA);
        let mut dec3 = opts3.read_info(std::io::Cursor::new(&bytes3)).unwrap();
        let fr3 = dec3.read_next_frame().unwrap().unwrap();
        assert_eq!(&fr3.buffer[0..4], &[0, 0, 0, 255]);
        assert_eq!(&fr3.buffer[4..8], &[7, 7, 7, 255]);
    }

    #[test]
    fn apng_rational_delay_handles_0_01_fps_ntsc_and_rejects_out_of_range() {
        let (n1, d1) = apng_frame_delay(0.01).expect("0.01 fps");
        assert!(((n1 as f64 / d1 as f64) - 100.0).abs() < 1e-6);

        let (n2, d2) = apng_frame_delay(29.97).expect("29.97 fps");
        assert!(((n2 as f64 / d2 as f64) - (1.0 / 29.97)).abs() < 1e-7);

        let (n3, d3) = apng_frame_delay(30000.0 / 1001.0).expect("NTSC 30000/1001 fps");
        assert_eq!((n3, d3), (1001, 30000));

        assert!(apng_frame_delay(1e-7).is_err());
        assert!(apng_frame_delay(100_000.0).is_err());
    }
}
