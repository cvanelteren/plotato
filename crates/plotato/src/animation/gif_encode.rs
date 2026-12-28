#[allow(unused_imports)]
use super::*;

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
