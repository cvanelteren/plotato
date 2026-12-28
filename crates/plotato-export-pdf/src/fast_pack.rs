//! Fast lossless PDF stream & image packer (`flate2` level 1) and direct `CustomImage` bridge.
//!
//! `krilla` hardcodes zlib compression level 6 for content streams and sampled images, which
//! dominates PDF export latency on dense scientific plots. On non-`wasm32` targets this module:
//! 1. Submits raster images (dense scatter, `imshow`, geo rasters, display-list rasters) using a
//!    tiny 4x1 sentinel `CustomImage` during `krilla` page construction while compressing the real
//!    RGB + optional SMask channels with `flate2::Compression::fast()` (level 1).
//! 2. Walks the finished `krilla` PDF's `xref` table in a single pass, patching any sentinel image
//!    XObjects with their pre-compressed RGB/SMask streams and compressing uncompressed content
//!    streams (`compress_content_streams = true`) with `flate2::Compression::fast()`.
//!
//! Decompressed content streams and image pixels are bit-for-bit identical to `krilla`'s output.
//! On `wasm32`, images are submitted directly via [`RawCustomImage`] without PNG round-trips.

use std::hash::{Hash, Hasher};
use std::sync::Arc;

use krilla::geom::{Size, Transform};
use krilla::image::{BitsPerComponent, CustomImage, Image, ImageColorspace};
use krilla::surface::Surface;

use crate::PdfError;

/// Zero-PNG-roundtrip `krilla::image::CustomImage` backed by already-split RGB + optional Alpha.
#[derive(Clone)]
struct RawCustomImage {
    rgb: Arc<[u8]>,
    alpha: Option<Arc<[u8]>>,
    width: u32,
    height: u32,
    hash_key: u64,
}

impl Hash for RawCustomImage {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.hash_key.hash(state);
        self.width.hash(state);
        self.height.hash(state);
    }
}

impl CustomImage for RawCustomImage {
    fn color_channel(&self) -> &[u8] {
        &self.rgb
    }

    fn alpha_channel(&self) -> Option<&[u8]> {
        self.alpha.as_deref()
    }

    fn bits_per_component(&self) -> BitsPerComponent {
        BitsPerComponent::Eight
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn icc_profile(&self) -> Option<&[u8]> {
        None
    }

    fn color_space(&self) -> ImageColorspace {
        ImageColorspace::Rgb
    }
}

#[inline]
fn fnv1a_bytes(seed: u64, data: &[u8]) -> u64 {
    let mut h = seed;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Split straight RGBA8 into separate RGB8 and optional Alpha8 (returning `None` when all alpha == 255).
pub(crate) fn split_rgba8(rgba: &[u8]) -> (Vec<u8>, Option<Vec<u8>>) {
    let n_px = rgba.len() / 4;
    let mut rgb = Vec::with_capacity(n_px * 3);
    let mut alpha = Vec::with_capacity(n_px);
    let mut has_transparency = false;
    for px in rgba.as_chunks::<4>().0 {
        rgb.push(px[0]);
        rgb.push(px[1]);
        rgb.push(px[2]);
        let a = px[3];
        alpha.push(a);
        if a != 255 {
            has_transparency = true;
        }
    }
    (rgb, has_transparency.then_some(alpha))
}

/// Destination placement and dimensions for a PDF raster image draw.
#[derive(Clone, Copy)]
pub(crate) struct PdfImagePlacement {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) interpolate: bool,
    pub(crate) dest_xy: [f32; 2],
    pub(crate) dest_size: Size,
}

fn draw_custom_image_direct(
    surface: &mut Surface<'_>,
    rgb: Vec<u8>,
    alpha: Option<Vec<u8>>,
    place: PdfImagePlacement,
) -> Result<(), PdfError> {
    let mut h = fnv1a_bytes(0xcbf2_9ce4_8422_2325, &rgb);
    if let Some(ref a) = alpha {
        h = fnv1a_bytes(h, a);
    }
    let custom = RawCustomImage {
        rgb: Arc::from(rgb),
        alpha: alpha.map(Arc::from),
        width: place.width,
        height: place.height,
        hash_key: h,
    };
    let img = Image::from_custom(custom, place.interpolate)
        .map_err(|e| PdfError::Generation(format!("krilla image error: {e}")))?;
    surface.push_transform(&Transform::from_translate(
        place.dest_xy[0],
        place.dest_xy[1],
    ));
    surface.draw_image(img, place.dest_size);
    surface.pop();
    Ok(())
}

/// Draw a straight RGBA8 image onto `surface` without PNG encode/decode overhead.
pub(crate) fn draw_rgba_image_fast(
    surface: &mut Surface<'_>,
    rgba: &[u8],
    place: PdfImagePlacement,
) -> Result<(), PdfError> {
    let (rgb, alpha) = split_rgba8(rgba);
    draw_rgb_alpha_image_fast(surface, rgb, alpha, place)
}

/// Draw pre-split RGB8 + optional Alpha8 image onto `surface`, using fast level-1 Flate on native.
pub(crate) fn draw_rgb_alpha_image_fast(
    surface: &mut Surface<'_>,
    rgb: Vec<u8>,
    alpha: Option<Vec<u8>>,
    place: PdfImagePlacement,
) -> Result<(), PdfError> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(sentinel_img) = native_pack::try_enqueue_deferred_image(
            &rgb,
            alpha.as_deref(),
            place.width,
            place.height,
            place.interpolate,
        )? {
            surface.push_transform(&Transform::from_translate(
                place.dest_xy[0],
                place.dest_xy[1],
            ));
            surface.draw_image(sentinel_img, place.dest_size);
            surface.pop();
            return Ok(());
        }
    }
    draw_custom_image_direct(surface, rgb, alpha, place)
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) use native_pack::{DeferredImageScope, fast_pack_pdf};

#[cfg(not(target_arch = "wasm32"))]
mod native_pack {
    use super::{Image, PdfError, RawCustomImage};
    use flate2::Compression;
    use flate2::write::ZlibEncoder;
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::io::Write;
    use std::sync::Arc;

    const SENTINEL_W: u32 = 4;
    const SENTINEL_H: u32 = 1;
    const SENTINEL_MAGIC: [u8; 6] = *b"PLTIMG";
    const SENTINEL_TAIL: [u8; 4] = [0xDE, 0xAD, 0xBE, 0xEF];
    const MIN_COMPRESS_STREAM_LEN: usize = 128;

    pub(crate) struct DeferredImageEntry {
        sentinel_rgb_deflated: Vec<u8>,
        width: u32,
        height: u32,
        rgb_deflated: Vec<u8>,
        alpha_deflated: Option<Vec<u8>>,
    }

    thread_local! {
        static DEFERRED_IMAGES: RefCell<Option<Vec<DeferredImageEntry>>> = const { RefCell::new(None) };
    }

    /// Scoped guard activating the per-render deferred fast-Flate image queue.
    pub(crate) struct DeferredImageScope {
        prev: Option<Vec<DeferredImageEntry>>,
    }

    impl DeferredImageScope {
        pub(crate) fn enter() -> Self {
            let prev = DEFERRED_IMAGES.with(|cell| cell.borrow_mut().replace(Vec::new()));
            Self { prev }
        }

        pub(crate) fn take(mut self) -> Vec<DeferredImageEntry> {
            let entries = DEFERRED_IMAGES.with(|cell| {
                std::mem::replace(&mut *cell.borrow_mut(), self.prev.take()).unwrap_or_default()
            });
            std::mem::forget(self);
            entries
        }
    }

    impl Drop for DeferredImageScope {
        fn drop(&mut self) {
            DEFERRED_IMAGES.with(|cell| {
                *cell.borrow_mut() = self.prev.take();
            });
        }
    }

    fn zlib_compress(data: &[u8], level: Compression) -> Result<Vec<u8>, PdfError> {
        let mut enc = ZlibEncoder::new(Vec::with_capacity((data.len() / 2).max(64)), level);
        enc.write_all(data)
            .map_err(|e| PdfError::Generation(format!("zlib write error: {e}")))?;
        enc.finish()
            .map_err(|e| PdfError::Generation(format!("zlib finish error: {e}")))
    }

    /// Enqueue a raster image for fast level-1 Flate embedding when inside a [`DeferredImageScope`].
    pub(super) fn try_enqueue_deferred_image(
        rgb: &[u8],
        alpha: Option<&[u8]>,
        width: u32,
        height: u32,
        interpolate: bool,
    ) -> Result<Option<Image>, PdfError> {
        let active = DEFERRED_IMAGES.with(|cell| cell.borrow().is_some());
        if !active {
            return Ok(None);
        }

        // Only use deferred fast-Flate when the image is large enough to benefit; tiny rasters
        // (e.g. 4x4 heatmaps) cost <0.02 ms in krilla directly.
        if rgb.len() < 4_096 {
            return Ok(None);
        }

        let idx = DEFERRED_IMAGES.with(|cell| cell.borrow().as_ref().map_or(0, Vec::len));
        if idx >= u16::MAX as usize {
            return Ok(None);
        }
        let idx16 = idx as u16;
        let mut sentinel_rgb = [0_u8; 12];
        sentinel_rgb[0..6].copy_from_slice(&SENTINEL_MAGIC);
        sentinel_rgb[6] = (idx16 >> 8) as u8;
        sentinel_rgb[7] = (idx16 & 0xFF) as u8;
        sentinel_rgb[8..12].copy_from_slice(&SENTINEL_TAIL);

        // krilla deflates custom image channels with level 6; precompute the exact 12-byte
        // level-6 deflated sentinel so matching in the finished PDF is exact and collision-free.
        let sentinel_rgb_deflated = zlib_compress(&sentinel_rgb, Compression::new(6))?;

        let has_alpha = alpha.is_some_and(|a| a.iter().any(|&v| v != 255));
        let sentinel_alpha = has_alpha.then(|| {
            Arc::from([
                128_u8,
                129_u8,
                ((idx16 >> 7) as u8).clamp(1, 254),
                ((idx16 & 0x7F) as u8).saturating_add(1),
            ])
        });

        let rgb_deflated = zlib_compress(rgb, Compression::fast())?;
        let alpha_deflated = if has_alpha {
            if let Some(a) = alpha {
                Some(zlib_compress(a, Compression::fast())?)
            } else {
                None
            }
        } else {
            None
        };

        let custom = RawCustomImage {
            rgb: Arc::from(sentinel_rgb.as_slice()),
            alpha: sentinel_alpha,
            width: SENTINEL_W,
            height: SENTINEL_H,
            hash_key: 0x504C_5449_0000_0000_u64 | u64::from(idx16),
        };
        let img = Image::from_custom(custom, interpolate)
            .map_err(|e| PdfError::Generation(format!("krilla sentinel image error: {e}")))?;

        DEFERRED_IMAGES.with(|cell| {
            if let Some(queue) = cell.borrow_mut().as_mut() {
                queue.push(DeferredImageEntry {
                    sentinel_rgb_deflated,
                    width,
                    height,
                    rgb_deflated,
                    alpha_deflated,
                });
            }
        });

        Ok(Some(img))
    }

    struct XrefEntry {
        obj_id: usize,
        offset: usize,
        gen_num: u16,
        in_use: bool,
    }

    struct ParsedPdf<'a> {
        entries: Vec<XrefEntry>,
        xref_offset: usize,
        trailer: &'a [u8],
    }

    fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() || needle.len() > haystack.len() {
            return None;
        }
        haystack.windows(needle.len()).position(|w| w == needle)
    }

    fn rfind_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
        if needle.is_empty() || needle.len() > haystack.len() {
            return None;
        }
        haystack.windows(needle.len()).rposition(|w| w == needle)
    }

    fn parse_ascii_usize(bytes: &[u8]) -> Option<usize> {
        let s = std::str::from_utf8(bytes).ok()?.trim();
        s.parse::<usize>().ok()
    }

    fn parse_xref(pdf: &[u8]) -> Option<ParsedPdf<'_>> {
        let tail_start = pdf.len().saturating_sub(128);
        let tail = &pdf[tail_start..];
        let sx_rel = rfind_subslice(tail, b"startxref")?;
        let after_sx = &tail[sx_rel + b"startxref".len()..];
        let eof_rel = find_subslice(after_sx, b"%%EOF")?;
        let xref_offset = parse_ascii_usize(&after_sx[..eof_rel])?;
        if xref_offset >= pdf.len() || !pdf[xref_offset..].starts_with(b"xref") {
            return None;
        }

        let xref_tail = &pdf[xref_offset..];
        let trailer_rel = find_subslice(xref_tail, b"trailer")?;
        let xref_section = &xref_tail[..trailer_rel];
        let trailer_start = xref_offset + trailer_rel;
        let sx_abs = tail_start + sx_rel;
        if trailer_start >= sx_abs {
            return None;
        }
        let trailer = &pdf[trailer_start..sx_abs];

        let mut lines = std::str::from_utf8(xref_section).ok()?.lines();
        if lines.next()?.trim() != "xref" {
            return None;
        }
        let header = lines.next()?.trim();
        let mut h_parts = header.split_whitespace();
        let first_id: usize = h_parts.next()?.parse().ok()?;
        let count: usize = h_parts.next()?.parse().ok()?;
        if first_id != 0 || count == 0 {
            return None;
        }

        let mut entries = Vec::with_capacity(count);
        for obj_id in 0..count {
            let line = lines.next()?;
            let mut parts = line.split_whitespace();
            let offset: usize = parts.next()?.parse().ok()?;
            let gen_num: u16 = parts.next()?.parse().ok()?;
            let flag = parts.next()?;
            entries.push(XrefEntry {
                obj_id,
                offset,
                gen_num,
                in_use: flag == "n",
            });
        }
        Some(ParsedPdf {
            entries,
            xref_offset,
            trailer,
        })
    }

    /// Locate dictionary (`<< ... >>`), `/Length`, and stream byte slice inside an object slice.
    struct StreamObjParts {
        dict_start: usize,
        dict_end: usize,
        length_val_start: usize,
        length_val_end: usize,
        stream_data_start: usize,
        stream_data_end: usize,
    }

    fn parse_stream_object(obj: &[u8]) -> Option<StreamObjParts> {
        let dict_start = find_subslice(obj, b"<<")?;
        let stream_kw_rel = find_subslice(&obj[dict_start..], b"stream")?;
        let stream_kw = dict_start + stream_kw_rel;
        // Find the closing `>>` immediately preceding `stream`.
        let dict_end_rel = rfind_subslice(&obj[dict_start..stream_kw], b">>")?;
        let dict_end = dict_start + dict_end_rel;
        let dict = &obj[dict_start..dict_end];

        // Locate `/Length <digits>`.
        let (length_val_start, length_val_end, length) = find_dict_int_value(dict, b"/Length")
            .map(|(s, e, v)| (dict_start + s, dict_start + e, v))?;

        let mut data_start = stream_kw + b"stream".len();
        if obj.get(data_start) == Some(&b'\r') && obj.get(data_start + 1) == Some(&b'\n') {
            data_start += 2;
        } else if obj.get(data_start) == Some(&b'\n') {
            data_start += 1;
        } else {
            return None;
        }

        let data_end = data_start.checked_add(length)?;
        if data_end > obj.len() {
            return None;
        }
        // Verify `endstream` immediately follows (after optional CR/LF).
        let after = &obj[data_end..];
        let trimmed_after = after
            .strip_prefix(b"\r\n")
            .or_else(|| after.strip_prefix(b"\n"))
            .unwrap_or(after);
        if !trimmed_after.starts_with(b"endstream") {
            return None;
        }

        Some(StreamObjParts {
            dict_start,
            dict_end,
            length_val_start,
            length_val_end,
            stream_data_start: data_start,
            stream_data_end: data_end,
        })
    }

    /// Find `/Key <unsigned_int>` inside a PDF dictionary slice, returning value byte span + value.
    fn find_dict_int_value(dict: &[u8], key: &[u8]) -> Option<(usize, usize, usize)> {
        let mut search_from = 0;
        while let Some(rel) = find_subslice(&dict[search_from..], key) {
            let pos = search_from + rel;
            let after_key = pos + key.len();
            // Ensure key is delimited by whitespace (not a prefix of a longer name).
            let next_b = *dict.get(after_key)?;
            if next_b.is_ascii_whitespace() {
                let mut i = after_key;
                while i < dict.len() && dict[i].is_ascii_whitespace() {
                    i += 1;
                }
                let start = i;
                while i < dict.len() && dict[i].is_ascii_digit() {
                    i += 1;
                }
                if i > start {
                    // Reject indirect reference like `/Length 12 0 R`.
                    let mut j = i;
                    while j < dict.len() && dict[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    let is_indirect = dict.get(j).is_some_and(u8::is_ascii_digit);
                    if !is_indirect && let Some(v) = parse_ascii_usize(&dict[start..i]) {
                        return Some((start, i, v));
                    }
                }
            }
            search_from = after_key;
        }
        None
    }

    /// Find `/SMask <obj_id> 0 R` inside a PDF dictionary slice.
    fn find_dict_smask_ref(dict: &[u8]) -> Option<usize> {
        let pos = find_subslice(dict, b"/SMask")?;
        let mut i = pos + b"/SMask".len();
        while i < dict.len() && dict[i].is_ascii_whitespace() {
            i += 1;
        }
        let start = i;
        while i < dict.len() && dict[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return None;
        }
        parse_ascii_usize(&dict[start..i])
    }

    fn write_rebuilt_stream_obj(
        out: &mut Vec<u8>,
        obj: &[u8],
        parts: &StreamObjParts,
        new_dict_bytes: &[u8],
        new_stream_data: &[u8],
    ) {
        out.extend_from_slice(&obj[..parts.dict_start]);
        out.extend_from_slice(new_dict_bytes);
        out.extend_from_slice(b">>\nstream\n");
        out.extend_from_slice(new_stream_data);
        out.extend_from_slice(b"\nendstream\nendobj\n");
    }

    fn rewrite_image_dict(dict: &[u8], new_w: u32, new_h: u32, new_len: usize) -> Option<Vec<u8>> {
        let (ws, we, _) = find_dict_int_value(dict, b"/Width")?;
        let (hs, he, _) = find_dict_int_value(dict, b"/Height")?;
        let (ls, le, _) = find_dict_int_value(dict, b"/Length")?;
        let mut spans = [
            (ws, we, new_w.to_string()),
            (hs, he, new_h.to_string()),
            (ls, le, new_len.to_string()),
        ];
        spans.sort_by_key(|(s, _, _)| *s);
        let mut rebuilt = Vec::with_capacity(dict.len() + 24);
        let mut cursor = 0;
        for (s, e, val) in spans {
            if s < cursor {
                return None;
            }
            rebuilt.extend_from_slice(&dict[cursor..s]);
            rebuilt.extend_from_slice(val.as_bytes());
            cursor = e;
        }
        rebuilt.extend_from_slice(&dict[cursor..]);
        Some(rebuilt)
    }

    /// Post-process a `krilla`-emitted PDF in a single `xref`-guided pass:
    /// - Patches any deferred fast-Flate raster image XObjects (and their SMasks).
    /// - Compresses uncompressed content streams (`compress_content_streams = true`) with
    ///   `flate2::Compression::fast()` (level 1).
    pub(crate) fn fast_pack_pdf(
        raw_pdf: Vec<u8>,
        compress_content_streams: bool,
        deferred_images: Vec<DeferredImageEntry>,
    ) -> Result<Vec<u8>, PdfError> {
        if !compress_content_streams && deferred_images.is_empty() {
            return Ok(raw_pdf);
        }
        let Some(parsed) = parse_xref(&raw_pdf) else {
            return Ok(raw_pdf);
        };

        // Collect in-use object spans sorted by byte offset.
        let mut ordered: Vec<(usize, usize)> = parsed
            .entries
            .iter()
            .filter(|e| e.in_use)
            .map(|e| (e.offset, e.obj_id))
            .collect();
        ordered.sort_by_key(|&(off, _)| off);
        if ordered.is_empty() {
            return Ok(raw_pdf);
        }

        // Map object spans: (obj_id, start_offset, end_offset).
        let mut spans: Vec<(usize, usize, usize)> = Vec::with_capacity(ordered.len());
        for i in 0..ordered.len() {
            let (start, obj_id) = ordered[i];
            let end = if i + 1 < ordered.len() {
                ordered[i + 1].0
            } else {
                parsed.xref_offset
            };
            if start >= end || end > raw_pdf.len() {
                return Ok(raw_pdf);
            }
            spans.push((obj_id, start, end));
        }

        // Pre-scan for sentinel Image XObjects and record their SMask object IDs (if any).
        let mut rgb_patches: HashMap<usize, usize> = HashMap::new();
        let mut smask_patches: HashMap<usize, usize> = HashMap::new();
        if !deferred_images.is_empty() {
            for &(obj_id, start, end) in &spans {
                let obj = &raw_pdf[start..end];
                if let Some(parts) = parse_stream_object(obj) {
                    let dict = &obj[parts.dict_start..parts.dict_end];
                    if find_dict_int_value(dict, b"/Width").map(|t| t.2)
                        == Some(SENTINEL_W as usize)
                        && find_dict_int_value(dict, b"/Height").map(|t| t.2)
                            == Some(SENTINEL_H as usize)
                    {
                        let stream_bytes = &obj[parts.stream_data_start..parts.stream_data_end];
                        if let Some((img_idx, entry)) = deferred_images
                            .iter()
                            .enumerate()
                            .find(|(_, e)| e.sentinel_rgb_deflated.as_slice() == stream_bytes)
                        {
                            rgb_patches.insert(obj_id, img_idx);
                            if entry.alpha_deflated.is_some()
                                && let Some(smask_id) = find_dict_smask_ref(dict)
                            {
                                smask_patches.insert(smask_id, img_idx);
                            }
                        }
                    }
                }
            }
        }

        let est_cap = if compress_content_streams {
            (raw_pdf.len() / 2).max(4096)
        } else {
            raw_pdf.len()
        };
        let mut out = Vec::with_capacity(est_cap);
        out.extend_from_slice(&raw_pdf[..spans[0].1]);

        let mut new_offsets: Vec<usize> = vec![0; parsed.entries.len()];
        let mut dict_scratch = Vec::new();

        for &(obj_id, start, end) in &spans {
            new_offsets[obj_id] = out.len();
            let obj = &raw_pdf[start..end];

            if let Some(&img_idx) = rgb_patches.get(&obj_id)
                && let Some(parts) = parse_stream_object(obj)
            {
                let entry = &deferred_images[img_idx];
                let dict = &obj[parts.dict_start..parts.dict_end];
                if let Some(rebuilt_dict) =
                    rewrite_image_dict(dict, entry.width, entry.height, entry.rgb_deflated.len())
                {
                    write_rebuilt_stream_obj(
                        &mut out,
                        obj,
                        &parts,
                        &rebuilt_dict,
                        &entry.rgb_deflated,
                    );
                    continue;
                }
            }

            if let Some(&img_idx) = smask_patches.get(&obj_id)
                && let Some(ref alpha_deflated) = deferred_images[img_idx].alpha_deflated
                && let Some(parts) = parse_stream_object(obj)
            {
                let entry = &deferred_images[img_idx];
                let dict = &obj[parts.dict_start..parts.dict_end];
                if let Some(rebuilt_dict) =
                    rewrite_image_dict(dict, entry.width, entry.height, alpha_deflated.len())
                {
                    write_rebuilt_stream_obj(&mut out, obj, &parts, &rebuilt_dict, alpha_deflated);
                    continue;
                }
            }

            if compress_content_streams && let Some(parts) = parse_stream_object(obj) {
                let dict = &obj[parts.dict_start..parts.dict_end];
                let stream_bytes = &obj[parts.stream_data_start..parts.stream_data_end];
                if stream_bytes.len() >= MIN_COMPRESS_STREAM_LEN
                    && find_subslice(dict, b"/Filter").is_none()
                    && find_subslice(dict, b"/XML").is_none()
                {
                    let compressed = zlib_compress(stream_bytes, Compression::fast())?;
                    if compressed.len() + 24 < stream_bytes.len() {
                        dict_scratch.clear();
                        let rel_ls = parts.length_val_start - parts.dict_start;
                        let rel_le = parts.length_val_end - parts.dict_start;
                        dict_scratch.extend_from_slice(&dict[..rel_ls]);
                        dict_scratch.extend_from_slice(compressed.len().to_string().as_bytes());
                        dict_scratch.extend_from_slice(&dict[rel_le..]);
                        dict_scratch.extend_from_slice(b" /Filter /FlateDecode");
                        write_rebuilt_stream_obj(&mut out, obj, &parts, &dict_scratch, &compressed);
                        continue;
                    }
                }
            }

            out.extend_from_slice(obj);
        }

        let new_xref_offset = out.len();
        let count = parsed.entries.len();
        let _ = write!(&mut out, "xref\n0 {count}\n");
        for entry in &parsed.entries {
            if entry.in_use {
                let off = new_offsets[entry.obj_id];
                let _ = writeln!(&mut out, "{off:010} {:05} n ", entry.gen_num);
            } else {
                let _ = writeln!(&mut out, "{:010} {:05} f ", entry.offset, entry.gen_num);
            }
        }
        out.extend_from_slice(parsed.trailer);
        let _ = write!(&mut out, "startxref\n{new_xref_offset}\n%%EOF\n");

        Ok(out)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use flate2::read::ZlibDecoder;
        use std::io::Read;

        #[test]
        fn fast_pack_compresses_content_stream_and_preserves_valid_xref() {
            let mut fig = plotato_core::FigureSpec::subplots(1, 1).with_suptitle("Pack Check");
            let xs: Vec<f64> = (0..400).map(|i| i as f64 * 0.05).collect();
            let ys: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
            fig.add_line(0, xs, ys, Some("Curve")).unwrap();

            let raw = crate::render_pdf_with_compression(&fig, false).unwrap();
            let packed = crate::render_pdf_with_compression(&fig, true).unwrap();

            assert!(packed.starts_with(b"%PDF-"));
            assert!(packed.len() < raw.len());
            let parsed = parse_xref(&packed).expect("valid xref table in packed PDF");
            for entry in parsed.entries.iter().filter(|e| e.in_use) {
                let slice = &packed[entry.offset..];
                let prefix = format!("{} 0 obj", entry.obj_id);
                assert!(
                    slice.starts_with(prefix.as_bytes()),
                    "xref offset {} for obj {} did not point to `{prefix}`",
                    entry.offset,
                    entry.obj_id
                );
            }

            // Verify every FlateDecode stream decompresses cleanly.
            let mut ordered: Vec<(usize, usize)> = parsed
                .entries
                .iter()
                .filter(|e| e.in_use)
                .map(|e| (e.offset, e.obj_id))
                .collect();
            ordered.sort_by_key(|&(off, _)| off);
            let mut decompressed_streams = 0usize;
            for i in 0..ordered.len() {
                let start = ordered[i].0;
                let end = if i + 1 < ordered.len() {
                    ordered[i + 1].0
                } else {
                    parsed.xref_offset
                };
                let obj = &packed[start..end];
                if let Some(parts) = parse_stream_object(obj) {
                    let dict = &obj[parts.dict_start..parts.dict_end];
                    if find_subslice(dict, b"/FlateDecode").is_some() {
                        let data = &obj[parts.stream_data_start..parts.stream_data_end];
                        let mut dec = ZlibDecoder::new(data);
                        let mut buf = Vec::new();
                        dec.read_to_end(&mut buf)
                            .expect("FlateDecode stream should decompress cleanly");
                        assert!(!buf.is_empty());
                        decompressed_streams += 1;
                    }
                }
            }
            assert!(decompressed_streams >= 1);
        }
    }
}
