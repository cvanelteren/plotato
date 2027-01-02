//! Crisp TrueType text rasterizer using `fontdb` and `fontdue`.

mod cache;
mod fonts;
mod layout_runs;
mod raster;

use std::cell::Cell;

use plotato_core::TextMode;
#[cfg(feature = "wgpu")]
use plotato_style::layout_mathtext_with_linespacing_styled;
use plotato_style::{
    Color, DEFAULT_LINESPACING, FontWeight, MathRun, TextAlign, has_rich_mathtext,
    parse_mathtext_lines, parse_plain_text_lines,
};

use crate::WgpuError;

use cache::{GlyphStore, try_render_simple_ascii_unrotated, with_thread_text_state};
#[cfg(feature = "wgpu")]
use fonts::{load_fonts_for_family, measure_runs_width_px_styled};
pub(crate) use layout_runs::push_positioned_label;
use layout_runs::{
    PlacedLabel, place_plain_lines_label_into, place_plain_single_line_into,
    place_rich_mathtext_label_into,
};
use raster::{
    BlendTarget, InkColor, MaskView, PixelSurface, RoundedBoxGeom, blit_glyph_unrotated,
    blit_mask_rot_neg90, blit_rotated_mask, blit_rounded_bbox, dilate_mask,
    rasterize_math_primitive_into_mask,
};

thread_local! {
    static ACTIVE_WGPU_TEXT_MODE: Cell<TextMode> = const { Cell::new(TextMode::MathText) };
}

pub(crate) struct ActiveWgpuTextModeGuard {
    prev: TextMode,
}

impl ActiveWgpuTextModeGuard {
    pub(crate) fn set(mode: TextMode) -> Self {
        let prev = ACTIVE_WGPU_TEXT_MODE.with(|cell| cell.replace(mode));
        Self { prev }
    }
}

impl Drop for ActiveWgpuTextModeGuard {
    fn drop(&mut self) {
        ACTIVE_WGPU_TEXT_MODE.with(|cell| cell.set(self.prev));
    }
}

#[inline]
pub(crate) fn active_wgpu_text_mode() -> TextMode {
    ACTIVE_WGPU_TEXT_MODE.with(Cell::get)
}

#[inline]
fn is_simple_plain_single_line(text: &str) -> bool {
    if active_wgpu_text_mode() == TextMode::Plain {
        return !text.contains('\n');
    }
    !text
        .as_bytes()
        .iter()
        .any(|&b| matches!(b, b'\n' | b'$' | b'\\' | b'^' | b'_'))
}

#[inline]
fn wgpu_parse_lines(text: &str) -> Vec<Vec<MathRun>> {
    if active_wgpu_text_mode() == TextMode::Plain {
        parse_plain_text_lines(text)
    } else {
        parse_mathtext_lines(text)
    }
}

#[inline]
fn wgpu_has_rich_mathtext(text: &str) -> bool {
    active_wgpu_text_mode() == TextMode::MathText && has_rich_mathtext(text)
}

#[derive(Debug, Clone, Copy)]
pub struct TextBbox {
    pub facecolor: Color,
    pub edgecolor: Color,
    pub linewidth_pt: f64,
    pub pad_x_pt: f64,
    pub pad_y_pt: f64,
    pub radius_pt: f64,
}

#[derive(Debug, Clone)]
pub struct TextLabel {
    pub text: String,
    pub x_pt: f64,
    pub y_pt: f64,
    pub font_size_pt: f64,
    pub weight: FontWeight,
    pub italic: bool,
    pub color: Color,
    pub align: TextAlign,
    pub rotation_deg: f64,
    pub border_color: Option<Color>,
    pub border_width_pt: f64,
    pub bbox: Option<TextBbox>,
    pub linespacing: Option<f64>,
    pub font_family: Option<String>,
}

#[cfg(feature = "wgpu")]
pub(crate) fn measure_text_box_pt_styled(
    text: &str,
    font_size_pt: f64,
    weight: FontWeight,
    italic: bool,
    linespacing: f64,
    font_family: &str,
) -> (f64, f64) {
    let lines = wgpu_parse_lines(text);
    if lines.is_empty() || !font_size_pt.is_finite() || font_size_pt <= 0.0 {
        return (0.0, 0.0);
    }
    let ls = if linespacing.is_finite() && linespacing > 0.0 {
        linespacing
    } else {
        DEFAULT_LINESPACING
    };
    let mode = active_wgpu_text_mode();
    if mode == TextMode::Typst {
        return plotato_style::measure_typst_text_size_for_family_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
        );
    }
    if wgpu_has_rich_mathtext(text) {
        let layout = layout_mathtext_with_linespacing_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
        );
        return (layout.width_pt, layout.height_pt);
    }
    let Some(fonts) = load_fonts_for_family(font_family) else {
        return plotato_style::measure_text_size_for_mode_styled(
            text,
            font_size_pt,
            matches!(weight, FontWeight::Bold),
            italic,
            ls,
            font_family,
            mode.into(),
        );
    };
    let px_size = font_size_pt.clamp(1.0, 512.0) as f32;
    let n_lines = lines.len().max(1);
    let mut max_w = 0.0_f64;
    for line in &lines {
        if !line.is_empty() {
            max_w = max_w.max(measure_runs_width_px_styled(
                fonts.as_ref(),
                weight,
                italic,
                line,
                px_size,
            ) as f64);
        }
    }
    let h = font_size_pt * ls * (n_lines as f64);
    (max_w, h)
}

/// Composite all positioned TrueType labels onto an RGBA8 or BGRA8 pixel buffer with optional clip mask.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_masked_with_family(
    pixels: &mut [u8],
    dims: (u32, u32),
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
    bgra: bool,
    clip_mask: Option<&[u8]>,
) -> Result<(), WgpuError> {
    let (width, height) = dims;
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra,
        target: BlendTarget {
            premul: false,
            clip_mask,
        },
    };
    composite_labels_on_surface(&mut surface, labels.iter(), dpi, font_family)
}

/// Composite all positioned TrueType labels onto an RGBA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError> {
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra: false,
        target: BlendTarget {
            premul: false,
            clip_mask: None,
        },
    };
    composite_labels_on_surface(&mut surface, labels.iter(), dpi, font_family)
}

/// Composite all positioned TrueType labels onto a premultiplied RGBA8 `tiny_skia::Pixmap` buffer,
/// optionally clipped by a `width * height` alpha mask (`tiny_skia::Mask::data()`).
pub(crate) fn composite_labels_premul_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
    clip_mask: Option<&[u8]>,
) -> Result<(), WgpuError> {
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra: false,
        target: BlendTarget {
            premul: true,
            clip_mask,
        },
    };
    composite_labels_on_surface(&mut surface, labels.iter(), dpi, font_family)
}

/// Composite all positioned TrueType labels onto a BGRA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_bgra_with_family(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: &[TextLabel],
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError> {
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra: true,
        target: BlendTarget {
            premul: false,
            clip_mask: None,
        },
    };
    composite_labels_on_surface(&mut surface, labels.iter(), dpi, font_family)
}

/// Composite positioned TrueType labels from an iterator onto an RGBA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_iter_with_family<'a, I>(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: I,
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra: false,
        target: BlendTarget {
            premul: false,
            clip_mask: None,
        },
    };
    composite_labels_on_surface(&mut surface, labels, dpi, font_family)
}

/// Composite positioned TrueType labels from an iterator onto a BGRA8 pixel buffer using `font_family`.
#[cfg(feature = "wgpu")]
pub(crate) fn composite_labels_bgra_iter_with_family<'a, I>(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    labels: I,
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    let mut surface = PixelSurface {
        pixels,
        width,
        height,
        bgra: true,
        target: BlendTarget {
            premul: false,
            clip_mask: None,
        },
    };
    composite_labels_on_surface(&mut surface, labels, dpi, font_family)
}

fn composite_labels_on_surface<'a, I>(
    surface: &mut PixelSurface<'_>,
    labels: I,
    dpi: f64,
    font_family: &str,
) -> Result<(), WgpuError>
where
    I: IntoIterator<Item = &'a TextLabel>,
{
    let mut labels = labels.into_iter().peekable();
    if labels.peek().is_none()
        || surface.width == 0
        || surface.height == 0
        || !dpi.is_finite()
        || dpi <= 0.0
    {
        return Ok(());
    }
    let font_gen = plotato_style::font_registry_generation();
    let scale = (dpi / 72.0) as f32;
    let max_coord_x = (surface.width as f32) * 2.0 + 4096.0;
    let max_coord_y = (surface.height as f32) * 2.0 + 4096.0;

    with_thread_text_state(|state| {
        let Some(default_fonts) = state.prepare(font_gen, font_family) else {
            return;
        };
        let mut active_family = font_family.trim();
        let mut active_fonts = default_fonts.clone();

        for label in labels {
            if label.text.is_empty()
                || !label.x_pt.is_finite()
                || !label.y_pt.is_finite()
                || !label.font_size_pt.is_finite()
                || label.font_size_pt <= 0.0
                || !label.color.a.is_finite()
                || label.color.a <= 0.0
            {
                continue;
            }

            let target_family = label
                .font_family
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(font_family.trim());
            if target_family != active_family {
                if let Some(f) = state.prepare(font_gen, target_family) {
                    active_fonts = f;
                    active_family = target_family;
                } else {
                    let _ = state.prepare(font_gen, font_family);
                    active_fonts = default_fonts.clone();
                    active_family = font_family.trim();
                }
            }
            let fonts = &active_fonts;
            let glyph_cache = &mut state.store;
            let placed = &mut state.placed;

            let px_size = (label.font_size_pt as f32 * scale).clamp(1.0, 512.0);
            let anchor_x = label.x_pt as f32 * scale;
            let anchor_y = label.y_pt as f32 * scale;
            if !anchor_x.is_finite()
                || !anchor_y.is_finite()
                || anchor_x < -max_coord_x
                || anchor_x > max_coord_x
                || anchor_y < -max_coord_y
                || anchor_y > max_coord_y
            {
                continue;
            }

            let simple_plain = is_simple_plain_single_line(&label.text);
            if simple_plain
                && try_render_simple_ascii_unrotated(
                    surface,
                    label,
                    fonts.as_ref(),
                    glyph_cache,
                    (anchor_x, anchor_y),
                    px_size,
                )
            {
                continue;
            }

            let ls = label
                .linespacing
                .filter(|v| v.is_finite() && *v > 0.0)
                .unwrap_or(DEFAULT_LINESPACING) as f32;

            placed.clear();
            if simple_plain {
                place_plain_single_line_into(placed, label, fonts.as_ref(), glyph_cache, px_size);
            } else {
                let lines = wgpu_parse_lines(&label.text);
                if lines.is_empty() {
                    continue;
                }
                if wgpu_has_rich_mathtext(&label.text) {
                    place_rich_mathtext_label_into(
                        placed,
                        label,
                        fonts.as_ref(),
                        glyph_cache,
                        scale,
                        ls,
                        active_family,
                    );
                } else {
                    place_plain_lines_label_into(
                        placed,
                        label,
                        &lines,
                        fonts.as_ref(),
                        glyph_cache,
                        px_size,
                        ls,
                    );
                }
            }
            if placed.is_empty() {
                continue;
            }

            render_placed_label(
                surface,
                label,
                placed,
                glyph_cache,
                (anchor_x, anchor_y),
                scale,
            );
        }
    });

    Ok(())
}

fn render_placed_label(
    surface: &mut PixelSurface<'_>,
    label: &TextLabel,
    placed: &PlacedLabel,
    glyph_cache: &GlyphStore,
    anchor: (f32, f32),
    scale: f32,
) {
    let (anchor_x, anchor_y) = anchor;
    let ink = InkColor::from_color(label.color, surface.bgra);
    let rot = if label.rotation_deg.is_finite() {
        label.rotation_deg
    } else {
        0.0
    };

    if let Some(bbox) = label.bbox {
        let pad_x_px = (bbox.pad_x_pt as f32 * scale).max(0.0);
        let pad_y_px = (bbox.pad_y_pt as f32 * scale).max(0.0);
        let geom = RoundedBoxGeom {
            x0: anchor_x + placed.min_lx as f32 - pad_x_px,
            y0: anchor_y + placed.min_ly as f32 - pad_y_px,
            x1: anchor_x + placed.max_lx as f32 + pad_x_px,
            y1: anchor_y + placed.max_ly as f32 + pad_y_px,
            radius: (bbox.radius_pt as f32 * scale).max(0.0),
            linewidth: (bbox.linewidth_pt as f32 * scale).max(0.0),
        };
        blit_rounded_bbox(surface, &geom, bbox.facecolor, bbox.edgecolor);
    }

    let halo_info = label.border_color.and_then(|bc| {
        if bc.a.is_finite()
            && bc.a > 0.0
            && label.border_width_pt.is_finite()
            && label.border_width_pt > 0.0
        {
            let halo_ink = InkColor::from_color(bc, surface.bgra);
            // Vector SVG/PDF strokes are centered on the glyph outline (extending half linewidth
            // outward on each side), so dilate the raster mask by half the stroke width.
            let bw_px = (0.5 * label.border_width_pt as f32 * scale).clamp(0.5, 24.0);
            Some((halo_ink, bw_px))
        } else {
            None
        }
    });

    if halo_info.is_none() && rot.abs() < 1e-4 && placed.px_primitives.is_empty() {
        let ax = anchor_x.round() as i32;
        let ay = anchor_y.round() as i32;
        for g in &placed.placed {
            let Some(bitmap) = glyph_cache.bitmap(g.glyph_ref) else {
                continue;
            };
            blit_glyph_unrotated(
                surface,
                MaskView {
                    data: bitmap,
                    width: g.width,
                    height: g.height,
                },
                (ax + g.lx, ay + g.ly),
                ink,
            );
        }
        return;
    }

    let pad = halo_info
        .map(|(_, bw_px)| (bw_px.ceil() as i32) + 2)
        .unwrap_or(1);
    let ox = placed.min_lx.saturating_sub(pad);
    let oy = placed.min_ly.saturating_sub(pad);
    let raw_w = placed
        .max_lx
        .saturating_sub(placed.min_lx)
        .saturating_add(2 * pad);
    let raw_h = placed
        .max_ly
        .saturating_sub(placed.min_ly)
        .saturating_add(2 * pad);
    if raw_w <= 0 || raw_h <= 0 || raw_w > 16384 || raw_h > 16384 {
        return;
    }
    let mask_w = raw_w as usize;
    let mask_h = raw_h as usize;
    let Some(mask_len) = mask_w.checked_mul(mask_h) else {
        return;
    };
    let mut mask = vec![0u8; mask_len];

    for g in &placed.placed {
        let Some(bitmap) = glyph_cache.bitmap(g.glyph_ref) else {
            continue;
        };
        let bx0 = (g.lx - ox) as usize;
        let by0 = (g.ly - oy) as usize;
        for row in 0..g.height {
            let dst_row = (by0 + row) * mask_w;
            let src_row = row * g.width;
            for col in 0..g.width {
                let cov = bitmap[src_row + col];
                if cov > mask[dst_row + bx0 + col] {
                    mask[dst_row + bx0 + col] = cov;
                }
            }
        }
    }

    for prim in &placed.px_primitives {
        rasterize_math_primitive_into_mask(&mut mask, mask_w, mask_h, ox, oy, prim);
    }

    let halo_mask = halo_info.map(|(_, bw_px)| dilate_mask(&mask, mask_w, mask_h, bw_px));

    if rot.abs() < 1e-4 {
        let ax = anchor_x.round() as i32;
        let ay = anchor_y.round() as i32;
        if let (Some((halo_ink, _)), Some(hm)) = (halo_info, &halo_mask) {
            blit_glyph_unrotated(
                surface,
                MaskView {
                    data: hm,
                    width: mask_w,
                    height: mask_h,
                },
                (ax + ox, ay + oy),
                halo_ink,
            );
        }
        if !placed.px_primitives.is_empty() {
            blit_glyph_unrotated(
                surface,
                MaskView {
                    data: &mask,
                    width: mask_w,
                    height: mask_h,
                },
                (ax + ox, ay + oy),
                ink,
            );
        } else {
            for g in &placed.placed {
                let Some(bitmap) = glyph_cache.bitmap(g.glyph_ref) else {
                    continue;
                };
                blit_glyph_unrotated(
                    surface,
                    MaskView {
                        data: bitmap,
                        width: g.width,
                        height: g.height,
                    },
                    (ax + g.lx, ay + g.ly),
                    ink,
                );
            }
        }
    } else if (rot + 90.0).abs() < 1e-4 {
        let ax = anchor_x.round() as i32;
        let ay = anchor_y.round() as i32;
        if let (Some((halo_ink, _)), Some(hm)) = (halo_info, &halo_mask) {
            blit_mask_rot_neg90(
                surface,
                MaskView {
                    data: hm,
                    width: mask_w,
                    height: mask_h,
                },
                (ox, oy),
                (ax, ay),
                halo_ink,
            );
        }
        blit_mask_rot_neg90(
            surface,
            MaskView {
                data: &mask,
                width: mask_w,
                height: mask_h,
            },
            (ox, oy),
            (ax, ay),
            ink,
        );
    } else {
        let theta = rot.to_radians() as f32;
        if let (Some((halo_ink, _)), Some(hm)) = (halo_info, &halo_mask) {
            blit_rotated_mask(
                surface,
                MaskView {
                    data: hm,
                    width: mask_w,
                    height: mask_h,
                },
                (ox as f32, oy as f32),
                (anchor_x, anchor_y),
                theta,
                halo_ink,
            );
        }
        blit_rotated_mask(
            surface,
            MaskView {
                data: &mask,
                width: mask_w,
                height: mask_h,
            },
            (ox as f32, oy as f32),
            (anchor_x, anchor_y),
            theta,
            ink,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::fonts::{load_fonts, load_fonts_for_family, try_load_font};
    use super::*;
    use plotato_style::font_metrics::system_font_db;
    use std::sync::Arc;

    fn composite_labels(
        pixels: &mut [u8],
        width: u32,
        height: u32,
        labels: &[TextLabel],
        dpi: f64,
    ) -> Result<(), WgpuError> {
        let mut surface = PixelSurface {
            pixels,
            width,
            height,
            bgra: false,
            target: BlendTarget {
                premul: false,
                clip_mask: None,
            },
        };
        composite_labels_on_surface(&mut surface, labels.iter(), dpi, "")
    }

    struct TextFontRegistryGuard;

    impl Drop for TextFontRegistryGuard {
        fn drop(&mut self) {
            plotato_style::clear_registered_fonts();
        }
    }

    fn find_system_ttf() -> Option<std::path::PathBuf> {
        let candidates = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ];
        candidates
            .iter()
            .map(std::path::PathBuf::from)
            .find(|p| p.is_file())
    }

    #[test]
    fn text_rasterizer_prioritizes_registered_fonts_and_invalidates_cache() {
        let _lock = crate::cpu::TEST_FONT_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = TextFontRegistryGuard;

        // Invalid bytes fall back cleanly to system fonts.
        assert_eq!(
            plotato_style::register_font_bytes("InvalidWgpuFont", b"not-a-font".to_vec()),
            1
        );
        let fallback_pack = load_fonts();
        if !system_font_db().is_empty() {
            assert!(fallback_pack.is_some());
        }

        plotato_style::clear_registered_fonts();

        if let Some(sys_ttf) = find_system_ttf() {
            let raw_bytes = std::fs::read(&sys_ttf).unwrap();
            assert_eq!(
                plotato_style::register_font_bytes("CustomWgpuAlias", raw_bytes),
                1
            );

            let pack1 = load_fonts().expect("registered font should load");
            let pack2 = load_fonts().expect("cached font pack should load");
            assert!(Arc::ptr_eq(&pack1, &pack2));

            // Composite a label and confirm glyph cache tracks current generation.
            let mut pixels = vec![255u8; 160 * 60 * 4];
            let label = TextLabel {
                text: "Hello 42".into(),
                x_pt: 40.0,
                y_pt: 20.0,
                font_size_pt: 12.0,
                weight: FontWeight::Normal,
                color: Color::BLACK,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            };
            composite_labels(&mut pixels, 160, 60, &[label], 72.0).unwrap();
            let drawn = pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[0] < 240)
                .count();
            assert!(drawn > 20, "expected rasterized text pixels, got {drawn}");

            plotato_style::clear_registered_fonts();
            assert_eq!(plotato_style::register_font_file(&sys_ttf).unwrap(), 1);
            let pack3 = load_fonts().expect("file-registered font should load");
            assert!(!Arc::ptr_eq(&pack1, &pack3));
        }
    }

    #[test]
    fn load_fonts_for_family_respects_token_order_for_serif_before_sans_fallback() {
        let _lock = crate::cpu::TEST_FONT_MUTEX
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = TextFontRegistryGuard;

        // Only assert serif differentiation when the host actually has a serif font installed.
        let sys_db = system_font_db();
        let has_serif = plotato_style::font_metrics::SERIF_CANDIDATES
            .iter()
            .any(|&cand| {
                plotato_style::font_metrics::query_family_with(
                    sys_db,
                    cand,
                    fontdb::Weight::NORMAL,
                    fontdb::Style::Normal,
                    try_load_font,
                )
                .is_some()
            });
        if !has_serif {
            return;
        }

        let sans_pack = load_fonts_for_family("sans-serif").expect("sans pack");
        let serif_only = load_fonts_for_family("serif").expect("serif-only pack");
        let serif_with_sans_fallback =
            load_fonts_for_family("serif, sans-serif").expect("serif, sans-serif pack");

        let (m_sans, bmp_sans) = sans_pack.regular.rasterize('R', 32.0);
        let (m_serif, bmp_serif) = serif_only.regular.rasterize('R', 32.0);
        let (m_combo, bmp_combo) = serif_with_sans_fallback.regular.rasterize('R', 32.0);

        assert_eq!(
            (m_combo.width, m_combo.height, bmp_combo.as_slice()),
            (m_serif.width, m_serif.height, bmp_serif.as_slice()),
            "`serif, sans-serif` must resolve installed Serif rather than falling back to Sans"
        );
        if (m_sans.width, m_sans.height, bmp_sans.as_slice())
            != (m_serif.width, m_serif.height, bmp_serif.as_slice())
        {
            assert_ne!(
                bmp_combo, bmp_sans,
                "`serif, sans-serif` unexpectedly rendered with Sans glyphs"
            );
        }

        // Also test explicit named serif followed by sans-serif fallback (e.g. DejaVu Serif)
        if let Some(&installed_serif) =
            plotato_style::font_metrics::SERIF_CANDIDATES
                .iter()
                .find(|&&cand| {
                    plotato_style::font_metrics::query_family_with(
                        sys_db,
                        cand,
                        fontdb::Weight::NORMAL,
                        fontdb::Style::Normal,
                        try_load_font,
                    )
                    .is_some()
                })
        {
            let spec_named = format!("{installed_serif}, Georgia, sans-serif");
            let named_only = load_fonts_for_family(installed_serif).expect("named serif");
            let named_combo = load_fonts_for_family(&spec_named).expect("named serif + fallback");
            let (_, bmp_only) = named_only.regular.rasterize('R', 32.0);
            let (_, bmp_named_combo) = named_combo.regular.rasterize('R', 32.0);
            assert_eq!(
                bmp_named_combo, bmp_only,
                "`{spec_named}` must resolve `{installed_serif}` rather than `sans-serif`"
            );
        }
    }

    #[test]
    fn wgpu_text_compositor_renders_rich_mathtext_primitives_and_glyphs() {
        let mut pixels = vec![255u8; 320 * 120 * 4];
        let label = TextLabel {
            text: r"$\mathbb{E}[\sqrt[3]{x^2+y^2}] = \begin{pmatrix} a & b \\ c & d \end{pmatrix} + \overline{z} + \frac{1}{2}$"
                .to_string(),
            x_pt: 160.0,
            y_pt: 60.0,
            font_size_pt: 12.0,
            weight: FontWeight::Normal,
            color: Color::BLACK,
            align: TextAlign::Center,
            rotation_deg: 0.0,
            border_color: None,
            border_width_pt: 0.0,
            bbox: None,
            linespacing: None,
            italic: false,
            font_family: None,
        };
        composite_labels(&mut pixels, 320, 120, &[label], 72.0).unwrap();
        let dark_pixels = pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[0] < 200 && px[1] < 200 && px[2] < 200)
            .count();
        assert!(
            dark_pixels > 150,
            "expected rich mathtext glyphs & vector strokes to paint > 150 dark pixels, got {dark_pixels}"
        );
    }

    #[test]
    fn thread_local_ascii_cache_matches_concurrent_renders_bit_for_bit() {
        let labels: Vec<TextLabel> = ["-1.50", "0.00", "2.5e-3", "100%", "Panel A (t)"]
            .iter()
            .enumerate()
            .map(|(i, s)| TextLabel {
                text: (*s).to_string(),
                x_pt: 20.0 + (i as f64) * 52.0,
                y_pt: 24.0,
                font_size_pt: 9.0,
                weight: if i == 4 {
                    FontWeight::Bold
                } else {
                    FontWeight::Normal
                },
                color: Color::BLACK,
                align: TextAlign::Center,
                rotation_deg: 0.0,
                border_color: None,
                border_width_pt: 0.0,
                bbox: None,
                linespacing: None,
                italic: false,
                font_family: None,
            })
            .collect();
        let mut expected = vec![255u8; 320 * 64 * 4];
        composite_labels_premul_with_family(&mut expected, 320, 64, &labels, 150.0, "", None)
            .unwrap();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let lbls = labels.clone();
                std::thread::spawn(move || {
                    let mut buf = vec![255u8; 320 * 64 * 4];
                    composite_labels_premul_with_family(&mut buf, 320, 64, &lbls, 150.0, "", None)
                        .unwrap();
                    buf
                })
            })
            .collect();
        for h in handles {
            let got = h.join().unwrap();
            assert_eq!(
                got, expected,
                "thread-local glyph cache must produce bit-identical pixels across threads"
            );
        }
    }
}
