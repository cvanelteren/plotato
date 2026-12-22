//! Pure-Rust CPU rasterizer backend powered by `plotato-export-svg` + `resvg` (`usvg` + `tiny-skia`).
//!
//! Renders any Plotato figure directly to RGBA8 / PNG with zero GPU initialization overhead
//! (no Vulkan/Metal/DX12 adapter discovery or shader compilation) and full visual parity
//! with Plotato's vector SVG backend across 2D, 3D, Geo, WCS, Polar, Ternary, Taylor,
//! Cards, Patches, Hatches, Gradients, and Text.

use std::path::Path;
use std::sync::{Arc, OnceLock, RwLock};

use plotato_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use plotato_layout::{LayoutResult, solve_layout};
use plotato_style::pt_to_px;
use resvg::{tiny_skia, usvg};

use crate::{RgbaImage, WgpuError, encode_png};

/// Standard sans-serif font groups checked directly on disk before scanning the full OS font tree.
///
/// Loading a handful of known sans-serif font files directly avoids walking hundreds of
/// unrelated system fonts (e.g. `/usr/share/fonts/noto` with 1,000+ faces) on cold startup.
pub(crate) const FAST_FONT_GROUPS: &[&[&str]] = &[
    // TeX Gyre Heros (Plotato's primary default sans-serif)
    &[
        "/usr/share/fonts/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    &[
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-regular.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bold.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-italic.otf",
        "/usr/share/fonts/opentype/tex-gyre/texgyreheros-bolditalic.otf",
    ],
    // DejaVu Sans (broad Unicode / Greek / math glyph coverage)
    &[
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/TTF/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-Oblique.ttf",
        "/usr/share/fonts/dejavu/DejaVuSans-BoldOblique.ttf",
    ],
    &[
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
        "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf",
    ],
    // Liberation Sans (metric-compatible Helvetica/Arial + Greek/math)
    &[
        "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/liberation/LiberationSans-BoldItalic.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf",
    ],
    // Noto Sans fallback
    &[
        "/usr/share/fonts/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/noto/NotoSans-Bold.ttf",
    ],
    &[
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
    ],
    // macOS system fonts
    &[
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    ],
    // Windows system fonts
    &[
        r"C:\Windows\Fonts\arial.ttf",
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\ariali.ttf",
        r"C:\Windows\Fonts\arialbi.ttf",
    ],
];

const DEFAULT_SANS_NAMES: &[&str] = &[
    "tex gyre heros",
    "dejavu sans",
    "helvetica",
    "arial",
    "liberation sans",
    "noto sans",
    "sans-serif",
];

struct CachedFontDb {
    db: Arc<usvg::fontdb::Database>,
    default_family: String,
}

type CustomFontDbCache = RwLock<Option<(u64, Arc<CachedFontDb>)>>;

const FAST_EXTRA_MATH_MONO_PATHS: &[&str] = &[
    "/usr/share/fonts/TTF/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuMathTeXGyre.ttf",
    "/usr/share/fonts/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/opentype/tex-gyre-math/texgyretermes-math.otf",
    "/usr/share/fonts/TTF/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/liberation/LiberationMono-Regular.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
];

static FAST_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
static FAST_MATH_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
static FULL_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
static CUSTOM_FAST_FONT_DB: OnceLock<CustomFontDbCache> = OnceLock::new();
static CUSTOM_FULL_FONT_DB: OnceLock<CustomFontDbCache> = OnceLock::new();

fn load_registered_fonts_into_db(db: &mut usvg::fontdb::Database) -> usize {
    let mut loaded = 0usize;
    for path in plotato_style::registered_font_paths() {
        if db.load_font_file(&path).is_ok() {
            loaded += 1;
        }
    }
    for (_name, bytes) in plotato_style::registered_font_bytes() {
        let before = db.len();
        db.load_font_source(usvg::fontdb::Source::Binary(bytes));
        if db.len() > before {
            loaded += 1;
        }
    }
    loaded
}

fn load_fast_system_groups(db: &mut usvg::fontdb::Database) {
    let mut loaded_groups = 0usize;

    for group in FAST_FONT_GROUPS {
        let mut group_loaded = false;
        for &path_str in *group {
            let path = Path::new(path_str);
            if path.is_file() && db.load_font_file(path).is_ok() {
                group_loaded = true;
            }
        }
        if group_loaded {
            loaded_groups += 1;
            // Load at most two families (primary sans + secondary Unicode fallback) for fast init.
            if loaded_groups >= 2 {
                break;
            }
        }
    }

    if db.is_empty() {
        db.load_system_fonts();
    }
}

fn build_fast_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    load_fast_system_groups(&mut db);

    let default_family = pick_default_family(&db);
    db.set_sans_serif_family(default_family.clone());
    db.set_serif_family(default_family.clone());
    db.set_monospace_family(default_family.clone());

    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

fn build_fast_math_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    load_fast_system_groups(&mut db);
    for &path_str in FAST_EXTRA_MATH_MONO_PATHS {
        let path = Path::new(path_str);
        if path.is_file() {
            let _ = db.load_font_file(path);
        }
    }
    let default_family = pick_default_family(&db);
    db.set_sans_serif_family(default_family.clone());
    db.set_serif_family(default_family.clone());
    db.set_monospace_family("DejaVu Sans Mono".to_string());
    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

fn build_full_font_db() -> Arc<CachedFontDb> {
    let mut db = usvg::fontdb::Database::new();
    db.load_system_fonts();
    let default_family = pick_default_family(&db);
    if !default_family.is_empty() {
        db.set_sans_serif_family(default_family.clone());
    }
    Arc::new(CachedFontDb {
        db: Arc::new(db),
        default_family,
    })
}

fn get_or_build_custom_fast_db(generation: u64) -> Arc<CachedFontDb> {
    let lock = CUSTOM_FAST_FONT_DB.get_or_init(|| RwLock::new(None));
    if let Some((cached_gen, cached_db)) = lock.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_gen, cached_db)) = guard.as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut db = usvg::fontdb::Database::new();
    let user_loaded = load_registered_fonts_into_db(&mut db);
    let built = if user_loaded == 0 {
        Arc::clone(FAST_FONT_DB.get_or_init(build_fast_font_db))
    } else {
        load_fast_system_groups(&mut db);
        let default_family = pick_default_family(&db);
        db.set_sans_serif_family(default_family.clone());
        db.set_serif_family(default_family.clone());
        db.set_monospace_family(default_family.clone());
        Arc::new(CachedFontDb {
            db: Arc::new(db),
            default_family,
        })
    };

    *guard = Some((generation, Arc::clone(&built)));
    built
}

fn get_or_build_custom_full_db(generation: u64) -> Arc<CachedFontDb> {
    let lock = CUSTOM_FULL_FONT_DB.get_or_init(|| RwLock::new(None));
    if let Some((cached_gen, cached_db)) = lock.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut guard = lock.write().unwrap_or_else(|e| e.into_inner());
    if let Some((cached_gen, cached_db)) = guard.as_ref()
        && *cached_gen == generation
    {
        return Arc::clone(cached_db);
    }

    let mut db = usvg::fontdb::Database::new();
    let user_loaded = load_registered_fonts_into_db(&mut db);
    let built = if user_loaded == 0 {
        Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db))
    } else {
        db.load_system_fonts();
        let default_family = pick_default_family(&db);
        if !default_family.is_empty() {
            db.set_sans_serif_family(default_family.clone());
        }
        Arc::new(CachedFontDb {
            db: Arc::new(db),
            default_family,
        })
    };

    *guard = Some((generation, Arc::clone(&built)));
    built
}

fn pick_default_family(db: &usvg::fontdb::Database) -> String {
    for candidate in [
        "TeX Gyre Heros",
        "DejaVu Sans",
        "Liberation Sans",
        "Helvetica",
        "Arial",
        "Noto Sans",
    ] {
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(candidate)],
            weight: usvg::fontdb::Weight::NORMAL,
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };
        if db.query(&query).is_some() {
            return candidate.to_string();
        }
    }
    db.faces()
        .next()
        .and_then(|f| f.families.first().map(|(name, _)| name.clone()))
        .unwrap_or_else(|| "sans-serif".to_string())
}

fn is_all_default_sans(requested_families: &[String]) -> bool {
    requested_families.iter().all(|f| {
        let t = f.trim();
        t.is_empty()
            || DEFAULT_SANS_NAMES
                .iter()
                .any(|&name| t.eq_ignore_ascii_case(name))
    })
}

fn select_font_db(requested_families: &[String]) -> Arc<CachedFontDb> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        let fast = FAST_FONT_DB.get_or_init(build_fast_font_db);

        if requested_families.is_empty() || is_all_default_sans(requested_families) {
            return Arc::clone(fast);
        }

        // Only stay on fast DB when the primary requested family is actually loaded in fast DB
        // (so stacks like "Arial, DejaVu Sans Mono" or "TeX Gyre Heros, DejaVu Sans Mono"
        // when the first font is absent load the full DB to resolve the backup family).
        let first = requested_families[0].trim();
        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(first)],
            weight: usvg::fontdb::Weight::NORMAL,
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };
        if !first.is_empty() && fast.db.query(&query).is_some() {
            return Arc::clone(fast);
        }

        return Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db));
    }

    let custom_fast = get_or_build_custom_fast_db(generation);
    if requested_families.is_empty() || is_all_default_sans(requested_families) {
        return custom_fast;
    }

    let first = requested_families[0].trim();
    let query = usvg::fontdb::Query {
        families: &[usvg::fontdb::Family::Name(first)],
        weight: usvg::fontdb::Weight::NORMAL,
        stretch: usvg::fontdb::Stretch::Normal,
        style: usvg::fontdb::Style::Normal,
    };
    if !first.is_empty() && custom_fast.db.query(&query).is_some() {
        return custom_fast;
    }

    get_or_build_custom_full_db(generation)
}

#[inline]
pub(crate) fn unpremultiply_rgba_in_place(pixels: &mut [u8]) {
    for px in pixels.chunks_exact_mut(4) {
        let a = px[3];
        if a == 255 {
            continue;
        }
        if a == 0 {
            px[0] = 0;
            px[1] = 0;
            px[2] = 0;
        } else {
            let a32 = a as u32;
            let half = a32 >> 1;
            px[0] = (((px[0] as u32) * 255 + half) / a32).min(255) as u8;
            px[1] = (((px[1] as u32) * 255 + half) / a32).min(255) as u8;
            px[2] = (((px[2] as u32) * 255 + half) / a32).min(255) as u8;
        }
    }
}

/// Render `spec` at `dpi` into a straight RGBA8 image using the pure-Rust CPU rasterizer
/// (`plotato-export-svg` + `resvg` / `tiny-skia`).
///
/// This path never initializes a GPU adapter or `wgpu` device.
pub fn render_rgba_cpu(spec: &FigureSpec, dpi: f64) -> Result<RgbaImage, WgpuError> {
    let layout = solve_layout(spec)?;
    render_rgba_cpu_with_layout(spec, &layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` into a straight RGBA8 image on CPU.
///
/// Eligible 2D Cartesian figures take the direct `tiny-skia` + `fontdue` fast path
/// ([`crate::cpu_direct::render_rgba_cpu_direct`]); all other figures fall back seamlessly
/// to the full `plotato-export-svg` + `resvg` pipeline ([`render_rgba_cpu_svg_fallback`]).
pub fn render_rgba_cpu_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    if crate::cpu_direct::can_render_direct_cpu(spec, layout) {
        return crate::cpu_direct::render_rgba_cpu_direct(spec, layout, dpi);
    }
    render_rgba_cpu_svg_fallback(spec, layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` via the full `plotato-export-svg` +
/// `resvg` (`usvg` + `tiny-skia`) pipeline.
#[doc(hidden)]
pub fn render_rgba_cpu_svg_fallback(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    if !dpi.is_finite() || dpi <= 0.0 {
        return Err(WgpuError::CpuRaster(format!(
            "dpi must be positive and finite, got {dpi}"
        )));
    }

    let width_f = pt_to_px(layout.figure_width_pt, dpi).round();
    let height_f = pt_to_px(layout.figure_height_pt, dpi).round();
    if !width_f.is_finite() || !height_f.is_finite() || width_f < 1.0 || height_f < 1.0 {
        return Err(WgpuError::CpuRaster(format!(
            "invalid figure dimensions: {}x{} pt at {dpi} DPI",
            layout.figure_width_pt, layout.figure_height_pt
        )));
    }
    let width = width_f as u32;
    let height = height_f as u32;

    let svg = plotato_export_svg::render_svg_with_layout(spec, layout)?;
    let needs_math_or_mono = svg.contains("DejaVu Math TeX Gyre")
        || svg.contains("DejaVu Sans Mono")
        || svg.contains("TeX Gyre Termes Math");
    let cached_fonts = if needs_math_or_mono
        && plotato_style::font_registry_generation() == 0
        && is_all_default_sans(&layout.theme.font_families)
    {
        Arc::clone(FAST_MATH_FONT_DB.get_or_init(build_fast_math_font_db))
    } else {
        select_font_db(&layout.theme.font_families)
    };

    let opts = usvg::Options {
        dpi: dpi as f32,
        font_family: cached_fonts.default_family.clone(),
        fontdb: Arc::clone(&cached_fonts.db),
        ..usvg::Options::default()
    };

    let tree = usvg::Tree::from_str(&svg, &opts)
        .map_err(|e| WgpuError::CpuRaster(format!("SVG parse failed: {e}")))?;

    let mut pixmap = tiny_skia::Pixmap::new(width, height).ok_or_else(|| {
        WgpuError::CpuRaster(format!("failed to allocate {width}x{height} RGBA pixmap"))
    })?;

    let tree_size = tree.size();
    let sx = width as f32 / tree_size.width().max(1e-3);
    let sy = height as f32 / tree_size.height().max(1e-3);

    resvg::render(
        &tree,
        tiny_skia::Transform::from_scale(sx, sy),
        &mut pixmap.as_mut(),
    );

    let mut pixels = pixmap.take();
    if layout.theme.figure_facecolor.a < 0.999 {
        unpremultiply_rgba_in_place(&mut pixels);
    }

    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// Render `spec` at `dpi` and encode as RGBA8 PNG bytes using the pure-Rust CPU rasterizer.
pub fn render_png_cpu(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_cpu(spec, dpi)?;
    encode_png(&img)
}

/// Render `spec` with a pre-solved `layout` at `dpi` and encode as RGBA8 PNG bytes on CPU.
pub fn render_png_cpu_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_cpu_with_layout(spec, layout, dpi)?;
    encode_png(&img)
}

/// Pure-Rust CPU [`RenderBackend`] powered by `plotato-export-svg` and `resvg` (`tiny-skia`).
///
/// Produces RGBA8 PNG bytes without initializing a GPU context.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuRasterBackend;

impl RenderBackend for CpuRasterBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::Cpu
    }

    fn name(&self) -> &'static str {
        "cpu"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
            options.dpi
        } else {
            spec.dpi
        };
        let layout = solve_layout(spec).map_err(|e| e.to_string())?;
        let img = if crate::cpu_direct::can_render_direct_cpu(spec, &layout) {
            crate::cpu_direct::render_rgba_cpu_direct_with_decimation(
                spec,
                &layout,
                dpi,
                options.decimate_lines,
            )
            .map_err(|e| e.to_string())?
        } else {
            render_rgba_cpu_svg_fallback(spec, &layout, dpi).map_err(|e| e.to_string())?
        };
        encode_png(&img)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

#[cfg(test)]
pub(crate) static TEST_FONT_MUTEX: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    use plotato_core::{
        AxesProjection, Camera3D, CardSpec, GeoProjection, GuideTarget, LegendLocation, SeriesSpec,
        Side, apply_card,
    };
    use plotato_style::{Color, Theme, pt_to_px};

    fn count_non_bg_pixels(img: &RgbaImage, bg: [u8; 4]) -> usize {
        img.pixels
            .chunks_exact(4)
            .filter(|px| {
                (px[0] as i16 - bg[0] as i16).abs() > 3
                    || (px[1] as i16 - bg[1] as i16).abs() > 3
                    || (px[2] as i16 - bg[2] as i16).abs() > 3
            })
            .count()
    }

    fn make_2x2_benchmark_figure() -> FigureSpec {
        let mut fig = FigureSpec::subplots(2, 2).with_suptitle("CPU Raster 2x2 Benchmark");
        let xs: Vec<f64> = (0..100).map(|i| i as f64 * 0.1).collect();
        let ys1: Vec<f64> = xs.iter().map(|&x| x.sin()).collect();
        let ys2: Vec<f64> = xs.iter().map(|&x| x.cos()).collect();
        fig.add_line(0, xs.clone(), ys1, Some("sin(x)")).unwrap();
        fig.add_line(0, xs.clone(), ys2, Some("cos(x)")).unwrap();
        fig.axes_mut(0)
            .unwrap()
            .set_title("Waves")
            .set_xlabel("x")
            .set_ylabel("y");
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

        fig.add_scatter(
            1,
            vec![1.0, 2.0, 3.0, 4.0, 5.0],
            vec![1.2, 2.8, 1.9, 3.7, 4.2],
            Some("Obs"),
        )
        .unwrap();
        fig.axes_mut(1).unwrap().set_title("Scatter");

        fig.axes_mut(2)
            .unwrap()
            .add_bar(
                vec![0.0, 1.0, 2.0, 3.0],
                vec![2.5, 4.1, 1.8, 3.3],
                0.6,
                Some("Counts"),
                &Theme::ultraplot(),
            )
            .set_title("Bars");

        fig.axes_mut(3)
            .unwrap()
            .add_series(SeriesSpec::Image {
                data: (0..25).map(|i| i as f64).collect(),
                nrows: 5,
                ncols: 5,
                extent: Some([0.0, 5.0, 0.0, 5.0]),
                colormap: "Viridis".into(),
                vmin: Some(0.0),
                vmax: Some(24.0),
                origin_lower: true,
                interpolation: plotato_core::Interpolation::Nearest,
                alpha: 1.0,
                label: None,
                zorder: 0,
            })
            .set_title("Heatmap");
        fig.add_colorbar(
            GuideTarget::Axes(3),
            Side::Right,
            "Viridis",
            0.0,
            24.0,
            Some("Value"),
        );
        fig
    }

    #[test]
    fn cpu_raster_png_header_dimensions_and_2d_pixels() {
        let fig = make_2x2_benchmark_figure();
        let dpi = 150.0;
        let layout = solve_layout(&fig).unwrap();
        let expected_w = pt_to_px(layout.figure_width_pt, dpi).round().max(1.0) as u32;
        let expected_h = pt_to_px(layout.figure_height_pt, dpi).round().max(1.0) as u32;

        let t_cold = Instant::now();
        let png = render_png_cpu(&fig, dpi).unwrap();
        let cold_ms = t_cold.elapsed().as_secs_f64() * 1000.0;

        let t_warm = Instant::now();
        let png_warm = render_png_cpu(&fig, dpi).unwrap();
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1000.0;

        let img = render_rgba_cpu(&fig, dpi).unwrap();
        eprintln!(
            "[plotato-cpu-raster] 2x2 {expected_w}x{expected_h} PNG: cold={cold_ms:.2} ms, warm={warm_ms:.2} ms ({} bytes)",
            png.len()
        );

        assert!(png.len() > 256);
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png_warm[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(img.width, expected_w);
        assert_eq!(img.height, expected_h);
        assert_eq!(img.pixels.len(), (expected_w * expected_h * 4) as usize);

        let non_bg = count_non_bg_pixels(&img, [255, 255, 255, 255]);
        assert!(
            non_bg > 2000,
            "2x2 CPU render looks blank (non_bg={non_bg})"
        );
    }

    #[test]
    fn cpu_raster_single_plot_latency_and_themes() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("CPU 1x1 Single Plot");
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![0.2, 1.4, 0.8, 2.2, 1.9],
            Some("Signal"),
        )
        .unwrap();
        fig.axes_mut(0)
            .unwrap()
            .set_title("Wave")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude");

        let t0 = Instant::now();
        let png_first = render_png_cpu(&fig, 150.0).unwrap();
        let first_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let t1 = Instant::now();
        let png_second = render_png_cpu(&fig, 150.0).unwrap();
        let second_ms = t1.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "[plotato-cpu-raster] 1x1 @150 DPI PNG: first={first_ms:.2} ms, second={second_ms:.2} ms"
        );

        assert_eq!(&png_first[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png_second[..8], b"\x89PNG\r\n\x1a\n");

        // Dark theme
        let mut dark_fig = fig.clone();
        dark_fig.theme = Theme::dark();
        let dark_img = render_rgba_cpu(&dark_fig, 120.0).unwrap();
        let dark_bg = dark_fig.theme.figure_facecolor.to_rgba8();
        assert!(count_non_bg_pixels(&dark_img, dark_bg) > 400);

        // Transparent figure background exercises un-premultiplication path
        let mut trans_fig = fig.clone();
        trans_fig.theme.figure_facecolor = Color::rgba(0.0, 0.0, 0.0, 0.0);
        let trans_img = render_rgba_cpu(&trans_fig, 100.0).unwrap();
        assert_eq!(
            trans_img.pixels[3], 0,
            "corner pixel should stay transparent"
        );
        let opaque_pixels = trans_img
            .pixels
            .chunks_exact(4)
            .filter(|px| px[3] > 200)
            .count();
        assert!(opaque_pixels > 500, "plot content should remain visible");
    }

    #[test]
    fn cpu_raster_3d_geo_and_card_plots_render_non_blank() {
        // 3D surface plot
        let mut fig3d = FigureSpec::subplots(1, 1).with_suptitle("CPU 3D Surface");
        {
            let ax = fig3d.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D::default());
            ax.set_title("3D Wave");
            let n = 8usize;
            let xs: Vec<f64> = (0..n)
                .map(|i| -1.0 + 2.0 * i as f64 / (n - 1) as f64)
                .collect();
            let ys = xs.clone();
            let mut zs = Vec::with_capacity(n * n);
            for &y in &ys {
                for &x in &xs {
                    zs.push((x * x + y * y).cos());
                }
            }
            ax.add_series(SeriesSpec::Surface3D {
                x: xs,
                y: ys,
                z: zs,
                nrows: n,
                ncols: n,
                colormap: "Fire".into(),
                vmin: None,
                vmax: None,
                wireframe: true,
                alpha: 1.0,
                label: None,
            });
        }
        let img3d = render_rgba_cpu(&fig3d, 120.0).unwrap();
        assert!(count_non_bg_pixels(&img3d, [255, 255, 255, 255]) > 1000);
        let png3d = encode_png(&img3d).unwrap();
        assert_eq!(&png3d[..8], b"\x89PNG\r\n\x1a\n");

        // Geo map plot
        let mut fig_geo = FigureSpec::subplots(1, 1).with_suptitle("CPU Geo Map");
        {
            let ax = fig_geo.axes_mut(0).unwrap();
            ax.projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#d8ebf7").unwrap()),
                land_color: Some(Color::from_hex("#d9d5c8").unwrap()),
                show_borders: false,
                show_rivers: false,
                center_lon: 0.0,
                lonlim: None,
                latlim: None,
                boundinglat: None,
                lon_step: None,
                lat_step: None,
                show_labels: false,
                show_lon_labels: None,
                show_lat_labels: None,
                dms: false,
                show_lakes: false,
                round_boundary: true,
                show_minor_graticules: None,
                coast_color: None,
                border_color: None,
                river_color: None,
                lake_color: None,
                show_innerborders: false,
                innerborders_color: None,
            };
            ax.set_title("World");
        }
        let img_geo = render_rgba_cpu(&fig_geo, 120.0).unwrap();
        assert!(count_non_bg_pixels(&img_geo, [255, 255, 255, 255]) > 1500);

        // Callout card plot
        let mut fig_card = FigureSpec::subplots(1, 1).with_suptitle("CPU Card");
        {
            let ax = fig_card.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            let mut card = CardSpec::new(1.0, 2.0, 8.0, 6.0);
            card.title = Some("Latency".to_string());
            card.body = Some("CPU raster < 30 ms".to_string());
            apply_card(ax, &card, false);
        }
        let img_card = render_rgba_cpu(&fig_card, 120.0).unwrap();
        assert!(count_non_bg_pixels(&img_card, [255, 255, 255, 255]) > 1000);
    }

    #[test]
    fn cpu_raster_backend_trait_and_dpi_validation() {
        let fig = make_2x2_benchmark_figure();
        let backend = CpuRasterBackend;
        assert_eq!(backend.kind(), BackendKind::Cpu);
        assert_eq!(backend.name(), "cpu");

        let out = backend.render(&fig, &RenderOptions::fast(100.0)).unwrap();
        match out {
            RenderOutput::Png(bytes) => {
                assert_eq!(&bytes[..8], b"\x89PNG\r\n\x1a\n");
            }
            other => panic!("expected RenderOutput::Png, got {other:?}"),
        }

        assert!(render_rgba_cpu(&fig, 0.0).is_err());
        assert!(render_rgba_cpu(&fig, -72.0).is_err());
        assert!(render_rgba_cpu(&fig, f64::NAN).is_err());
    }

    struct CpuFontRegistryGuard;

    impl Drop for CpuFontRegistryGuard {
        fn drop(&mut self) {
            plotato_style::clear_registered_fonts();
        }
    }

    fn find_system_ttf_for_test() -> Option<std::path::PathBuf> {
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
    fn cpu_select_font_db_tracks_runtime_font_registration_and_invalidation() {
        let _lock = TEST_FONT_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        plotato_style::clear_registered_fonts();
        let _guard = CpuFontRegistryGuard;

        // Invalid path and empty bytes are handled cleanly without breaking CPU rendering.
        assert!(plotato_style::register_font_file("/nonexistent/plotato_font.ttf").is_err());
        assert_eq!(plotato_style::register_font_bytes("Empty", Vec::new()), 0);

        // Registering unparseable bytes bumps generation but safely falls back to fast system fonts.
        let gen_before = plotato_style::font_registry_generation();
        assert_eq!(
            plotato_style::register_font_bytes("BogusFont", b"not-a-valid-sfnt".to_vec()),
            1
        );
        let gen_bogus = plotato_style::font_registry_generation();
        assert!(gen_bogus > gen_before);
        let db_bogus = select_font_db(&[]);
        assert!(!db_bogus.db.is_empty());

        // Clear and test with a real system font file + temp dir + bytes if available on host.
        plotato_style::clear_registered_fonts();
        let gen_cleared = plotato_style::font_registry_generation();
        assert!(gen_cleared > gen_bogus);

        if let Some(sys_ttf) = find_system_ttf_for_test() {
            let db_before = select_font_db(&[]);
            assert_eq!(plotato_style::register_font_file(&sys_ttf).unwrap(), 1);
            let gen_file = plotato_style::font_registry_generation();
            assert!(gen_file > gen_cleared);

            let db_after_file = select_font_db(&[]);
            assert!(!Arc::ptr_eq(&db_before, &db_after_file));
            assert!(!db_after_file.db.is_empty());

            // Cache hit at the same generation returns the exact same Arc<CachedFontDb>.
            let db_cached = select_font_db(&[]);
            assert!(Arc::ptr_eq(&db_after_file, &db_cached));

            // Also verify register_font_bytes with real font bytes triggers invalidation and renders cleanly.
            let raw_bytes = std::fs::read(&sys_ttf).unwrap();
            plotato_style::clear_registered_fonts();
            assert_eq!(
                plotato_style::register_font_bytes("RuntimeTestSans", raw_bytes),
                1
            );
            let db_after_bytes = select_font_db(&[]);
            assert!(!Arc::ptr_eq(&db_after_file, &db_after_bytes));

            let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Runtime Registered Font");
            fig.add_line(0, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], Some("A"))
                .unwrap();
            let png = render_png_cpu(&fig, 100.0).unwrap();
            assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        }
    }

    fn compute_luminance_ssim(a: &RgbaImage, b: &RgbaImage) -> (f64, f64) {
        assert_eq!(a.width, b.width);
        assert_eq!(a.height, b.height);
        assert_eq!(a.pixels.len(), b.pixels.len());
        let n = (a.width as usize) * (a.height as usize);
        let mut lum_a = Vec::with_capacity(n);
        let mut lum_b = Vec::with_capacity(n);
        let mut sum_abs = 0.0_f64;
        for (pa, pb) in a.pixels.chunks_exact(4).zip(b.pixels.chunks_exact(4)) {
            let la = 0.299 * pa[0] as f64 + 0.587 * pa[1] as f64 + 0.114 * pa[2] as f64;
            let lb = 0.299 * pb[0] as f64 + 0.587 * pb[1] as f64 + 0.114 * pb[2] as f64;
            lum_a.push(la);
            lum_b.push(lb);
            sum_abs += (pa[0] as f64 - pb[0] as f64).abs()
                + (pa[1] as f64 - pb[1] as f64).abs()
                + (pa[2] as f64 - pb[2] as f64).abs()
                + (pa[3] as f64 - pb[3] as f64).abs();
        }
        let mad = sum_abs / ((n * 4) as f64);

        // Global + 8x8 windowed luminance SSIM (standard Wang et al. constants for [0, 255])
        let c1 = (0.01_f64 * 255.0).powi(2);
        let c2 = (0.03_f64 * 255.0).powi(2);
        let w = a.width as usize;
        let h = a.height as usize;
        let win = 8usize;
        let mut ssim_sum = 0.0_f64;
        let mut win_count = 0usize;
        for by in (0..h).step_by(win) {
            let y1 = (by + win).min(h);
            for bx in (0..w).step_by(win) {
                let x1 = (bx + win).min(w);
                let mut cnt = 0.0_f64;
                let mut mu_a = 0.0_f64;
                let mut mu_b = 0.0_f64;
                for y in by..y1 {
                    let row = y * w;
                    for x in bx..x1 {
                        mu_a += lum_a[row + x];
                        mu_b += lum_b[row + x];
                        cnt += 1.0;
                    }
                }
                mu_a /= cnt;
                mu_b /= cnt;
                let mut var_a = 0.0_f64;
                let mut var_b = 0.0_f64;
                let mut cov = 0.0_f64;
                for y in by..y1 {
                    let row = y * w;
                    for x in bx..x1 {
                        let da = lum_a[row + x] - mu_a;
                        let db = lum_b[row + x] - mu_b;
                        var_a += da * da;
                        var_b += db * db;
                        cov += da * db;
                    }
                }
                var_a /= cnt;
                var_b /= cnt;
                cov /= cnt;
                let num = (2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2);
                let den = (mu_a * mu_a + mu_b * mu_b + c1) * (var_a + var_b + c2);
                ssim_sum += num / den;
                win_count += 1;
            }
        }
        (ssim_sum / (win_count.max(1) as f64), mad)
    }

    fn assert_direct_matches_svg_fallback(name: &str, fig: &FigureSpec, dpi: f64, min_ssim: f64) {
        let layout = solve_layout(fig).unwrap();
        assert!(
            crate::cpu_direct::can_render_direct_cpu(fig, &layout),
            "{name}: expected can_render_direct_cpu == true"
        );
        let t_direct = Instant::now();
        let direct = crate::cpu_direct::render_rgba_cpu_direct(fig, &layout, dpi).unwrap();
        let direct_ms = t_direct.elapsed().as_secs_f64() * 1000.0;

        let t_svg = Instant::now();
        let fallback = render_rgba_cpu_svg_fallback(fig, &layout, dpi).unwrap();
        let svg_ms = t_svg.elapsed().as_secs_f64() * 1000.0;

        assert_eq!(direct.width, fallback.width, "{name}: width mismatch");
        assert_eq!(direct.height, fallback.height, "{name}: height mismatch");

        let (ssim, mad) = compute_luminance_ssim(&direct, &fallback);
        eprintln!(
            "[cpu-direct parity] {name}: direct={direct_ms:.2}ms vs svg={svg_ms:.2}ms | SSIM={ssim:.4}, MAD={mad:.2}"
        );
        assert!(
            ssim >= min_ssim,
            "{name}: SSIM {ssim:.4} < {min_ssim:.2} (MAD={mad:.2})"
        );
    }

    #[test]
    fn cpu_direct_parity_and_speed_across_standard_2d_plots() {
        let dpi = 150.0;

        // 1. 1k line
        let mut fig_1k = FigureSpec::subplots(1, 1);
        let xs1k: Vec<f64> = (0..1_000).map(|i| i as f64 * 0.01).collect();
        let ys1k: Vec<f64> = xs1k.iter().map(|&x| (x * 2.0).sin()).collect();
        fig_1k.add_line(0, xs1k, ys1k, Some("Signal")).unwrap();
        fig_1k
            .axes_mut(0)
            .unwrap()
            .set_title("1k Line")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude");
        assert_direct_matches_svg_fallback("1k_line", &fig_1k, dpi, 0.90);

        // 2. 100k line
        let mut fig_100k = FigureSpec::subplots(1, 1);
        let xs100k: Vec<f64> = (0..100_000).map(|i| i as f64 * 0.0001).collect();
        let ys100k: Vec<f64> = xs100k
            .iter()
            .map(|&x| (x * 4.0).sin() + 0.25 * (x * 23.0).cos())
            .collect();
        fig_100k.add_line(0, xs100k, ys100k, None).unwrap();
        fig_100k.axes_mut(0).unwrap().set_title("100k Line");
        assert_direct_matches_svg_fallback("100k_line", &fig_100k, dpi, 0.90);

        // 3. 2x2 grid (line, scatter, bar, heatmap + legend + colorbar)
        let fig_2x2 = make_2x2_benchmark_figure();
        assert_direct_matches_svg_fallback("2x2_grid", &fig_2x2, dpi, 0.90);

        // 4. 1k scatter (uniform marker stamp fast path)
        let mut fig_scatter = FigureSpec::subplots(1, 1);
        let sx: Vec<f64> = (0..1_000)
            .map(|i| ((i * 73) % 1000) as f64 / 100.0)
            .collect();
        let sy: Vec<f64> = (0..1_000)
            .map(|i| ((i * 197 + 13) % 1000) as f64 / 100.0)
            .collect();
        fig_scatter.add_scatter(0, sx, sy, Some("Points")).unwrap();
        fig_scatter.axes_mut(0).unwrap().set_title("1k Scatter");
        assert_direct_matches_svg_fallback("1k_scatter", &fig_scatter, dpi, 0.90);

        // 5. Bar chart
        let mut fig_bar = FigureSpec::subplots(1, 1);
        fig_bar
            .add_bar(
                0,
                vec![0.0, 1.0, 2.0, 3.0, 4.0],
                vec![3.2, 5.1, 2.4, 4.7, 3.8],
                0.65,
                Some("Sales"),
            )
            .unwrap();
        fig_bar
            .axes_mut(0)
            .unwrap()
            .set_title("Bar Chart")
            .set_xlabel("Category")
            .set_ylabel("Value");
        assert_direct_matches_svg_fallback("bar_chart", &fig_bar, dpi, 0.90);

        // 6. FillBetween
        let mut fig_fill = FigureSpec::subplots(1, 1);
        let theme = fig_fill.theme.clone();
        let fx: Vec<f64> = (0..80).map(|i| i as f64 * 0.1).collect();
        let fy1: Vec<f64> = fx.iter().map(|&x| x.sin() + 0.5).collect();
        let fy2: Vec<f64> = fx.iter().map(|&x| x.sin() - 0.5).collect();
        fig_fill
            .axes_mut(0)
            .unwrap()
            .add_fill_between(fx.clone(), fy1, fy2, Some("Band"), &theme)
            .add_line(
                fx.clone(),
                fx.iter().map(|&x| x.sin()).collect(),
                Some("Mean"),
                &theme,
            )
            .set_title("Fill Between");
        assert_direct_matches_svg_fallback("fill_between", &fig_fill, dpi, 0.90);

        // 7. Dark theme + log scale
        let mut fig_dark_log = FigureSpec::subplots(1, 1);
        fig_dark_log.theme = Theme::dark();
        let lx: Vec<f64> = (0..50).map(|i| 10_f64.powf(i as f64 * 0.08)).collect();
        let ly: Vec<f64> = lx.iter().map(|&x| x.powf(1.3)).collect();
        fig_dark_log.add_line(0, lx, ly, Some("Power Law")).unwrap();
        {
            let ax = fig_dark_log.axes_mut(0).unwrap();
            ax.config.xscale = plotato_core::ScaleKind::Log { base: 10.0 };
            ax.config.yscale = plotato_core::ScaleKind::Log { base: 10.0 };
            ax.config.grid_x = Some(true);
            ax.config.grid_y = Some(true);
            ax.set_title("Dark Log Scale");
        }
        assert_direct_matches_svg_fallback("dark_log_scale", &fig_dark_log, dpi, 0.90);

        // 8. Histogram
        let mut fig_hist = FigureSpec::subplots(1, 1);
        let h_theme = fig_hist.theme.clone();
        let samples: Vec<f64> = (0..300)
            .map(|i| {
                let u = ((i * 37 + 11) % 300) as f64 / 300.0;
                let v = ((i * 97 + 29) % 300) as f64 / 300.0;
                (u + v) * 5.0
            })
            .collect();
        fig_hist
            .axes_mut(0)
            .unwrap()
            .add_histogram(samples, 16, Some("Dist"), &h_theme)
            .set_title("Histogram");
        assert_direct_matches_svg_fallback("histogram", &fig_hist, dpi, 0.90);

        // 9. NaN gaps + ErrorBar
        let mut fig_nan = FigureSpec::subplots(1, 1);
        fig_nan
            .add_line(
                0,
                vec![0.0, 1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0],
                vec![1.0, 2.5, 1.8, f64::NAN, 2.2, 3.4, 2.9],
                Some("Gapped"),
            )
            .unwrap();
        fig_nan
            .axes_mut(0)
            .unwrap()
            .add_series(SeriesSpec::ErrorBar {
                x: vec![0.5, 2.0, 4.5, 5.5],
                y: vec![1.5, 1.8, 2.5, 3.1],
                xerr: Some(vec![0.15, 0.2, 0.15, 0.2]),
                yerr: Some(vec![0.3, 0.4, 0.35, 0.25]),
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.1,
                capsize: 3.0,
                xerr_low: None,
                yerr_low: None,
                ecolor: None,
                elinewidth: None,
                capthick: None,
                marker: plotato_style::MarkerShape::Diamond,
                markersize: 4.0,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
        assert_direct_matches_svg_fallback("nan_gaps_and_errorbar", &fig_nan, dpi, 0.90);
    }

    #[test]
    fn cpu_direct_eligibility_gate_rejects_unsupported_features_and_falls_back_cleanly() {
        // 1. 3D projection -> ineligible
        let mut fig3d = FigureSpec::subplots(1, 1);
        fig3d.axes_mut(0).unwrap().projection = AxesProjection::ThreeD(Camera3D::default());
        let l3d = solve_layout(&fig3d).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig3d, &l3d));
        assert!(render_rgba_cpu_with_layout(&fig3d, &l3d, 100.0).is_ok());

        // 2. Polar projection -> ineligible
        let mut fig_polar = FigureSpec::subplots(1, 1);
        fig_polar.axes_mut(0).unwrap().projection = AxesProjection::Polar;
        let lp = solve_layout(&fig_polar).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_polar, &lp));
        assert!(render_rgba_cpu_with_layout(&fig_polar, &lp, 100.0).is_ok());

        // 3. Inset axes -> ineligible
        let mut fig_inset = FigureSpec::subplots(1, 1);
        fig_inset
            .add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 0.5], None)
            .unwrap();
        let inset_ax = plotato_core::AxesSpec::new(
            1,
            plotato_core::GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        fig_inset
            .axes_mut(0)
            .unwrap()
            .insets
            .push(plotato_core::InsetSpec {
                bounds_frac: [0.5, 0.5, 0.4, 0.4],
                indicate_zoom: false,
                indicator_color: Color::BLACK,
                indicator_linewidth: None,
                indicator_facecolor: None,
                indicator_dashed: false,
                axes: Box::new(inset_ax),
            });
        let li = solve_layout(&fig_inset).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_inset, &li));
        assert!(render_rgba_cpu_with_layout(&fig_inset, &li, 100.0).is_ok());

        // 4. Mathtext ($...$) and \ce{...} -> ineligible
        let mut fig_math = FigureSpec::subplots(1, 1);
        fig_math
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_math.axes_mut(0).unwrap().set_xlabel("Time ($t$)");
        let lm = solve_layout(&fig_math).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_math, &lm));
        assert!(render_rgba_cpu_with_layout(&fig_math, &lm, 100.0).is_ok());

        let mut fig_chem = FigureSpec::subplots(1, 1);
        fig_chem
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_chem.axes_mut(0).unwrap().set_title(r"\ce{H2O + CO2}");
        let lc = solve_layout(&fig_chem).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_chem, &lc));
        assert!(render_rgba_cpu_with_layout(&fig_chem, &lc, 100.0).is_ok());

        // 5. Rotated tick labels -> ineligible
        let mut fig_rot = FigureSpec::subplots(1, 1);
        fig_rot
            .add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], None)
            .unwrap();
        fig_rot.axes_mut(0).unwrap().config.tick_rotation_x = 45.0;
        let lr = solve_layout(&fig_rot).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_rot, &lr));
        assert!(render_rgba_cpu_with_layout(&fig_rot, &lr, 100.0).is_ok());

        // 6. Custom hatch -> ineligible
        let mut fig_hatch = FigureSpec::subplots(1, 1);
        fig_hatch.axes_mut(0).unwrap().add_series(SeriesSpec::Bar {
            positions: vec![0.0, 1.0],
            heights: vec![1.0, 2.0],
            bottoms: None,
            width: 0.5,
            horizontal: false,
            color: Color::BLACK,
            edgecolor: None,
            edgewidth: 0.0,
            alpha: 1.0,
            label: None,
            category_labels: None,
            hatch: plotato_style::HatchPattern::Slash,
            zorder: 1,
        });
        let lh = solve_layout(&fig_hatch).unwrap();
        assert!(!crate::cpu_direct::can_render_direct_cpu(&fig_hatch, &lh));
        assert!(render_rgba_cpu_with_layout(&fig_hatch, &lh, 100.0).is_ok());
    }

    fn count_red_pixels_in_rect(img: &RgbaImage, x0: u32, y0: u32, x1: u32, y1: u32) -> usize {
        let mut count = 0usize;
        let x1 = x1.min(img.width);
        let y1 = y1.min(img.height);
        for y in y0..y1 {
            for x in x0..x1 {
                let idx = ((y * img.width + x) * 4) as usize;
                let r = img.pixels[idx];
                let g = img.pixels[idx + 1];
                let b = img.pixels[idx + 2];
                // Distinctly red line/marker ink against white background
                if r > 150 && (r as i16 - g as i16) > 60 && (r as i16 - b as i16) > 60 {
                    count += 1;
                }
            }
        }
        count
    }

    #[test]
    fn cpu_direct_preserves_right_edge_spikes_ascending_and_descending() {
        let dpi = 120.0;
        let red = Color::from_hex("#d62728").unwrap();
        let n = 5_000usize;

        for descending in [false, true] {
            let mut fig = FigureSpec::subplots(1, 1);
            let mut xs: Vec<f64> = (0..n).map(|i| i as f64).collect();
            let mut ys: Vec<f64> = vec![0.0; n];
            // Place a tall spike right on the exact right boundary x == (n - 1)
            ys[n - 1] = 10.0;
            if descending {
                xs.reverse();
                ys.reverse();
            }
            {
                let ax = fig.axes_mut(0).unwrap();
                ax.set_xlim(0.0, (n - 1) as f64).set_ylim(-1.0, 11.0);
                ax.config.grid_x = Some(false);
                ax.config.grid_y = Some(false);
                ax.add_series(SeriesSpec::Line {
                    x: xs,
                    y: ys,
                    label: None,
                    color: red,
                    linewidth: 2.0,
                    linestyle: plotato_style::LineStyle::Solid,
                    marker: plotato_style::MarkerShape::None,
                    markersize: 0.0,
                    markerfacecolor: None,
                    markeredgecolor: None,
                    markeredgewidth: None,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    alpha: 1.0,
                    step: plotato_core::StepMode::None,
                    zorder: 2,
                });
            }

            let layout = solve_layout(&fig).unwrap();
            assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
            let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();

            let pb = layout.axes[0].plot_box;
            let sx = img.width as f64 / layout.figure_width_pt;
            let sy = img.height as f64 / layout.figure_height_pt;
            let right_x = (pb.right() * sx).round() as u32;
            let top_y = (pb.y * sy).round() as u32;
            let mid_y = (pb.center_y() * sy).round() as u32;

            // Upper half of the rightmost 6-pixel strip must contain the vertical spike ink!
            let spike_px = count_red_pixels_in_rect(
                &img,
                right_x.saturating_sub(6),
                top_y,
                right_x + 2,
                mid_y,
            );
            assert!(
                spike_px >= 15,
                "right-edge spike dropped (descending={descending}): only {spike_px} red px in upper-right strip"
            );
        }
    }

    #[test]
    fn cpu_direct_preserves_thick_stroke_spikes_just_outside_left_and_right_edges() {
        // Reproduces thick-stroke (5 pt) spike positioned slightly past xlim=[0, 1]
        // (within 0.5 * lw_px of plot_box edge) across all 4 (edge x direction) combos.
        let dpi = 150.0;
        let red = Color::from_hex("#d62728").unwrap();
        let n = 5_000usize;

        for (right_edge, descending) in [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut fig = FigureSpec::subplots(1, 1).with_size_in(5.0, 3.0);
            let mut xs: Vec<f64> = if right_edge {
                (0..n)
                    .map(|i| 1.00065 * (i as f64) / ((n - 1) as f64))
                    .collect()
            } else {
                (0..n)
                    .map(|i| -0.00065 + 1.00065 * (i as f64) / ((n - 1) as f64))
                    .collect()
            };
            let mut ys = vec![0.25_f64; n];
            if right_edge {
                // Spike at x ≈ 1.00045 (just outside right edge, well within half of 5pt stroke)
                ys[n - 2] = 0.90;
            } else {
                // Spike at x ≈ -0.00045 (just outside left edge, well within half of 5pt stroke)
                ys[1] = 0.90;
            }
            if descending {
                xs.reverse();
                ys.reverse();
            }

            {
                let ax = fig.axes_mut(0).unwrap();
                ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
                ax.config.spines = Some(plotato_style::SpineVisibility {
                    left: false,
                    right: false,
                    top: false,
                    bottom: false,
                });
                ax.config.grid_x = Some(false);
                ax.config.grid_y = Some(false);
                ax.add_series(SeriesSpec::Line {
                    x: xs,
                    y: ys,
                    label: None,
                    color: red,
                    linewidth: 5.0,
                    linestyle: plotato_style::LineStyle::Solid,
                    marker: plotato_style::MarkerShape::None,
                    markersize: 0.0,
                    markerfacecolor: None,
                    markeredgecolor: None,
                    markeredgewidth: None,
                    dash_pattern: None,
                    dash_offset: None,
                    capstyle: None,
                    alpha: 1.0,
                    step: plotato_core::StepMode::None,
                    zorder: 2,
                });
            }

            let layout = solve_layout(&fig).unwrap();
            assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));

            let direct_dec = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
            let direct_full = crate::cpu_direct::render_rgba_cpu_direct_with_decimation(
                &fig, &layout, dpi, false,
            )
            .unwrap();
            let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();

            let pb = layout.axes[0].plot_box;
            let sx = direct_dec.width as f64 / layout.figure_width_pt;
            let sy = direct_dec.height as f64 / layout.figure_height_pt;
            let left_x = (pb.x * sx).floor() as u32;
            let right_x = (pb.right() * sx).ceil() as u32;
            let top_y = (pb.y * sy).floor() as u32;
            let mid_y = (pb.center_y() * sy).round() as u32;

            let (strip_x0, strip_x1) = if right_edge {
                (right_x.saturating_sub(12), right_x + 2)
            } else {
                (left_x.saturating_sub(2), left_x + 12)
            };

            let dec_px = count_red_pixels_in_rect(&direct_dec, strip_x0, top_y, strip_x1, mid_y);
            let full_px = count_red_pixels_in_rect(&direct_full, strip_x0, top_y, strip_x1, mid_y);
            let svg_px = count_red_pixels_in_rect(&fallback, strip_x0, top_y, strip_x1, mid_y);

            assert!(
                svg_px >= 50 && full_px >= 50,
                "expected baseline spike ink (right_edge={right_edge}, descending={descending}): svg={svg_px}, full={full_px}"
            );
            assert!(
                dec_px >= (full_px * 8 / 10).max(50),
                "thick-stroke spike just outside edge dropped (right_edge={right_edge}, descending={descending}): dec={dec_px} vs full={full_px}, svg={svg_px}"
            );
        }
    }

    #[test]
    fn cpu_direct_preserves_1575_short_nan_separated_strokes() {
        let dpi = 120.0;
        let red = Color::from_hex("#d62728").unwrap();
        let num_strokes = 1_575usize;
        let mut xs = Vec::with_capacity(num_strokes * 3);
        let mut ys = Vec::with_capacity(num_strokes * 3);
        // 1,575 short 2-point NaN-separated strokes (4,725 points > 4,000 threshold).
        // Each stroke spans ~0.0005 in [0, 10] (~0.016 px, well below 0.35 px thin_tol!).
        for i in 0..num_strokes {
            let x0 = (i as f64 / num_strokes as f64) * 9.0 + 0.5;
            let y0 = ((i % 45) as f64 / 45.0) * 8.0 + 1.0;
            xs.push(x0);
            ys.push(y0);
            xs.push(x0 + 0.0005);
            ys.push(y0 + 0.0005);
            xs.push(f64::NAN);
            ys.push(f64::NAN);
        }
        assert_eq!(xs.len(), 4_725);

        let mut fig = FigureSpec::subplots(1, 1);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            ax.config.grid_x = Some(false);
            ax.config.grid_y = Some(false);
            ax.add_series(SeriesSpec::Line {
                x: xs,
                y: ys,
                label: None,
                color: red,
                linewidth: 1.5,
                linestyle: plotato_style::LineStyle::Solid,
                marker: plotato_style::MarkerShape::None,
                markersize: 0.0,
                markerfacecolor: None,
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: plotato_core::StepMode::None,
                zorder: 2,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let img = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let red_px = count_red_pixels_in_rect(&img, 0, 0, img.width, img.height);
        assert!(
            red_px >= 1_000,
            "short NaN-separated strokes were dropped: found only {red_px} red px"
        );

        // Also verify RenderOptions { decimate_lines: false } works cleanly via CpuRasterBackend
        let backend = CpuRasterBackend;
        let opts = RenderOptions {
            dpi,
            decimate_lines: false,
            ..RenderOptions::default()
        };
        let out = backend.render(&fig, &opts).unwrap();
        assert!(matches!(out, RenderOutput::Png(bytes) if bytes.starts_with(b"\x89PNG\r\n\x1a\n")));
    }

    #[test]
    fn cpu_direct_large_offset_axes_avoids_f64_cancellation() {
        let dpi = 120.0;
        let red = Color::from_hex("#d62728").unwrap();
        let base = 1.0e16_f64;
        let xs = vec![base, base + 2.0, base + 4.0];
        let ys = vec![base + 1.0, base + 3.0, base + 2.0];

        let mut fig = FigureSpec::subplots(1, 1);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.config.grid_x = Some(false);
            ax.config.grid_y = Some(false);
            ax.add_series(SeriesSpec::Line {
                x: xs,
                y: ys,
                label: None,
                color: red,
                linewidth: 2.0,
                linestyle: plotato_style::LineStyle::Solid,
                marker: plotato_style::MarkerShape::Circle,
                markersize: 6.0,
                markerfacecolor: Some(red),
                markeredgecolor: None,
                markeredgewidth: None,
                dash_pattern: None,
                dash_offset: None,
                capstyle: None,
                alpha: 1.0,
                step: plotato_core::StepMode::None,
                zorder: 2,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        assert!(crate::cpu_direct::can_render_direct_cpu(&fig, &layout));
        let direct = crate::cpu_direct::render_rgba_cpu_direct(&fig, &layout, dpi).unwrap();
        let fallback = render_rgba_cpu_svg_fallback(&fig, &layout, dpi).unwrap();

        let pb = layout.axes[0].plot_box;
        let sx = direct.width as f64 / layout.figure_width_pt;
        let sy = direct.height as f64 / layout.figure_height_pt;
        let x0 = (pb.x * sx).floor() as u32;
        let x1 = ((pb.x + pb.width / 3.0) * sx).round() as u32;
        let x2 = ((pb.x + 2.0 * pb.width / 3.0) * sx).round() as u32;
        let x3 = (pb.right() * sx).ceil() as u32;
        let y0 = (pb.y * sy).floor() as u32;
        let y1 = (pb.bottom() * sy).ceil() as u32;

        let left_px = count_red_pixels_in_rect(&direct, x0, y0, x1, y1);
        let mid_px = count_red_pixels_in_rect(&direct, x1, y0, x2, y1);
        let right_px = count_red_pixels_in_rect(&direct, x2, y0, x3, y1);
        assert!(
            left_px >= 25 && mid_px >= 25 && right_px >= 25,
            "large-offset 1e16 plot collapsed (left={left_px}, mid={mid_px}, right={right_px})"
        );

        let (ssim, mad) = compute_luminance_ssim(&direct, &fallback);
        assert!(
            ssim >= 0.95,
            "large-offset 1e16 parity low: SSIM={ssim:.4}, MAD={mad:.2}"
        );
    }
}
