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
const FAST_FONT_GROUPS: &[&[&str]] = &[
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

static FAST_FONT_DB: OnceLock<Arc<CachedFontDb>> = OnceLock::new();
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

fn select_font_db(requested_families: &[String]) -> Arc<CachedFontDb> {
    let generation = plotato_style::font_registry_generation();
    if generation == 0 {
        let fast = FAST_FONT_DB.get_or_init(build_fast_font_db);

        if requested_families.is_empty() {
            return Arc::clone(fast);
        }

        // Use the fast DB whenever the requested stack uses Plotato's default sans-serif families
        // or the primary requested family is already loaded in the fast DB.
        let first = requested_families[0].trim();
        if first.is_empty()
            || DEFAULT_SANS_NAMES
                .iter()
                .any(|&name| first.eq_ignore_ascii_case(name))
        {
            return Arc::clone(fast);
        }

        let query = usvg::fontdb::Query {
            families: &[usvg::fontdb::Family::Name(first)],
            weight: usvg::fontdb::Weight::NORMAL,
            stretch: usvg::fontdb::Stretch::Normal,
            style: usvg::fontdb::Style::Normal,
        };
        if fast.db.query(&query).is_some() {
            return Arc::clone(fast);
        }

        return Arc::clone(FULL_FONT_DB.get_or_init(build_full_font_db));
    }

    let custom_fast = get_or_build_custom_fast_db(generation);
    if requested_families.is_empty() {
        return custom_fast;
    }

    let first = requested_families[0].trim();
    if first.is_empty()
        || DEFAULT_SANS_NAMES
            .iter()
            .any(|&name| first.eq_ignore_ascii_case(name))
    {
        return custom_fast;
    }

    let query = usvg::fontdb::Query {
        families: &[usvg::fontdb::Family::Name(first)],
        weight: usvg::fontdb::Weight::NORMAL,
        stretch: usvg::fontdb::Stretch::Normal,
        style: usvg::fontdb::Style::Normal,
    };
    if custom_fast.db.query(&query).is_some() {
        return custom_fast;
    }

    get_or_build_custom_full_db(generation)
}

#[inline]
fn unpremultiply_rgba_in_place(pixels: &mut [u8]) {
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
pub fn render_rgba_cpu_with_layout(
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
    let cached_fonts = select_font_db(&layout.theme.font_families);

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
        render_png_cpu(spec, dpi)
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
}
