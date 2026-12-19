//! Native GPU 2D & 3D renderer for MegaPlot powered by `wgpu` with hardware Z-buffer.

mod context;
mod scene;
mod tessellate;
mod tessellate_v2;
mod text;

use megaplot_core::{BackendKind, FigureSpec, RenderBackend, RenderOptions, RenderOutput};
use megaplot_layout::{LayoutError, LayoutResult, solve_layout};
use thiserror::Error;

pub use context::{GpuContext, MarkerInstance, Vertex2D, Vertex3D};
pub use scene::{DrawBatch2D, DrawBatch3D, DrawBatchGlobe, DrawBatchMarkers, SceneCache, SceneItem};
pub use text::TextLabel;

#[derive(Debug, Error)]
pub enum WgpuError {
    #[error("layout error: {0}")]
    Layout(#[from] LayoutError),
    #[error("style error: {0}")]
    Style(#[from] megaplot_style::StyleError),
    #[error("no suitable GPU adapter found")]
    NoAdapter,
    #[error("GPU device error: {0}")]
    Device(String),
    #[error("image encoding error: {0}")]
    Encoding(String),
}

#[derive(Debug, Clone)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// Render `spec` at `dpi` into an RGBA8 image using the cached `wgpu` GPU pipeline.
pub fn render_rgba(spec: &FigureSpec, dpi: f64) -> Result<RgbaImage, WgpuError> {
    let layout = solve_layout(spec)?;
    render_rgba_with_layout(spec, &layout, dpi)
}

/// Render `spec` with a pre-solved `layout` at `dpi` into an RGBA8 image.
pub fn render_rgba_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<RgbaImage, WgpuError> {
    let options = RenderOptions::quality(dpi);
    let cache = SceneCache::build_with_options(spec, layout, &options)?;
    cache.render_rgba_with_msaa(dpi, options.msaa)
}

/// Render `spec` at `dpi` and encode as RGBA8 PNG bytes.
pub fn render_png(spec: &FigureSpec, dpi: f64) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba(spec, dpi)?;
    encode_png(&img)
}

/// Render `spec` with explicit `RenderOptions` (Fast vs Quality MSAA, decimation, instancing).
pub fn render_rgba_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<RgbaImage, WgpuError> {
    let layout = solve_layout(spec)?;
    let cache = SceneCache::build_with_options(spec, &layout, options)?;
    cache.render_rgba_with_msaa(options.dpi, options.msaa)
}

/// Render `spec` with explicit `RenderOptions` and encode as RGBA8 PNG bytes.
pub fn render_png_with_options(
    spec: &FigureSpec,
    options: &RenderOptions,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_with_options(spec, options)?;
    encode_png(&img)
}

/// Fast swappable GPU [`RenderBackend`] (1x analytical SDF anti-aliasing, instanced markers, line decimation).
#[derive(Debug, Clone, Copy, Default)]
pub struct WgpuFastBackend;

impl RenderBackend for WgpuFastBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::WgpuFast
    }

    fn name(&self) -> &'static str {
        "wgpu-fast"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
            options.dpi
        } else {
            spec.dpi
        };
        let effective = RenderOptions::fast(dpi);
        render_png_with_options(spec, &effective)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

/// High-quality swappable GPU [`RenderBackend`] (4x MSAA, instanced SDF markers, line decimation).
#[derive(Debug, Clone, Copy, Default)]
pub struct WgpuQualityBackend;

impl RenderBackend for WgpuQualityBackend {
    fn kind(&self) -> BackendKind {
        BackendKind::WgpuQuality
    }

    fn name(&self) -> &'static str {
        "wgpu-quality"
    }

    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String> {
        let dpi = if options.dpi.is_finite() && options.dpi > 0.0 {
            options.dpi
        } else {
            spec.dpi
        };
        let effective = RenderOptions::quality(dpi);
        render_png_with_options(spec, &effective)
            .map(RenderOutput::Png)
            .map_err(|e| e.to_string())
    }
}

/// Render `spec` with a pre-solved `layout` at `dpi` and encode as RGBA8 PNG bytes.
pub fn render_png_with_layout(
    spec: &FigureSpec,
    layout: &LayoutResult,
    dpi: f64,
) -> Result<Vec<u8>, WgpuError> {
    let img = render_rgba_with_layout(spec, layout, dpi)?;
    encode_png(&img)
}

/// Encode an `RgbaImage` as RGBA8 PNG bytes using fast DEFLATE compression.
pub fn encode_png(image: &RgbaImage) -> Result<Vec<u8>, WgpuError> {
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or_else(|| WgpuError::Encoding("image dimensions overflow".to_string()))?;
    if image.pixels.len() != expected {
        return Err(WgpuError::Encoding(format!(
            "pixel buffer length {} != expected {} ({}x{}x4)",
            image.pixels.len(),
            expected,
            image.width,
            image.height
        )));
    }
    let mut out = Vec::with_capacity((expected / 4).max(1024));
    {
        let mut encoder = png::Encoder::new(&mut out, image.width, image.height);
        encoder.set_color(png::ColorType::Rgba);
        encoder.set_depth(png::BitDepth::Eight);
        encoder.set_compression(png::Compression::Fast);
        let mut writer = encoder
            .write_header()
            .map_err(|e| WgpuError::Encoding(e.to_string()))?;
        writer
            .write_image_data(&image.pixels)
            .map_err(|e| WgpuError::Encoding(e.to_string()))?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    use megaplot_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D,
        GuideTarget, Interpolation, LegendLocation, SeriesSpec, Side, StepMode, ViolinGroupData,
    };
    use megaplot_style::{Color, LineStyle, MarkerShape, TextAlign, Theme, pt_to_px};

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

    #[test]
    fn render_rgba_and_png_single_plot_dimensions_and_header() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("GPU Single Plot");
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![0.2, 1.4, 0.8, 2.2, 1.9],
            Some("Signal"),
        )
        .unwrap();
        fig.add_scatter(0, vec![1.0, 2.0, 3.0], vec![1.4, 0.8, 2.2], Some("Samples"))
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title("Title")
            .set_xlabel("Time (s)")
            .set_ylabel("Amplitude");
        ax.config.grid_x = Some(true);
        ax.config.grid_y = Some(true);
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, None);

        let dpi = 120.0;
        let layout = solve_layout(&fig).unwrap();
        let expected_w = pt_to_px(layout.figure_width_pt, dpi).round().max(1.0) as u32;
        let expected_h = pt_to_px(layout.figure_height_pt, dpi).round().max(1.0) as u32;

        let img = render_rgba(&fig, dpi).unwrap();
        assert_eq!(img.width, expected_w);
        assert_eq!(img.height, expected_h);
        assert_eq!(img.pixels.len(), (expected_w * expected_h * 4) as usize);

        let non_white = count_non_bg_pixels(&img, [255, 255, 255, 255]);
        assert!(
            non_white > 400,
            "rendered image looks blank (non_white={non_white})"
        );

        let png_bytes = render_png(&fig, dpi).unwrap();
        assert!(png_bytes.len() > 100);
        assert_eq!(&png_bytes[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn multi_subplot_all_12_2d_series_and_guides() {
        let mut fig = FigureSpec::subplots(2, 3)
            .with_suptitle("All 2D Series GPU Suite")
            .with_abc(AbcConfig {
                style: "(a)".to_string(),
                loc: AbcLocation::UpperLeftOuter,
            });

        // Subplot 0: Line (NaN split, dashed, step, markers) + FillBetween + ErrorBar
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_title("Lines & Error");
            ax.set_xlabel("X").set_ylabel("Y");
            ax.config.tick_rotation_x = -30.0;
            ax.config.minor_ticks_x = Some(true);
            ax.config.minor_ticks_y = Some(true);
            ax.add_series(SeriesSpec::FillBetween {
                x: vec![0.0, 1.0, 2.0, 3.0],
                y1: vec![0.5, 1.0, 0.7, 1.5],
                y2: vec![1.2, 2.0, 1.6, 2.4],
                color: Color::from_hex("#2b5b84").unwrap(),
                alpha: 0.25,
                edgecolor: Some(Color::from_hex("#2b5b84").unwrap()),
                edgewidth: 0.6,
                label: Some("Band".into()),
                zorder: 0,
            });
            ax.add_series(SeriesSpec::Line {
                x: vec![0.0, 1.0, f64::NAN, 2.0, 3.0],
                y: vec![1.0, 1.8, f64::NAN, 1.2, 2.1],
                label: Some("Dashed".into()),
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.6,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::TriangleUp,
                markersize: 5.0,
                alpha: 1.0,
                step: StepMode::Mid,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::ErrorBar {
                x: vec![0.5, 1.5, 2.5],
                y: vec![1.1, 1.6, 1.9],
                xerr: Some(vec![0.1, 0.15, 0.1]),
                yerr: Some(vec![0.2, 0.25, 0.18]),
                color: Color::from_hex("#2a7b76").unwrap(),
                linewidth: 1.1,
                capsize: 3.0,
                marker: MarkerShape::Diamond,
                markersize: 4.5,
                alpha: 1.0,
                label: Some("Err".into()),
                zorder: 2,
            });
            ax.add_annotation(AnnotationSpec {
                text: "Peak".into(),
                x: 0.75,
                y: 0.85,
                color: None,
                font_size: Some(8.0),
                align: TextAlign::Center,
                in_axes_fraction: true,
            });
        }

        // Subplot 1: Scatter (colormap + multiple marker shapes)
        {
            let ax = fig.axes_mut(1).unwrap();
            ax.set_title("Scatter");
            ax.add_series(SeriesSpec::Scatter {
                x: vec![1.0, 2.0, 3.0, 4.0, 5.0],
                y: vec![1.2, 2.5, 1.8, 3.1, 2.2],
                sizes: vec![16.0, 25.0, 36.0, 49.0, 25.0],
                color: Color::from_hex("#2b5b84").unwrap(),
                c_values: Some(vec![0.0, 0.25, 0.5, 0.75, 1.0]),
                colormap: Some("Viridis".into()),
                vmin: Some(0.0),
                vmax: Some(1.0),
                marker: MarkerShape::Star,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.9,
                label: Some("Stars".into()),
                zorder: 1,
            });
        }

        // Subplot 2: Bar + Histogram
        {
            let ax = fig.axes_mut(2).unwrap();
            ax.set_title("Bar & Hist");
            ax.add_bar(vec![0.5, 1.5, 2.5], vec![2.0, 3.5, 1.5], 0.5, Some("Bars"), &Theme::ultraplot());
            ax.add_histogram(
                vec![0.2, 0.4, 0.7, 1.1, 1.2, 1.3, 1.8, 2.2, 2.7],
                5,
                Some("Hist"),
                &Theme::ultraplot(),
            );
        }

        // Subplot 3: BoxPlot + ViolinPlot
        {
            let ax = fig.axes_mut(3).unwrap();
            ax.set_title("Box & Violin");
            ax.set_xlabel("X").set_ylabel("Value");
            ax.add_series(SeriesSpec::BoxPlot {
                groups: vec![BoxGroupData {
                    label: Some("G1".into()),
                    values: vec![1.0, 1.5, 2.0, 2.2, 2.5, 3.0, 4.8],
                }],
                positions: vec![1.0],
                width: 0.4,
                horizontal: false,
                show_fliers: true,
                show_means: true,
                color: Color::from_hex("#2b5b84").unwrap(),
                edgecolor: Color::from_hex("#22252A").unwrap(),
                alpha: 0.75,
                label: Some("Box".into()),
                zorder: 1,
            });
            ax.add_series(SeriesSpec::ViolinPlot {
                groups: vec![ViolinGroupData {
                    label: Some("G2".into()),
                    values: vec![1.2, 1.4, 1.8, 2.0, 2.1, 2.4, 2.8, 3.1],
                }],
                positions: vec![2.0],
                width: 0.5,
                horizontal: false,
                show_box: true,
                show_median: true,
                color: Color::from_hex("#d4a03c").unwrap(),
                edgecolor: Color::from_hex("#22252A").unwrap(),
                alpha: 0.75,
                label: Some("Violin".into()),
                zorder: 1,
            });
        }

        // Subplot 4: Image + Contour (lines) + Quiver
        {
            let ax = fig.axes_mut(4).unwrap();
            ax.set_title("Image & Quiver");
            ax.add_series(SeriesSpec::Image {
                data: vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                nrows: 3,
                ncols: 3,
                extent: Some([0.0, 3.0, 0.0, 3.0]),
                colormap: "Fire".into(),
                vmin: Some(0.0),
                vmax: Some(8.0),
                origin_lower: true,
                interpolation: Interpolation::Bilinear,
                alpha: 0.9,
                label: None,
                zorder: 0,
            });
            ax.add_series(SeriesSpec::Contour {
                x: vec![0.5, 1.5, 2.5],
                y: vec![0.5, 1.5, 2.5],
                z: vec![0.0, 1.0, 2.0, 1.0, 2.5, 3.0, 2.0, 3.0, 4.0],
                nrows: 3,
                ncols: 3,
                levels: vec![1.0, 2.0, 3.0],
                filled: false,
                colormap: "Ice".into(),
                vmin: Some(0.0),
                vmax: Some(4.0),
                linewidth: 1.0,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::Quiver {
                x: vec![0.8, 2.2],
                y: vec![0.8, 2.2],
                u: vec![0.5, -0.4],
                v: vec![0.4, 0.6],
                color: Color::WHITE,
                scale: None,
                linewidth: 1.2,
                head_length: 4.0,
                head_width: 3.0,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
        }

        // Subplot 5: QuadMesh + Filled Contour
        {
            let ax = fig.axes_mut(5).unwrap();
            ax.set_title("QuadMesh & Contourf");
            ax.add_series(SeriesSpec::QuadMesh {
                x_edges: vec![0.0, 1.0, 2.0, 3.0],
                y_edges: vec![0.0, 1.0, 2.0],
                z: vec![0.1, 0.4, 0.9, 0.3, 0.7, 1.0],
                nrows: 2,
                ncols: 3,
                colormap: "Glacial".into(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                alpha: 0.7,
                label: None,
                zorder: 0,
            });
            ax.add_series(SeriesSpec::Contour {
                x: vec![0.0, 1.5, 3.0],
                y: vec![0.0, 1.0, 2.0],
                z: vec![0.0, 0.5, 1.0, 0.4, 0.9, 0.3, 0.8, 0.2, 0.6],
                nrows: 3,
                ncols: 3,
                levels: vec![0.2, 0.5, 0.8],
                filled: true,
                colormap: "Plasma".into(),
                vmin: Some(0.0),
                vmax: Some(1.0),
                linewidth: 1.0,
                alpha: 0.5,
                label: None,
                zorder: 1,
            });
        }

        fig.add_colorbar(GuideTarget::Axes(4), Side::Right, "Fire", 0.0, 8.0, Some("Heat"));
        fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperLeft, None, Some("Series"));

        let img = render_rgba(&fig, 120.0).unwrap();
        assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 5000);
        let png = encode_png(&img).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn hardware_z_buffer_3d_intersecting_surfaces_and_latency() {
        // Two intersecting 3D surfaces:
        // Plane A (horizontal at z = 0.0, red via Mesh3D) and Plane B (tilted z = x, blue via Mesh3D),
        // added in reverse order so painter's algo without Z-buffer would fail on half the surface!
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("3D Hardware Z-Buffer");
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 24.0,
            azim_deg: -50.0,
            distance: 2.3,
            fov_deg: 38.0,
            orthographic: false,
        });
        ax.config.xlim = Some((-1.0, 1.0));
        ax.config.ylim = Some((-1.0, 1.0));
        ax.config.zlim = Some((-1.0, 1.0));
        ax.set_xlabel("X").set_ylabel("Y").set_ylabel("Y");
        ax.config.zlabel = Some("Z Axis".into());

        // Intersecting mesh 1 (bright red horizontal plane z = 0.0)
        ax.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.9, -0.9, 0.0],
                [0.9, -0.9, 0.0],
                [0.9, 0.9, 0.0],
                [-0.9, 0.9, 0.0],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(220, 40, 40, 255),
            alpha: 1.0,
            label: Some("Red Plane".into()),
        });

        // Intersecting mesh 2 (deep blue tilted plane z = x)
        ax.add_series(SeriesSpec::Mesh3D {
            vertices: vec![
                [-0.9, -0.9, -0.9],
                [0.9, -0.9, 0.9],
                [0.9, 0.9, 0.9],
                [-0.9, 0.9, -0.9],
            ],
            indices: vec![[0, 1, 2], [0, 2, 3]],
            vertex_colors: None,
            face_color: Color::from_rgba8(35, 95, 220, 255),
            alpha: 1.0,
            label: Some("Blue Plane".into()),
        });

        // Also include Surface3D, Scatter3D, Line3D in a second test figure for full coverage
        let layout = solve_layout(&fig).unwrap();
        let pb = layout.axes[0].plot_box;

        // Warm up GPU context once, then measure cached GPU render latency
        let cache = SceneCache::build(&fig, &layout).unwrap();
        let _warmup = cache.render_rgba(120.0).unwrap();

        let t0 = Instant::now();
        let img = cache.render_rgba(120.0).unwrap();
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[megaplot-render-wgpu] cached 3D frame render latency: {elapsed_ms:.2} ms");

        // Inspect pixels inside plot_box: BOTH red-dominant and blue-dominant pixels must be visible
        // because the two planes intersect along x = 0!
        let x0 = pt_to_px(pb.x, 120.0).floor() as u32;
        let y0 = pt_to_px(pb.y, 120.0).floor() as u32;
        let x1 = (pt_to_px(pb.right(), 120.0).ceil() as u32).min(img.width);
        let y1 = (pt_to_px(pb.bottom(), 120.0).ceil() as u32).min(img.height);

        let mut red_pixels = 0usize;
        let mut blue_pixels = 0usize;
        for py in y0..y1 {
            for px in x0..x1 {
                let idx = ((py * img.width + px) * 4) as usize;
                let r = img.pixels[idx] as i16;
                let g = img.pixels[idx + 1] as i16;
                let b = img.pixels[idx + 2] as i16;
                if r > b + 40 && r > g + 40 {
                    red_pixels += 1;
                } else if b > r + 40 && b > g + 40 {
                    blue_pixels += 1;
                }
            }
        }
        assert!(
            red_pixels > 100 && blue_pixels > 100,
            "expected intersecting red & blue planes via hardware Z-buffer, got red={red_pixels}, blue={blue_pixels}"
        );
    }

    #[test]
    fn surface3d_scatter3d_line3d_render_cleanly() {
        let mut fig = FigureSpec::subplots(1, 1);
        let ax = fig.axes_mut(0).unwrap();
        ax.projection = AxesProjection::ThreeD(Camera3D::default());
        ax.set_title("3D Surface + Scatter + Line");
        ax.config.zlabel = Some("Elevation".into());

        let n = 12usize;
        let xs: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64 / (n - 1) as f64)).collect();
        let ys = xs.clone();
        let mut zs = Vec::with_capacity(n * n);
        for &y in &ys {
            for &x in &xs {
                zs.push((x * x + y * y).cos() * 0.5);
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
        ax.add_series(SeriesSpec::Scatter3D {
            x: vec![-0.4, 0.0, 0.4],
            y: vec![-0.4, 0.0, 0.4],
            z: vec![0.4, 0.6, 0.4],
            sizes: vec![36.0],
            color: Color::from_hex("#2a7b76").unwrap(),
            c_values: None,
            colormap: None,
            vmin: None,
            vmax: None,
            alpha: 1.0,
            label: None,
        });
        ax.add_series(SeriesSpec::Line3D {
            x: vec![-0.8, 0.0, 0.8],
            y: vec![-0.8, 0.8, -0.8],
            z: vec![-0.2, 0.6, -0.2],
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.8,
            alpha: 1.0,
            label: None,
        });

        let png = render_png(&fig, 120.0).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn z_buffer_is_order_independent_for_occluded_planes() {
        let make_fig = |red_first: bool| {
            let mut fig = FigureSpec::subplots(1, 1);
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::ThreeD(Camera3D {
                elev_deg: 20.0,
                azim_deg: -45.0,
                distance: 2.2,
                fov_deg: 38.0,
                orthographic: false,
            });
            ax.config.xlim = Some((-1.0, 1.0));
            ax.config.ylim = Some((-1.0, 1.0));
            ax.config.zlim = Some((-1.0, 1.0));

            // Front plane z = +0.5 (red) vs Back plane z = -0.5 (blue)
            let red = SeriesSpec::Mesh3D {
                vertices: vec![
                    [-0.8, -0.8, 0.5],
                    [0.8, -0.8, 0.5],
                    [0.8, 0.8, 0.5],
                    [-0.8, 0.8, 0.5],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3]],
                vertex_colors: None,
                face_color: Color::from_rgba8(220, 40, 40, 255),
                alpha: 1.0,
                label: None,
            };
            let blue = SeriesSpec::Mesh3D {
                vertices: vec![
                    [-0.8, -0.8, -0.5],
                    [0.8, -0.8, -0.5],
                    [0.8, 0.8, -0.5],
                    [-0.8, 0.8, -0.5],
                ],
                indices: vec![[0, 1, 2], [0, 2, 3]],
                vertex_colors: None,
                face_color: Color::from_rgba8(35, 95, 220, 255),
                alpha: 1.0,
                label: None,
            };
            if red_first {
                ax.add_series(red).add_series(blue);
            } else {
                ax.add_series(blue).add_series(red);
            }
            fig
        };

        let img_a = render_rgba(&make_fig(true), 100.0).unwrap();
        let img_b = render_rgba(&make_fig(false), 100.0).unwrap();
        assert_eq!(img_a.width, img_b.width);
        assert_eq!(img_a.height, img_b.height);
        // Hardware Z-buffer must produce pixel-identical output regardless of series draw order!
        assert_eq!(img_a.pixels, img_b.pixels);
    }

    #[test]
    fn scissor_clipping_and_text_labels_and_scene_cache_multi_dpi() {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Clip & Text Check");
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            ax.set_xlabel("Horizontal Axis").set_ylabel("Vertical Label");
            // Line shoots far beyond xlim/ylim; scissor rect must clip it strictly to plot_box.
            ax.add_series(SeriesSpec::Line {
                x: vec![-50.0, 5.0, 50.0],
                y: vec![-50.0, 5.0, 50.0],
                label: None,
                color: Color::from_rgba8(220, 20, 20, 255),
                linewidth: 4.0,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::Hexagon,
                markersize: 6.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 0,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        let cache = SceneCache::build(&fig, &layout).unwrap();

        let img_lo = cache.render_rgba(72.0).unwrap();
        let img_hi = cache.render_rgba(144.0).unwrap();
        assert_eq!(
            img_lo.width,
            pt_to_px(layout.figure_width_pt, 72.0).round().max(1.0) as u32
        );
        assert_eq!(
            img_lo.height,
            pt_to_px(layout.figure_height_pt, 72.0).round().max(1.0) as u32
        );
        assert_eq!(
            img_hi.width,
            pt_to_px(layout.figure_width_pt, 144.0).round().max(1.0) as u32
        );
        assert_eq!(
            img_hi.height,
            pt_to_px(layout.figure_height_pt, 144.0).round().max(1.0) as u32
        );

        // Verify top-left corner pixel (0,0) in margin stays white (no unclipped red line bleed)
        assert_eq!(&img_hi.pixels[0..4], &[255, 255, 255, 255]);

        // Verify rotated ylabel region actually contains dark text pixels
        let ylabel = layout.axes[0].ylabel.as_ref().unwrap();
        let cx = pt_to_px(ylabel.x, 144.0).round() as i32;
        let cy = pt_to_px(ylabel.y, 144.0).round() as i32;
        let mut dark_text_px = 0usize;
        for py in (cy - 40).max(0)..=(cy + 40).min(img_hi.height as i32 - 1) {
            for px in (cx - 12).max(0)..=(cx + 12).min(img_hi.width as i32 - 1) {
                let idx = ((py as u32 * img_hi.width + px as u32) * 4) as usize;
                if img_hi.pixels[idx] < 200 && img_hi.pixels[idx + 1] < 200 {
                    dark_text_px += 1;
                }
            }
        }
        assert!(dark_text_px > 20, "expected rotated ylabel pixels, found {dark_text_px}");
    }

    #[test]
    fn dark_theme_and_all_marker_shapes() {
        let mut fig = FigureSpec::subplots(1, 1).with_theme(Theme::dark());
        let shapes = [
            MarkerShape::Circle,
            MarkerShape::Square,
            MarkerShape::TriangleUp,
            MarkerShape::TriangleDown,
            MarkerShape::Diamond,
            MarkerShape::Plus,
            MarkerShape::Cross,
            MarkerShape::Star,
            MarkerShape::Hexagon,
        ];
        let ax = fig.axes_mut(0).unwrap();
        for (i, &shape) in shapes.iter().enumerate() {
            ax.add_series(SeriesSpec::Scatter {
                x: vec![i as f64],
                y: vec![(i % 3) as f64 + 1.0],
                sizes: vec![36.0],
                color: Color::from_hex("#d4a03c").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: shape,
                edgecolor: Some(Color::WHITE),
                edgewidth: 0.7,
                alpha: 1.0,
                label: None,
                zorder: i as i32,
            });
        }
        let img = render_rgba(&fig, 100.0).unwrap();
        let bg = Theme::dark().figure_facecolor.to_rgba8();
        assert!(count_non_bg_pixels(&img, bg) > 200);
    }

    #[test]
    fn viewport_and_scissor_clamping_never_exceeds_framebuffer() {
        use crate::scene::{rect_to_scissor, rect_to_viewport_and_scissor};
        use megaplot_layout::Rect;

        let bad_rects = [
            Rect { x: 0.0, y: 0.0, width: 0.0, height: 10.0 },
            Rect { x: 0.0, y: 0.0, width: 10.0, height: 0.0 },
            Rect { x: -50.0, y: -50.0, width: 10.0, height: 10.0 },
            Rect { x: 500.0, y: 500.0, width: 10.0, height: 10.0 },
            Rect { x: f64::NAN, y: 0.0, width: 10.0, height: 10.0 },
            Rect { x: 0.0, y: f64::INFINITY, width: 10.0, height: 10.0 },
            Rect { x: 0.0, y: 0.0, width: -5.0, height: 10.0 },
        ];
        for r in bad_rects {
            assert!(rect_to_scissor(r, 150.0, 200, 150).is_none());
            assert!(rect_to_viewport_and_scissor(r, 150.0, 200, 150).is_none());
        }
        assert!(rect_to_scissor(Rect { x: 0.0, y: 0.0, width: 10.0, height: 10.0 }, 150.0, 0, 100).is_none());

        // Partially out-of-bounds and boundary rects must clamp strictly within framebuffer
        let edge_rects = [
            Rect { x: -10.0, y: -10.0, width: 100.0, height: 80.0 },
            Rect { x: 80.0, y: 50.0, width: 200.0, height: 200.0 },
            Rect { x: 95.99, y: 71.99, width: 5.0, height: 5.0 },
            Rect { x: 0.123456, y: 0.654321, width: 95.876544, height: 71.345679 },
        ];
        for r in edge_rects {
            let (vx, vy, vw, vh, sx, sy, sw, sh) =
                rect_to_viewport_and_scissor(r, 150.0, 200, 150).expect("partially visible rect");
            assert!(vx >= 0.0 && vy >= 0.0 && vw > 0.0 && vh > 0.0);
            assert!(vx + vw <= 200.0_f32, "vx={vx} vw={vw} exceeds 200");
            assert!(vy + vh <= 150.0_f32, "vy={vy} vh={vh} exceeds 150");
            assert!(sw > 0 && sh > 0);
            assert!(sx + sw <= 200 && sy + sh <= 150);
        }
    }

    #[test]
    fn multi_subplot_3d_isolated_depth_buffers() {
        let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual 3D Subplots");
        // Left subplot: red horizontal plane intersecting blue tilted plane
        {
            let ax0 = fig.axes_mut(0).unwrap();
            ax0.projection = AxesProjection::ThreeD(Camera3D {
                elev_deg: 25.0,
                azim_deg: -45.0,
                distance: 2.3,
                fov_deg: 38.0,
                orthographic: false,
            });
            ax0.set_title("Left 3D");
            ax0.config.xlim = Some((-1.0, 1.0));
            ax0.config.ylim = Some((-1.0, 1.0));
            ax0.config.zlim = Some((-1.0, 1.0));
            ax0.add_series(SeriesSpec::Mesh3D {
                vertices: vec![[-0.8, -0.8, 0.0], [0.8, -0.8, 0.0], [0.8, 0.8, 0.0], [-0.8, 0.8, 0.0]],
                indices: vec![[0, 1, 2], [0, 2, 3]],
                vertex_colors: None,
                face_color: Color::from_rgba8(220, 40, 40, 255),
                alpha: 1.0,
                label: None,
            });
            ax0.add_series(SeriesSpec::Mesh3D {
                vertices: vec![[-0.8, -0.8, -0.8], [0.8, -0.8, 0.8], [0.8, 0.8, 0.8], [-0.8, 0.8, -0.8]],
                indices: vec![[0, 1, 2], [0, 2, 3]],
                vertex_colors: None,
                face_color: Color::from_rgba8(35, 95, 220, 255),
                alpha: 1.0,
                label: None,
            });
        }
        // Right subplot: green wave surface with different camera
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::ThreeD(Camera3D {
                elev_deg: 40.0,
                azim_deg: 35.0,
                distance: 2.4,
                fov_deg: 38.0,
                orthographic: false,
            });
            ax1.set_title("Right 3D");
            let n = 8usize;
            let xs: Vec<f64> = (0..n).map(|i| -1.0 + 2.0 * (i as f64 / (n - 1) as f64)).collect();
            let ys = xs.clone();
            let mut zs = Vec::with_capacity(n * n);
            for &y in &ys {
                for &x in &xs {
                    zs.push((x * 2.0).sin() * (y * 2.0).cos());
                }
            }
            ax1.add_series(SeriesSpec::Surface3D {
                x: xs,
                y: ys,
                z: zs,
                nrows: n,
                ncols: n,
                colormap: "Viridis".into(),
                vmin: None,
                vmax: None,
                wireframe: true,
                alpha: 1.0,
                label: None,
            });
        }

        let dpi = 100.0;
        let layout = solve_layout(&fig).unwrap();
        let img = render_rgba_with_layout(&fig, &layout, dpi).unwrap();

        // Both left and right 3D plot boxes must contain rendered non-background geometry
        for al in &layout.axes {
            let pb = al.plot_box;
            let x0 = pt_to_px(pb.x, dpi).floor() as u32;
            let y0 = pt_to_px(pb.y, dpi).floor() as u32;
            let x1 = (pt_to_px(pb.right(), dpi).ceil() as u32).min(img.width);
            let y1 = (pt_to_px(pb.bottom(), dpi).ceil() as u32).min(img.height);
            let mut colored = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    let (r, g, b) = (img.pixels[idx], img.pixels[idx + 1], img.pixels[idx + 2]);
                    if r.abs_diff(g) > 25 || g.abs_diff(b) > 25 || r.abs_diff(b) > 25 {
                        colored += 1;
                    }
                }
            }
            assert!(
                colored > 150,
                "3D subplot {} missing rendered color pixels (found {colored})",
                al.axes_id
            );
        }
    }

    #[test]
    fn nan_inf_empty_and_extreme_dashed_line_safety() {
        let mut fig = FigureSpec::subplots(1, 2);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            // Extreme off-screen dashed line (must clip and finish immediately without OOM/hang)
            ax.add_series(SeriesSpec::Line {
                x: vec![-1e9, 5.0, 1e9, f64::NAN, f64::INFINITY],
                y: vec![-1e9, 5.0, 1e9, f64::NAN, f64::NEG_INFINITY],
                label: None,
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::Circle,
                markersize: 4.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 0,
            });
            // Scatter with mismatched shorter `sizes` slice and NaN entries
            ax.add_series(SeriesSpec::Scatter {
                x: vec![1.0, 2.0, 3.0, f64::NAN, 5.0],
                y: vec![2.0, f64::INFINITY, 4.0, 5.0, 6.0],
                sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: f32::NAN,
                label: None,
                zorder: 1,
            });
            // Empty series
            ax.add_series(SeriesSpec::Line {
                x: vec![],
                y: vec![],
                label: None,
                color: Color::BLACK,
                linewidth: 1.0,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
            });
        }
        {
            let ax1 = fig.axes_mut(1).unwrap();
            ax1.projection = AxesProjection::ThreeD(Camera3D::default());
            ax1.add_series(SeriesSpec::Scatter3D {
                x: vec![0.0, 1.0, f64::NAN, 2.0],
                y: vec![0.0, 1.0, 1.0, f64::INFINITY],
                z: vec![0.0, 1.0, 1.0, 2.0],
                sizes: vec![16.0, 25.0], // intentionally shorter than x.len()
                color: Color::from_hex("#2a7b76").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                alpha: 1.0,
                label: None,
            });
        }

        let png = render_png(&fig, 96.0).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn swappable_fast_vs_quality_backends() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 3.0, 2.0, 4.0], Some("Line"))
            .unwrap();
        fig.add_scatter(0, vec![0.5, 1.5, 2.5], vec![2.0, 2.8, 3.2], Some("Pts"))
            .unwrap();

        let fast = WgpuFastBackend;
        let quality = WgpuQualityBackend;
        assert_eq!(fast.kind(), BackendKind::WgpuFast);
        assert_eq!(fast.name(), "wgpu-fast");
        assert_eq!(quality.kind(), BackendKind::WgpuQuality);
        assert_eq!(quality.name(), "wgpu-quality");

        let opts = RenderOptions::fast(120.0);
        let out_fast = fast.render(&fig, &opts).unwrap();
        let out_quality = quality.render(&fig, &opts).unwrap();

        let RenderOutput::Png(png_fast) = out_fast else {
            panic!("expected RenderOutput::Png from WgpuFastBackend");
        };
        let RenderOutput::Png(png_quality) = out_quality else {
            panic!("expected RenderOutput::Png from WgpuQualityBackend");
        };
        assert_eq!(&png_fast[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png_quality[..8], b"\x89PNG\r\n\x1a\n");
        assert!(png_fast.len() > 200);
        assert!(png_quality.len() > 200);

        let rgba_fast = render_rgba_with_options(&fig, &RenderOptions::fast(120.0)).unwrap();
        let rgba_quality = render_rgba_with_options(&fig, &RenderOptions::quality(120.0)).unwrap();
        assert_eq!(rgba_fast.width, rgba_quality.width);
        assert_eq!(rgba_fast.height, rgba_quality.height);
        assert!(count_non_bg_pixels(&rgba_fast, [255, 255, 255, 255]) > 300);
        assert!(count_non_bg_pixels(&rgba_quality, [255, 255, 255, 255]) > 300);
    }

    #[test]
    fn gpu_instanced_10k_scatter_single_draw_call_and_zero_poly_tessellation() {
        let mut fig_empty = FigureSpec::subplots(1, 1);
        fig_empty.axes_mut(0).unwrap().set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
        let layout_empty = solve_layout(&fig_empty).unwrap();
        let cache_empty =
            SceneCache::build_with_options(&fig_empty, &layout_empty, &RenderOptions::fast(120.0))
                .unwrap();

        let n = 10_000usize;
        let xs: Vec<f64> = (0..n).map(|i| (i as f64 + 0.5) / n as f64).collect();
        let ys: Vec<f64> = (0..n)
            .map(|i| 0.5 + 0.4 * ((i as f64 * 0.037).sin()))
            .collect();
        let cs: Vec<f64> = xs.clone();

        let mut fig = FigureSpec::subplots(1, 1);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 1.0).set_ylim(0.0, 1.0);
            ax.add_series(SeriesSpec::Scatter {
                x: xs,
                y: ys,
                sizes: vec![12.0],
                color: Color::from_hex("#2b5b84").unwrap(),
                c_values: Some(cs),
                colormap: Some("Viridis".into()),
                vmin: Some(0.0),
                vmax: Some(1.0),
                marker: MarkerShape::Diamond,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.4,
                alpha: 0.85,
                label: Some("10k".into()),
                zorder: 1,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        let opts = RenderOptions::fast(120.0);
        let cache = SceneCache::build_with_options(&fig, &layout, &opts).unwrap();

        // Zero CPU polygon tessellation for scatter points!
        assert_eq!(cache.vertices_2d.len(), cache_empty.vertices_2d.len());
        assert_eq!(cache.marker_instances.len(), n);
        let marker_batches: Vec<_> = cache
            .items
            .iter()
            .filter_map(|it| match it {
                SceneItem::BatchMarkers(bm) => Some(bm),
                _ => None,
            })
            .collect();
        assert_eq!(marker_batches.len(), 1);
        assert_eq!(marker_batches[0].instance_range, 0..(n as u32));

        let img = cache.render_rgba_with_msaa(120.0, opts.msaa).unwrap();
        assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 1500);

        // Also test all 9 SDF marker shapes under instanced mode (1x and 4x MSAA)
        let mut fig_shapes = FigureSpec::subplots(1, 1);
        let shapes = [
            MarkerShape::Circle,
            MarkerShape::Square,
            MarkerShape::Diamond,
            MarkerShape::TriangleUp,
            MarkerShape::TriangleDown,
            MarkerShape::Plus,
            MarkerShape::Cross,
            MarkerShape::Star,
            MarkerShape::Hexagon,
        ];
        let ax_s = fig_shapes.axes_mut(0).unwrap();
        for (i, &shape) in shapes.iter().enumerate() {
            ax_s.add_series(SeriesSpec::Scatter {
                x: vec![i as f64],
                y: vec![1.0],
                sizes: vec![64.0],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: shape,
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.8,
                alpha: 1.0,
                label: None,
                zorder: i as i32,
            });
        }
        let img_1x = render_rgba_with_options(&fig_shapes, &RenderOptions::fast(100.0)).unwrap();
        let img_4x = render_rgba_with_options(&fig_shapes, &RenderOptions::quality(100.0)).unwrap();
        assert!(count_non_bg_pixels(&img_1x, [255, 255, 255, 255]) > 400);
        assert!(count_non_bg_pixels(&img_4x, [255, 255, 255, 255]) > 400);
    }

    #[test]
    fn decimate_100k_line_preserves_spikes_and_reduces_vertices() {
        let n = 100_000usize;
        let xs: Vec<f64> = (0..n).map(|i| i as f64 / (n - 1) as f64).collect();
        let mut ys: Vec<f64> = vec![0.0; n];
        // Inject a sharp spike in the middle and a sharp trough near 0.75
        ys[n / 2] = 10.0;
        ys[(3 * n) / 4] = -10.0;

        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, xs, ys, Some("100k")).unwrap();
        let layout = solve_layout(&fig).unwrap();
        let pb = layout.axes[0].plot_box;
        let dpi = 120.0;
        let plot_width_px = pt_to_px(pb.width, dpi).ceil() as usize;

        let cache_dec =
            SceneCache::build_with_options(&fig, &layout, &RenderOptions::fast(dpi)).unwrap();
        let cache_full = SceneCache::build_with_options(
            &fig,
            &layout,
            &RenderOptions {
                dpi,
                msaa: false,
                decimate_lines: false,
                instanced_markers: true,
            },
        )
        .unwrap();

        // Decimated vertex buffer is orders of magnitude smaller than 100k full polyline (~400k verts)
        assert!(
            cache_dec.vertices_2d.len() < plot_width_px * 16 + 200,
            "expected decimated vertices << {}, got {}",
            plot_width_px * 16 + 200,
            cache_dec.vertices_2d.len()
        );
        assert!(cache_full.vertices_2d.len() > 200_000);

        let img = cache_dec.render_rgba_with_msaa(dpi, false).unwrap();
        // Verify the sharp upward spike at y=10 near the top of plot_box is rendered!
        let cx = pt_to_px(pb.center_x(), dpi).round() as u32;
        let top_y = pt_to_px(pb.y + 4.0, dpi).round() as u32;
        let bot_y = pt_to_px(pb.y + pb.height * 0.35, dpi).round() as u32;
        let mut spike_px = 0usize;
        for py in top_y..=bot_y {
            for px in (cx.saturating_sub(4))..=(cx + 4).min(img.width - 1) {
                let idx = ((py * img.width + px) * 4) as usize;
                if img.pixels[idx] < 230 || img.pixels[idx + 1] < 230 || img.pixels[idx + 2] < 230 {
                    spike_px += 1;
                }
            }
        }
        assert!(
            spike_px > 5,
            "expected min/max decimation to preserve vertical spike, found {spike_px} px"
        );
    }

    #[test]
    fn polar_geo_robinson_and_globe3d_render_cleanly() {
        use megaplot_core::GeoProjection;
        use std::f64::consts::TAU;

        let mut fig = FigureSpec::subplots(1, 3).with_suptitle("Polar, Geo & Globe3D");

        // 0: Polar
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::Polar;
            ax.set_title("Polar");
            let th: Vec<f64> = (0..=64).map(|i| TAU * (i as f64 / 64.0)).collect();
            let r: Vec<f64> = th.iter().map(|&t| 1.0 + 0.5 * (3.0 * t).cos()).collect();
            ax.add_series(SeriesSpec::FillBetween {
                x: th.clone(),
                y1: vec![0.2; th.len()],
                y2: r.clone(),
                color: Color::from_hex("#2b5b84").unwrap(),
                alpha: 0.25,
                edgecolor: None,
                edgewidth: 0.0,
                label: None,
                zorder: 0,
            });
            ax.add_series(SeriesSpec::Line {
                x: th,
                y: r,
                label: None,
                color: Color::from_hex("#2b5b84").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::Bar {
                positions: vec![0.5, 2.0, 4.0],
                heights: vec![0.8, 1.2, 0.6],
                bottoms: None,
                width: 0.35,
                horizontal: false,
                color: Color::from_hex("#c85a32").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.5,
                alpha: 0.6,
                label: None,
                category_labels: None,
                zorder: 2,
            });
            ax.add_series(SeriesSpec::Scatter {
                x: vec![0.0, 1.57, 3.14],
                y: vec![1.5, 1.0, 0.5],
                sizes: vec![24.0],
                color: Color::from_hex("#2a7b76").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
        }

        // 1: Geo Robinson
        {
            let ax = fig.axes_mut(1).unwrap();
            ax.projection = AxesProjection::Geo {
                projection: GeoProjection::Robinson,
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Some(Color::from_hex("#cde5f5").unwrap()),
                land_color: Some(Color::from_hex("#d9d2c5").unwrap()),
            };
            ax.set_title("Robinson Map");
            ax.add_series(SeriesSpec::Line {
                x: vec![-74.0, -0.1, 139.7],
                y: vec![40.7, 51.5, 35.7],
                label: None,
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Dashed,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 2,
            });
            ax.add_series(SeriesSpec::Scatter {
                x: vec![-74.0, -0.1, 139.7, 151.2],
                y: vec![40.7, 51.5, 35.7, -33.9],
                sizes: vec![28.0],
                color: Color::from_hex("#2b5b84").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Star,
                edgecolor: Some(Color::WHITE),
                edgewidth: 0.5,
                alpha: 1.0,
                label: None,
                zorder: 3,
            });
            ax.add_series(SeriesSpec::Quiver {
                x: vec![-30.0, 60.0],
                y: vec![15.0, -15.0],
                u: vec![10.0, -10.0],
                v: vec![5.0, 8.0],
                color: Color::from_hex("#2a7b76").unwrap(),
                scale: None,
                linewidth: 1.0,
                head_length: 4.0,
                head_width: 3.0,
                alpha: 1.0,
                label: None,
                zorder: 4,
            });
        }

        // 2: Globe3D (Hardware Z-buffer)
        {
            let ax = fig.axes_mut(2).unwrap();
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 20.0,
                    azim_deg: 15.0,
                    distance: 2.2,
                    fov_deg: 38.0,
                    orthographic: false,
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Color::from_hex("#4a89bd").unwrap(),
                land_color: Color::from_hex("#87a96b").unwrap(),
            };
            ax.set_title("3D Globe");
            ax.add_series(SeriesSpec::Scatter {
                x: vec![0.0, 15.0, -74.0],
                y: vec![51.5, 48.0, 40.7],
                sizes: vec![36.0],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
            ax.add_series(SeriesSpec::Line {
                x: vec![-74.0, -40.0, 0.0, 30.0],
                y: vec![40.7, 48.0, 51.5, 30.0],
                label: None,
                color: Color::from_hex("#d4a03c").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 1,
            });
        }

        let layout = solve_layout(&fig).unwrap();
        let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
        for al in &layout.axes {
            let pb = al.plot_box;
            let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
            let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
            let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
            let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
            let mut non_white = 0usize;
            for py in y0..y1 {
                for px in x0..x1 {
                    let idx = ((py * img.width + px) * 4) as usize;
                    if img.pixels[idx] < 250 || img.pixels[idx + 1] < 250 || img.pixels[idx + 2] < 250 {
                        non_white += 1;
                    }
                }
            }
            assert!(
                non_white > 400,
                "subplot {} appears empty (non_white={non_white})",
                al.axes_id
            );
        }
    }

    #[test]
    fn twin_axes_panels_hexbin_stem_pie_streamplot_patches_and_mathtext() {
        use megaplot_core::{AxesSpec, ColorNorm, GridCell, PanelSpec, PatchSpec};

        let mut fig = FigureSpec::subplots(2, 2).with_suptitle(r"Suite: $\alpha^2 + \beta_0 \le \infty$");

        // Subplot 0: twin_x + twin_y + panel + mathtext + ColorNorm::Log colorbar
        {
            let mut tx = AxesSpec::new(100, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
            tx.set_ylabel(r"Twin Y ($\mu$m)");
            tx.add_line(vec![0.0, 1.0, 2.0, 3.0], vec![100.0, 250.0, 180.0, 400.0], Some("TwinX"), &Theme::ultraplot());

            let mut ty = AxesSpec::new(101, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
            ty.set_xlabel("Top X");
            ty.add_line(vec![10.0, 20.0, 30.0], vec![1.0, 2.0, 1.5], Some("TwinY"), &Theme::ultraplot());

            let mut panel_ax = AxesSpec::new(102, GridCell { row: 0, col: 0, rowspan: 1, colspan: 1 });
            panel_ax.set_xlabel("Hist");
            panel_ax.add_histogram(vec![0.5, 1.0, 1.1, 1.5, 2.0, 2.2, 2.8], 4, None, &Theme::ultraplot());

            let ax = fig.axes_mut(0).unwrap();
            ax.set_title(r"$\Delta E$ & Twins")
                .set_xlabel(r"$x_0$ (m)")
                .set_ylabel(r"$\gamma$ (s$^{-1}$)");
            ax.add_line(vec![0.0, 1.0, 2.0, 3.0], vec![1.0, 2.5, 1.8, 3.2], Some("Main"), &Theme::ultraplot());
            ax.twin_x = Some(Box::new(tx));
            ax.twin_y = Some(Box::new(ty));
            ax.panels.push(PanelSpec {
                side: Side::Right,
                width_pt: 32.0,
                pad_pt: 6.0,
                axes: Box::new(panel_ax),
            });
        }

        // Subplot 1: HexBin with ColorNorm::Log + Log colorbar
        {
            let ax = fig.axes_mut(1).unwrap();
            ax.set_title("HexBin LogNorm");
            ax.config.color_norm = ColorNorm::Log;
            let mut hx = Vec::new();
            let mut hy = Vec::new();
            for i in 0..400 {
                let t = i as f64 * 0.13;
                hx.push((t.sin() * (i as f64 / 400.0)) * 2.0);
                hy.push((t.cos() * (i as f64 / 400.0)) * 2.0);
            }
            ax.add_series(SeriesSpec::HexBin {
                x: hx,
                y: hy,
                gridsize: 8,
                colormap: "Fire".into(),
                vmin: Some(1.0),
                vmax: Some(20.0),
                norm: ColorNorm::Log,
                alpha: 0.95,
                label: None,
                zorder: 1,
            });
            fig.add_colorbar(GuideTarget::Axes(1), Side::Right, "Fire", 1.0, 20.0, Some("Count"));
        }

        // Subplot 2: Stem + all 8 PatchSpec variants
        {
            let ax = fig.axes_mut(2).unwrap();
            ax.set_title("Stem & Patches");
            ax.set_xlim(-0.5, 5.5).set_ylim(-1.0, 4.5);
            ax.add_series(SeriesSpec::Stem {
                x: vec![0.5, 1.5, 2.5, 3.5, 4.5],
                y: vec![1.2, 2.8, 1.9, 3.4, 2.1],
                baseline: 0.0,
                line_color: Color::from_hex("#2b5b84").unwrap(),
                marker_color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.3,
                markersize: 5.5,
                alpha: 1.0,
                label: Some("Stems".into()),
                zorder: 2,
            });
            ax.add_patch(PatchSpec::HLine {
                y: 2.0,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::from_hex("#7a8288").unwrap(),
                linewidth: 1.0,
                linestyle: LineStyle::Dashed,
                alpha: 0.8,
                label: None,
            });
            ax.add_patch(PatchSpec::VLine {
                x: 2.5,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: Color::from_hex("#7a8288").unwrap(),
                linewidth: 1.0,
                linestyle: LineStyle::Dotted,
                alpha: 0.8,
                label: None,
            });
            ax.add_patch(PatchSpec::HSpan {
                ymin: 0.2,
                ymax: 0.8,
                xmin_frac: 0.0,
                xmax_frac: 1.0,
                color: Color::from_hex("#2a7b76").unwrap(),
                alpha: 0.15,
                edgecolor: None,
                label: None,
            });
            ax.add_patch(PatchSpec::VSpan {
                xmin: 1.0,
                xmax: 2.0,
                ymin_frac: 0.0,
                ymax_frac: 1.0,
                color: Color::from_hex("#d4a03c").unwrap(),
                alpha: 0.15,
                edgecolor: None,
                label: None,
            });
            ax.add_patch(PatchSpec::Rect {
                x: 3.0,
                y: 0.4,
                width: 0.8,
                height: 0.8,
                facecolor: Color::from_hex("#7e5a82").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.5,
            });
            ax.add_patch(PatchSpec::Circle {
                cx: 1.0,
                cy: 3.3,
                radius: 0.45,
                facecolor: Color::from_hex("#d4a03c").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.6,
            });
            ax.add_patch(PatchSpec::Polygon {
                points: vec![[3.8, 2.8], [4.6, 3.6], [4.2, 3.9], [3.5, 3.4]],
                facecolor: Color::from_hex("#2a7b76").unwrap(),
                edgecolor: Some(Color::BLACK),
                edgewidth: 0.6,
                alpha: 0.5,
            });
            ax.add_patch(PatchSpec::Arrow {
                x: 3.5,
                y: 3.4,
                xytext: [2.2, 3.9],
                text: Some("Peak".into()),
                color: Color::from_hex("#22252A").unwrap(),
                linewidth: 1.1,
                head_length: 4.5,
                head_width: 3.0,
                font_size: Some(8.0),
            });
        }

        // Subplot 3: Pie + StreamPlot (wait: test Pie & StreamPlot in 2 separate subplots by expanding to 2x3 or using 2 figures)
        {
            let ax = fig.axes_mut(3).unwrap();
            ax.set_title("StreamPlot");
            let g = 10usize;
            let xs: Vec<f64> = (0..g).map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64)).collect();
            let ys = xs.clone();
            let mut u = Vec::with_capacity(g * g);
            let mut v = Vec::with_capacity(g * g);
            for &yv in &ys {
                for &xv in &xs {
                    u.push(-yv);
                    v.push(xv);
                }
            }
            ax.add_series(SeriesSpec::StreamPlot {
                x: xs,
                y: ys,
                u,
                v,
                nrows: g,
                ncols: g,
                density: 0.6,
                color: None,
                colormap: Some("Viridis".into()),
                linewidth: 1.1,
                arrow_size: 1.0,
                alpha: 1.0,
                label: Some("Vortex".into()),
                zorder: 1,
            });
        }

        let img = render_rgba_with_options(&fig, &RenderOptions::fast(110.0)).unwrap();
        assert!(count_non_bg_pixels(&img, [255, 255, 255, 255]) > 4000);
        let png = encode_png(&img).unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");

        // Pie standalone figure
        let mut fig_pie = FigureSpec::subplots(1, 1);
        {
            let ax = fig_pie.axes_mut(0).unwrap();
            ax.set_title("Pie Chart");
            ax.add_series(SeriesSpec::Pie {
                values: vec![35.0, 25.0, 20.0, 20.0],
                labels: vec!["Alpha".into(), "Beta".into(), "Gamma".into(), "Delta".into()],
                colors: vec![],
                explode: vec![0.08, 0.0, 0.0, 0.0],
                start_angle_deg: 90.0,
                show_pct: true,
                alpha: 1.0,
                zorder: 1,
            });
        }
        let pie_img = render_rgba_with_options(&fig_pie, &RenderOptions::quality(110.0)).unwrap();
        assert!(count_non_bg_pixels(&pie_img, [255, 255, 255, 255]) > 2000);
    }

    #[test]
    fn wide_aspect_circle_markers_stay_circular_and_decimation_handles_edge_cases() {
        use megaplot_core::{ColorNorm, ScaleKind};
        use megaplot_layout::Rect;
        use crate::tessellate::{DataMapper2D, decimate_line_minmax};

        // 1. Wide 8x2 inch figure: instanced SDF circle must have equal pixel width and height
        let mut fig = FigureSpec::subplots(1, 1).with_size_in(8.0, 2.0);
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
            ax.add_series(SeriesSpec::Scatter {
                x: vec![5.0],
                y: vec![5.0],
                sizes: vec![400.0], // diameter 20pt -> radius 10pt
                color: Color::from_rgba8(220, 20, 20, 255),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 1,
            });
            // Also verify TwoSlope colorbar renders cleanly on GPU
            ax.config.color_norm = ColorNorm::TwoSlope { vcenter: 0.0 };
        }
        fig.add_colorbar(GuideTarget::Axes(0), Side::Right, "BuRd", -1.0, 3.0, Some("Delta"));

        let img = render_rgba_with_options(&fig, &RenderOptions::fast(144.0)).unwrap();
        let mut min_x = u32::MAX;
        let mut max_x = 0u32;
        let mut min_y = u32::MAX;
        let mut max_y = 0u32;
        for py in 0..img.height {
            for px in 0..img.width {
                let idx = ((py * img.width + px) * 4) as usize;
                let r = img.pixels[idx];
                let g = img.pixels[idx + 1];
                let b = img.pixels[idx + 2];
                // Isolate the red scatter circle (not the colorbar)
                if px < img.width * 3 / 4 && r > 180 && g < 80 && b < 80 {
                    min_x = min_x.min(px);
                    max_x = max_x.max(px);
                    min_y = min_y.min(py);
                    max_y = max_y.max(py);
                }
            }
        }
        assert!(max_x > min_x && max_y > min_y, "circle marker not found");
        let w = (max_x - min_x + 1) as i32;
        let h = (max_y - min_y + 1) as i32;
        assert!(
            (w - h).abs() <= 2,
            "circle marker distorted on 4:1 aspect figure: width={w}px, height={h}px"
        );

        // 2. decimate_line_minmax rejects non-monotonic and NaN lines cleanly,
        //    and picks the exact entering anchor when duplicate x values lie left of plot_box
        let pb = Rect::new(10.0, 10.0, 50.0, 50.0);
        let mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: (2.0, 8.0),
            y_bounds: (0.0, 10.0),
            xscale: &ScaleKind::Linear,
            yscale: &ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
        };
        let n = 500usize;
        let mut non_mono_x: Vec<f64> = (0..n).map(|i| (i as f64 * 0.1).sin() * 5.0 + 5.0).collect();
        let y_vals: Vec<f64> = (0..n).map(|i| (i % 10) as f64).collect();
        assert!(decimate_line_minmax(&non_mono_x, &y_vals, &mapper, 72.0).is_none());

        non_mono_x = (0..n).map(|i| i as f64 * 0.02).collect();
        let mut nan_y = y_vals.clone();
        nan_y[10] = f64::NAN;
        assert!(decimate_line_minmax(&non_mono_x, &nan_y, &mapper, 72.0).is_none());

        // Duplicate x=0.0 outside left boundary with y=0.0 then y=10.0: anchor must be y=10.0 (py = pb.y = 10.0)
        let mut x_dup = vec![0.0, 0.0];
        let mut y_dup = vec![0.0, 10.0];
        for i in 0..300 {
            x_dup.push(2.0 + 6.0 * (i as f64 / 299.0));
            y_dup.push(5.0);
        }
        let dec = decimate_line_minmax(&x_dup, &y_dup, &mapper, 72.0).unwrap();
        assert!((dec[0].1 - pb.y).abs() < 1e-6, "expected entering anchor at y=10.0 (py=10.0), got {:?}", dec[0]);
    }

    #[test]
    fn globe3d_textured_shader_horizon_ring_and_multi_subplot_depth() {
        let mut fig = FigureSpec::subplots(1, 2).with_suptitle("Dual Globes");

        // Subplot 0: Perspective globe centered on Atlantic/Europe with default-transparent fallback
        {
            let ax = fig.axes_mut(0).unwrap();
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 25.0,
                    azim_deg: 10.0,
                    distance: 2.2,
                    fov_deg: 38.0,
                    orthographic: false,
                },
                show_coastlines: true,
                show_graticules: true,
                ocean_color: Color::TRANSPARENT,
                land_color: Color::TRANSPARENT,
            };
            ax.add_series(SeriesSpec::Line {
                x: vec![-74.0, -40.0, 0.0, 20.0],
                y: vec![40.7, 45.0, 51.5, 48.0],
                label: None,
                color: Color::from_hex("#c85a32").unwrap(),
                linewidth: 1.5,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
                markersize: 0.0,
                alpha: 1.0,
                step: StepMode::None,
                zorder: 1,
            });
            ax.add_series(SeriesSpec::Scatter {
                x: vec![0.0, -74.0],
                y: vec![51.5, 40.7],
                sizes: vec![30.0],
                color: Color::from_hex("#c85a32").unwrap(),
                c_values: None,
                colormap: None,
                vmin: None,
                vmax: None,
                marker: MarkerShape::Circle,
                edgecolor: None,
                edgewidth: 0.0,
                alpha: 1.0,
                label: None,
                zorder: 2,
            });
        }

        // Subplot 1: Orthographic globe with explicit ocean/land colors
        {
            let ax = fig.axes_mut(1).unwrap();
            ax.projection = AxesProjection::Globe3D {
                camera: Camera3D {
                    elev_deg: 15.0,
                    azim_deg: 110.0,
                    distance: 2.5,
                    fov_deg: 38.0,
                    orthographic: true,
                },
                show_coastlines: true,
                show_graticules: false,
                ocean_color: Color::from_hex("#DCEBF7").unwrap(),
                land_color: Color::from_hex("#D5DEC8").unwrap(),
            };
        }

        let layout = solve_layout(&fig).unwrap();
        let cache = SceneCache::build_with_options(&fig, &layout, &RenderOptions::quality(110.0))
            .unwrap();
        let globe_batches = cache
            .items
            .iter()
            .filter(|it| matches!(it, SceneItem::BatchGlobe(_)))
            .count();
        assert_eq!(globe_batches, 2, "expected 2 BatchGlobe items");

        for msaa in [false, true] {
            let img = cache.render_rgba_with_msaa(110.0, msaa).unwrap();
            for al in &layout.axes {
                let pb = al.plot_box;
                let x0 = pt_to_px(pb.x, 110.0).floor() as u32;
                let y0 = pt_to_px(pb.y, 110.0).floor() as u32;
                let x1 = (pt_to_px(pb.right(), 110.0).ceil() as u32).min(img.width);
                let y1 = (pt_to_px(pb.bottom(), 110.0).ceil() as u32).min(img.height);
                let mut non_white = 0usize;
                let mut distinct_bright = 0usize;
                for py in y0..y1 {
                    for px in x0..x1 {
                        let idx = ((py * img.width + px) * 4) as usize;
                        let r = img.pixels[idx];
                        let g = img.pixels[idx + 1];
                        let b = img.pixels[idx + 2];
                        if r < 250 || g < 250 || b < 250 {
                            non_white += 1;
                            if r > 170 && g > 170 && b > 170 {
                                distinct_bright += 1;
                            }
                        }
                    }
                }
                assert!(
                    non_white > 1000 && distinct_bright > 800,
                    "globe subplot {} (msaa={msaa}) should render bright textured sphere (non_white={non_white}, bright={distinct_bright})",
                    al.axes_id
                );
            }
        }
    }

    #[test]
    fn streamplot_arrowhead_proportions_and_short_streamline_threshold() {
        use megaplot_core::{ColorNorm, ScaleKind};
        use megaplot_layout::Rect;
        use crate::tessellate::{DataMapper2D, MeshBuilder2D};
        use crate::tessellate_v2::tessellate_streamplot;

        // Helper: run tessellate_streamplot with given plot_box size and arrow_size,
        // returning (total_triangle_count, body_triangle_count_without_arrows)
        let run_case = |box_size_pt: f64, arrow_size: f64| -> usize {
            let pb = Rect::new(0.0, 0.0, box_size_pt, box_size_pt);
            let mapper = DataMapper2D {
                plot_box: pb,
                x_bounds: (-1.0, 1.0),
                y_bounds: (-1.0, 1.0),
                xscale: &ScaleKind::Linear,
                yscale: &ScaleKind::Linear,
                invert_x: false,
                invert_y: false,
            };
            let g = 8usize;
            let xs: Vec<f64> = (0..g).map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64)).collect();
            let ys = xs.clone();
            let u = vec![1.0; g * g];
            let v = vec![0.0; g * g];
            let mut b2 = MeshBuilder2D::new(200.0, 200.0);
            tessellate_streamplot(
                &mut b2,
                &xs,
                &ys,
                &u,
                &v,
                g,
                g,
                0.5,
                Some(Color::from_hex("#2b5b84").unwrap()),
                None,
                1.0,
                arrow_size,
                1.0,
                &ColorNorm::Linear,
                &mapper,
                &Theme::ultraplot(),
            )
            .unwrap();
            b2.indices.len() / 3
        };

        // Tiny 8x8 pt plot box -> every streamline < 12.0 pt, so ZERO arrowheads should be added
        let tris_tiny_no_arrow = run_case(8.0, 0.0);
        let tris_tiny_with_arrow = run_case(8.0, 4.0);
        assert_eq!(
            tris_tiny_no_arrow, tris_tiny_with_arrow,
            "streamlines shorter than 12pt must not emit arrowheads"
        );

        // Normal 200x200 pt plot box -> each streamline >= 12.0 pt emits exactly 1 triangle (3 verts)
        let tris_normal_no_arrow = run_case(200.0, 0.0);
        let tris_normal_with_arrow = run_case(200.0, 100.0);
        assert!(tris_normal_with_arrow > tris_normal_no_arrow);

        // Verify clamped arrowhead size even with huge arrow_size=100.0:
        // head_len is clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt
        let pb = Rect::new(0.0, 0.0, 200.0, 200.0);
        let mapper = DataMapper2D {
            plot_box: pb,
            x_bounds: (-1.0, 1.0),
            y_bounds: (-1.0, 1.0),
            xscale: &ScaleKind::Linear,
            yscale: &ScaleKind::Linear,
            invert_x: false,
            invert_y: false,
        };
        let g = 8usize;
        let xs: Vec<f64> = (0..g).map(|i| -1.0 + 2.0 * (i as f64 / (g - 1) as f64)).collect();
        let ys = xs.clone();
        let u = vec![1.0; g * g];
        let v = vec![0.0; g * g];
        let mut b2_base = MeshBuilder2D::new(200.0, 200.0);
        tessellate_streamplot(
            &mut b2_base,
            &xs,
            &ys,
            &u,
            &v,
            g,
            g,
            0.5,
            Some(Color::from_hex("#2b5b84").unwrap()),
            None,
            1.0,
            0.0,
            1.0,
            &ColorNorm::Linear,
            &mapper,
            &Theme::ultraplot(),
        )
        .unwrap();
        let mut b2_arrow = MeshBuilder2D::new(200.0, 200.0);
        tessellate_streamplot(
            &mut b2_arrow,
            &xs,
            &ys,
            &u,
            &v,
            g,
            g,
            0.5,
            Some(Color::from_hex("#2b5b84").unwrap()),
            None,
            1.0,
            100.0,
            1.0,
            &ColorNorm::Linear,
            &mapper,
            &Theme::ultraplot(),
        )
        .unwrap();
        // Check exact arrowhead count = 1 triangle (3 verts) per streamline,
        // and check the last streamline's arrowhead triangle dimensions:
        // head_len clamped to 6.5pt, head_w = 6.5 * 0.62 = 4.03pt.
        let streamlines = megaplot_core::compute_streamlines(&xs, &ys, &u, &v, g, g, 0.5);
        assert!(!streamlines.is_empty());
        assert_eq!(
            b2_arrow.verts.len() - b2_base.verts.len(),
            streamlines.len() * 3,
            "expected exactly 1 arrowhead triangle (3 verts) per streamline"
        );
        assert_eq!(
            b2_arrow.indices.len() - b2_base.indices.len(),
            streamlines.len() * 3,
            "expected exactly 1 arrowhead triangle (3 indices) per streamline"
        );
        let n_verts = b2_arrow.verts.len();
        let tip = b2_arrow.verts[n_verts - 3].pos;
        let b0 = b2_arrow.verts[n_verts - 2].pos;
        let b1 = b2_arrow.verts[n_verts - 1].pos;
        let base_mid = [0.5 * (b0[0] + b1[0]), 0.5 * (b0[1] + b1[1])];
        let len = (tip[0] - base_mid[0]).hypot(tip[1] - base_mid[1]);
        let width = (b0[0] - b1[0]).hypot(b0[1] - b1[1]);
        assert!((len - 6.5).abs() < 0.05, "expected clamped head_len=6.5, got {len}");
        assert!((width - 6.5 * 0.62).abs() < 0.05, "expected head_w=4.03, got {width}");
    }
}
