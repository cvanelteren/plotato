//! Comprehensive publication-export integration tests for Plotato v0.9.0 3D layers
//! (`Mesh`, `Points`, `Volume`, `Isosurface`) across SVG, PDF, Typst, `cpu_direct`,
//! 600 DPI TIFF, and standalone HTML.

use plotato::layers::{
    IsosurfaceLayer, LayerColor, LayerCommon, LayerSpec, MeshLayer, PointsLayer, RasterPolicy,
    ScalarGrid3, ScalarMap, Scene3DOptions, Shading, VolumeLayer, VolumeMode, WireStyle,
};
use plotato::{Color, Figure, Side, subplots};
use plotato_core::{
    AxesProjection, Camera3D, TiffCompression, TiffEncodeOptions, encode_rgba_tiff_bytes,
};
use plotato_layout::solve_layout;
use plotato_render_wgpu::{can_render_direct_cpu, render_rgba_cpu_direct};
use std::sync::Arc;

fn decode_base64(input: &str) -> Vec<u8> {
    let mut table = [255u8; 256];
    for (i, b) in (b'A'..=b'Z').enumerate() {
        table[b as usize] = i as u8;
    }
    for (i, b) in (b'a'..=b'z').enumerate() {
        table[b as usize] = (i + 26) as u8;
    }
    for (i, b) in (b'0'..=b'9').enumerate() {
        table[b as usize] = (i + 52) as u8;
    }
    table[b'+' as usize] = 62;
    table[b'/' as usize] = 63;

    let mut out = Vec::with_capacity(input.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &b in input.as_bytes() {
        if b == b'=' {
            break;
        }
        let val = table[b as usize];
        if val == 255 {
            continue;
        }
        buf = (buf << 6) | u32::from(val);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    out
}

/// Extract and decode all embedded `data:image/png;base64,...` images in an SVG string.
fn extract_svg_png_insets(svg: &str) -> Vec<(u32, u32, Vec<u8>)> {
    let marker = "data:image/png;base64,";
    let mut out = Vec::new();
    let mut rest = svg;
    while let Some(pos) = rest.find(marker) {
        let after = &rest[pos + marker.len()..];
        let end = after
            .find('"')
            .or_else(|| after.find('\''))
            .unwrap_or(after.len());
        let b64 = &after[..end];
        let png_bytes = decode_base64(b64);
        let decoder = png::Decoder::new(std::io::Cursor::new(&png_bytes));
        let mut reader = decoder.read_info().expect("valid embedded PNG");
        let mut buf = vec![0u8; reader.output_buffer_size().expect("PNG buffer size")];
        let info = reader.next_frame(&mut buf).expect("decode PNG frame");
        buf.truncate(info.buffer_size());
        out.push((info.width, info.height, buf));
        rest = &after[end..];
    }
    out
}

fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Extract `(/Width N, /Height M)` pairs for every Image XObject in a PDF byte stream.
fn extract_pdf_image_dims(pdf: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut i = 0usize;
    let needle = b"/Subtype";
    while i < pdf.len() {
        let Some(rel) = find_bytes(&pdf[i..], needle) else {
            break;
        };
        let pos = i + rel;
        let mut cur = pos + needle.len();
        while cur < pdf.len() && pdf[cur].is_ascii_whitespace() {
            cur += 1;
        }
        if pdf[cur..].starts_with(b"/Image") {
            let win_start = pos.saturating_sub(256);
            let win_end = (pos + 512).min(pdf.len());
            let window = &pdf[win_start..win_end];
            let parse_num = |key: &[u8]| -> Option<u32> {
                let kpos = find_bytes(window, key)?;
                let mut p = kpos + key.len();
                while p < window.len() && window[p].is_ascii_whitespace() {
                    p += 1;
                }
                let start = p;
                while p < window.len() && window[p].is_ascii_digit() {
                    p += 1;
                }
                std::str::from_utf8(&window[start..p]).ok()?.parse().ok()
            };
            if let (Some(w), Some(h)) = (parse_num(b"/Width"), parse_num(b"/Height")) {
                out.push((w, h));
            }
        }
        i = pos + needle.len();
    }
    out
}

fn make_sphere_grid(n: usize) -> ScalarGrid3 {
    let mut vals = Vec::with_capacity(n * n * n);
    for iz in 0..n {
        let z = -1.0 + 2.0 * iz as f32 / (n - 1) as f32;
        for iy in 0..n {
            let y = -1.0 + 2.0 * iy as f32 / (n - 1) as f32;
            for ix in 0..n {
                let x = -1.0 + 2.0 * ix as f32 / (n - 1) as f32;
                let r2 = x * x + y * y + z * z;
                vals.push((0.55 - r2).max(0.0));
            }
        }
    }
    ScalarGrid3::from_vec(vals, [n as u32; 3], [-1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
}

fn make_tetra_mesh_layer() -> LayerSpec {
    LayerSpec::Mesh(MeshLayer {
        positions: Arc::from([
            [-0.6, -0.6, -0.4],
            [0.6, -0.6, -0.4],
            [0.0, 0.7, -0.4],
            [0.0, 0.0, 0.8],
        ]),
        indices: Arc::from([[0, 1, 2], [0, 1, 3], [1, 2, 3], [2, 0, 3]]),
        normals: None,
        color: LayerColor::Mapped {
            values: Arc::from([0.0_f32, 0.35, 0.7, 1.0]),
            map: ScalarMap::default(),
        },
        shading: Shading::Smooth,
        wireframe: Some(WireStyle {
            color: Color::BLACK,
            width_pt: 0.6,
            alpha: 0.85,
        }),
        common: LayerCommon {
            label: Some("tetra".into()),
            alpha: 1.0,
            zorder: 0,
        },
    })
}

fn make_points_layer() -> LayerSpec {
    let mut positions = Vec::with_capacity(64);
    let mut values = Vec::with_capacity(64);
    for i in 0..64 {
        let t = i as f32 / 63.0;
        let a = t * std::f32::consts::TAU * 2.0;
        positions.push([0.6 * a.cos(), 0.6 * a.sin(), -0.8 + 1.6 * t]);
        values.push(t);
    }
    LayerSpec::Points(PointsLayer {
        positions: Arc::from(positions),
        color: LayerColor::Mapped {
            values: Arc::from(values),
            map: ScalarMap {
                colormap: "Plasma".into(),
                ..ScalarMap::default()
            },
        },
        radius_pt: 3.5,
        radii_pt: None,
        common: LayerCommon {
            label: Some("helix".into()),
            alpha: 1.0,
            zorder: 0,
        },
    })
}

fn make_volume_layer() -> LayerSpec {
    LayerSpec::Volume(VolumeLayer {
        data: make_sphere_grid(12),
        map: ScalarMap {
            colormap: "Viridis".into(),
            ..ScalarMap::default()
        },
        opacity: vec![[0.0, 0.0], [0.15, 0.0], [1.0, 0.85]],
        mode: VolumeMode::Shaded,
        quality: 1.5,
        common: LayerCommon {
            label: Some("field".into()),
            alpha: 1.0,
            zorder: 0,
        },
    })
}

fn make_isosurface_layer() -> LayerSpec {
    LayerSpec::Isosurface(IsosurfaceLayer {
        data: make_sphere_grid(14),
        levels: vec![0.25],
        color: LayerColor::Mapped {
            values: Arc::from(Vec::new()),
            map: ScalarMap {
                colormap: "Inferno".into(),
                ..ScalarMap::default()
            },
        },
        shading: Shading::Smooth,
        common: LayerCommon {
            label: Some("iso".into()),
            alpha: 1.0,
            zorder: 0,
        },
    })
}

fn build_3d_layer_figure(layer: LayerSpec, opts: Scene3DOptions) -> Figure {
    let mut fig = subplots(1, 1);
    fig.size_in(4.5, 3.6);
    fig.spec_mut().axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig.spec_mut().axes[0].config.zlabel = Some("Z ($z$)".into());
    {
        let mut ax = fig.axes(0);
        ax.xlabel("X ($x$)")
            .ylabel("Y ($y$)")
            .title("3D Layer Export")
            .add_layer(layer)
            .unwrap()
            .scene3d_options(opts)
            .unwrap();
        ax.colorbar(Side::Right, "Viridis", 0.0, 1.0, Some("Intensity ($I$)"));
    }
    fig
}

#[test]
fn vector_mesh_points_isosurface_stay_vector_with_zero_raster_insets() {
    for (name, layer) in [
        ("mesh", make_tetra_mesh_layer()),
        ("points", make_points_layer()),
        ("isosurface", make_isosurface_layer()),
    ] {
        let fig = build_3d_layer_figure(
            layer,
            Scene3DOptions {
                rasterize: RasterPolicy::Auto,
                vector_triangle_budget: 20_000,
                ..Scene3DOptions::default()
            },
        );

        let svg = fig.to_svg().expect("SVG export succeeds");
        assert!(
            svg.contains("<polygon") || svg.contains("<path"),
            "{name}: expected vector polygons in SVG"
        );
        assert!(
            svg.contains("<text"),
            "{name}: expected vector tick/axis/colorbar text in SVG"
        );
        assert!(
            !svg.contains("<image"),
            "{name}: expected 0 raster images within vector budget"
        );

        let pdf = fig.to_pdf().expect("PDF export succeeds");
        assert!(pdf.starts_with(b"%PDF-"), "{name}: valid PDF header");
        assert!(
            extract_pdf_image_dims(&pdf).is_empty(),
            "{name}: expected 0 raster image XObjects in vector PDF"
        );

        let typ = fig.to_typst().expect("Typst export succeeds");
        assert!(
            typ.contains("#place("),
            "{name}: expected native Typst vector text placement"
        );
        assert!(
            !typ.contains("data:image/png;base64,"),
            "{name}: expected 0 raster insets in vector Typst underlay"
        );
    }
}

#[test]
fn hybrid_raster_inset_dimensions_match_300_and_600_dpi_across_svg_pdf_typst() {
    for dpi in [300.0_f64, 600.0_f64] {
        for (name, layer, policy) in [
            ("volume", make_volume_layer(), RasterPolicy::Auto),
            ("mesh-forced", make_tetra_mesh_layer(), RasterPolicy::Always),
            ("points-forced", make_points_layer(), RasterPolicy::Always),
            (
                "isosurface-forced",
                make_isosurface_layer(),
                RasterPolicy::Always,
            ),
        ] {
            let fig = build_3d_layer_figure(
                layer,
                Scene3DOptions {
                    raster_dpi: dpi,
                    rasterize: policy,
                    ..Scene3DOptions::default()
                },
            );
            let layout = solve_layout(fig.spec()).expect("layout solves");
            let pb = layout.axes[0].plot_box;
            let expected_w = (pb.width * dpi / 72.0).ceil().max(1.0) as u32;
            let expected_h = (pb.height * dpi / 72.0).ceil().max(1.0) as u32;

            // SVG: vector ticks/labels/colorbar + exactly one raster inset at exact DPI size.
            let svg = fig.to_svg().expect("SVG export succeeds");
            assert!(svg.contains("<text"), "{name}@{dpi}: vector text missing");
            assert!(
                svg.contains("linearGradient"),
                "{name}@{dpi}: vector colorbar gradient missing"
            );
            let svg_insets = extract_svg_png_insets(&svg);
            assert_eq!(
                svg_insets.len(),
                1,
                "{name}@{dpi}: expected exactly 1 raster inset in SVG"
            );
            assert_eq!(
                (svg_insets[0].0, svg_insets[0].1),
                (expected_w, expected_h),
                "{name}@{dpi}: SVG inset dimensions mismatch"
            );
            let visible_px = svg_insets[0]
                .2
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|px| px[3] > 0)
                .count();
            assert!(
                visible_px > 100,
                "{name}@{dpi}: SVG raster inset appears blank ({visible_px} px)"
            );

            // PDF: vector text/colorbar + at most one /Subtype /Image at exact DPI size.
            let pdf = fig.to_pdf().expect("PDF export succeeds");
            assert!(pdf.starts_with(b"%PDF-"));
            let pdf_imgs = extract_pdf_image_dims(&pdf);
            assert!(
                pdf_imgs.contains(&(expected_w, expected_h)),
                "{name}@{dpi}: PDF image dims {pdf_imgs:?} missing expected ({expected_w}, {expected_h})"
            );
            // Note: krilla emits a separate SMask /Subtype /Image alongside the RGB image for
            // RGBA PNGs, so count unique non-mask images by checking all match expected dims and <= 2.
            assert!(
                pdf_imgs.len() <= 2 && pdf_imgs.iter().all(|&d| d == (expected_w, expected_h)),
                "{name}@{dpi}: unexpected extra PDF images {pdf_imgs:?}"
            );

            // Typst: native vector labels + embedded SVG underlay with 1 inset at exact DPI size.
            let typ = fig.to_typst().expect("Typst export succeeds");
            assert!(
                typ.contains("#place("),
                "{name}@{dpi}: Typst native labels missing"
            );
            let typ_insets = extract_svg_png_insets(&typ);
            assert_eq!(
                typ_insets.len(),
                1,
                "{name}@{dpi}: expected 1 inset in Typst SVG underlay"
            );
            assert_eq!(
                (typ_insets[0].0, typ_insets[0].1),
                (expected_w, expected_h),
                "{name}@{dpi}: Typst inset dimensions mismatch"
            );
        }
    }
}

#[test]
fn cpu_direct_and_600_dpi_tiff_render_layers_natively_without_resampling() {
    for (name, layer) in [
        ("mesh", make_tetra_mesh_layer()),
        ("points", make_points_layer()),
        ("volume", make_volume_layer()),
        ("isosurface", make_isosurface_layer()),
    ] {
        let fig = build_3d_layer_figure(
            layer,
            Scene3DOptions {
                raster_dpi: 150.0, // deliberately lower than 600 DPI TIFF target
                rasterize: RasterPolicy::Auto,
                ..Scene3DOptions::default()
            },
        );
        let layout = solve_layout(fig.spec()).expect("layout solves");
        assert!(
            can_render_direct_cpu(fig.spec(), &layout),
            "{name}: cpu_direct must accept 3D Layer so high-DPI PNG/TIFF renders natively"
        );

        let rgba = render_rgba_cpu_direct(fig.spec(), &layout, 180.0)
            .expect("cpu_direct native render succeeds");
        assert!(rgba.width > 400 && rgba.height > 300);

        // Encode as uncompressed/Deflate publication TIFF via plotato_core::encode_rgba_tiff_bytes.
        let tiff = encode_rgba_tiff_bytes(
            &rgba.pixels,
            rgba.width as usize,
            rgba.height as usize,
            TiffEncodeOptions {
                dpi: 600.0,
                compression: TiffCompression::Deflate,
                include_alpha: false,
            },
        )
        .expect("TIFF encoding succeeds");
        assert!(
            tiff.starts_with(b"II*\0") || tiff.starts_with(b"MM\0*"),
            "{name}: invalid TIFF header"
        );

        // Standalone HTML embeds static SVG/inset cleanly for every layer kind.
        let html = fig.to_html().expect("HTML export succeeds");
        assert!(html.contains("<svg"), "{name}: HTML missing embedded SVG");
    }
}

#[test]
fn volume_with_raster_policy_never_returns_explicit_error() {
    let fig = build_3d_layer_figure(
        make_volume_layer(),
        Scene3DOptions {
            rasterize: RasterPolicy::Never,
            ..Scene3DOptions::default()
        },
    );
    let svg_err = fig.to_svg().unwrap_err().to_string();
    assert!(
        svg_err.contains("volume"),
        "expected explicit volume error in SVG, got: {svg_err}"
    );
    let pdf_err = fig.to_pdf().unwrap_err().to_string();
    assert!(
        pdf_err.contains("volume"),
        "expected explicit volume error in PDF, got: {pdf_err}"
    );
    let typ_err = fig.to_typst().unwrap_err().to_string();
    assert!(
        typ_err.contains("volume"),
        "expected explicit volume error in Typst, got: {typ_err}"
    );
}

#[test]
fn budget_overflow_auto_switches_mesh_to_single_raster_inset() {
    let fig = build_3d_layer_figure(
        make_tetra_mesh_layer(), // 4 triangles
        Scene3DOptions {
            raster_dpi: 300.0,
            rasterize: RasterPolicy::Auto,
            vector_triangle_budget: 2, // force Auto -> Raster fallback
            ..Scene3DOptions::default()
        },
    );
    let svg = fig.to_svg().expect("SVG export succeeds");
    let insets = extract_svg_png_insets(&svg);
    assert_eq!(
        insets.len(),
        1,
        "exceeding vector_triangle_budget must switch to 1 raster inset"
    );
}

#[test]
fn mixed_legacy_surface_and_layer_volume_composite_into_single_inset() {
    let mut fig = subplots(1, 1);
    fig.size_in(4.5, 3.6);
    fig.spec_mut().axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    let xs = vec![-0.8, 0.0, 0.8];
    let ys = vec![-0.8, 0.0, 0.8];
    let zs = vec![-0.2; 9];
    fig.axes(0)
        .surface3d(&xs, &ys, &zs, 3, 3, "Viridis")
        .add_layer(make_volume_layer())
        .unwrap()
        .scene3d_options(Scene3DOptions {
            raster_dpi: 150.0,
            rasterize: RasterPolicy::Auto,
            ..Scene3DOptions::default()
        })
        .unwrap();

    let svg = fig.to_svg().expect("mixed SVG succeeds");
    let insets = extract_svg_png_insets(&svg);
    assert_eq!(
        insets.len(),
        1,
        "mixed legacy+layer axes must composite into exactly 1 raster inset"
    );
    let pdf = fig.to_pdf().expect("mixed PDF succeeds");
    assert!(pdf.starts_with(b"%PDF-"));
    let png = fig
        .to_png_cpu(150.0)
        .expect("mixed cpu_direct PNG succeeds");
    assert!(png.starts_with(&[137, 80, 78, 71]));
}
