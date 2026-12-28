//! Publication-grade and interactive figure export pipeline for `plotato-window`.
//!
//! Static publication exports (`Pdf`, `Svg`, `Typst`, `Tiff300`, `Tiff600`, `Png`, and clean
//! `.json`) always strip interactive control metadata via [`FigureSpec::without_interactive`] so
//! journal outputs never carry interactive chrome. Standalone `Html` export preserves active
//! interactive state for zero-JS browser sharing.

use std::path::{Path, PathBuf};

use plotato_core::{FigureSpec, RenderOptions};
use plotato_geo::{TiffCompression, TiffEncodeOptions, encode_rgba_tiff_bytes};

use crate::WindowError;

/// Supported one-click publication and interactive export formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExportFormat {
    Pdf,
    Svg,
    Typst,
    Tiff300,
    Tiff600,
    Png,
    Html,
}

impl ExportFormat {
    /// File extension (without leading dot) for this format.
    pub fn extension(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Svg => "svg",
            Self::Typst => "typ",
            Self::Tiff300 | Self::Tiff600 => "tiff",
            Self::Png => "png",
            Self::Html => "html",
        }
    }

    /// Non-clobbering default file stem for quick exports.
    pub fn default_stem(self) -> &'static str {
        match self {
            Self::Pdf | Self::Svg | Self::Png => "plotato_export",
            Self::Typst => "plotato_publication",
            Self::Tiff300 => "plotato_publication_300dpi",
            Self::Tiff600 => "plotato_publication_600dpi",
            Self::Html => "plotato_interactive",
        }
    }

    /// Canonical format identifier emitted over `--stdio-ipc`.
    pub fn ipc_name(self) -> &'static str {
        match self {
            Self::Pdf => "pdf",
            Self::Svg => "svg",
            Self::Typst => "typst",
            Self::Tiff300 => "tiff300",
            Self::Tiff600 => "tiff600",
            Self::Png => "png",
            Self::Html => "html",
        }
    }

    /// Explicit DPI override for fixed-DPI publication raster formats.
    pub fn dpi_override(self) -> Option<f64> {
        match self {
            Self::Tiff300 => Some(300.0),
            Self::Tiff600 => Some(600.0),
            _ => None,
        }
    }

    /// Optional extra detail appended to the export confirmation toast.
    pub fn toast_detail(self) -> Option<&'static str> {
        match self {
            Self::Tiff300 => Some("300 DPI LZW"),
            Self::Tiff600 => Some("600 DPI LZW"),
            _ => None,
        }
    }
}

/// Pick the next non-colliding export filename in `dir`:
/// `<stem>.<ext>`, then `<stem>_1.<ext>`, `<stem>_2.<ext>`, ...
pub(crate) fn next_available_export_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let first = dir.join(format!("{stem}.{ext}"));
    if !first.exists() {
        return first;
    }
    let mut index = 1usize;
    loop {
        let candidate = dir.join(format!("{stem}_{index}.{ext}"));
        if !candidate.exists() {
            return candidate;
        }
        index += 1;
    }
}

/// Format a byte count into a compact human-readable string (`B`, `KB`, `MB`).
pub(crate) fn format_file_size(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 10 * 1024 {
        format!("{:.0} KB", bytes as f64 / 1024.0)
    } else if bytes >= 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

/// Export `spec` to `path` based on its file extension, returning bytes written.
///
/// Static formats (`svg`, `pdf`, `typ`, `tif`/`tiff`, `png`, `json`) always strip interactive
/// metadata via [`FigureSpec::without_interactive`]; `html` preserves `spec.interactive`.
pub(crate) fn export_spec_to_path_bytes(
    spec: &FigureSpec,
    path: &Path,
    default_dpi: f64,
    export_dpi: Option<f64>,
) -> Result<usize, WindowError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();

    let bytes_written = match ext.as_str() {
        "svg" => {
            let clean = spec.without_interactive();
            let svg = plotato_export_svg::render_svg(&clean)
                .map_err(|e| WindowError::Window(format!("svg export failed: {e}")))?;
            std::fs::write(path, svg.as_bytes())?;
            svg.len()
        }
        "pdf" => {
            let clean = spec.without_interactive();
            let pdf = plotato_export_pdf::render_pdf(&clean)
                .map_err(|e| WindowError::Window(format!("pdf export failed: {e}")))?;
            std::fs::write(path, &pdf)?;
            pdf.len()
        }
        "typ" => {
            let clean = spec.without_interactive();
            let typ = plotato_export_typst::render_typst(&clean)
                .map_err(|e| WindowError::Window(format!("typst export failed: {e}")))?;
            std::fs::write(path, typ.as_bytes())?;
            typ.len()
        }
        "tif" | "tiff" => {
            let clean = spec.without_interactive();
            let tiff_dpi = export_dpi.unwrap_or(300.0);
            let rgba = plotato_render_wgpu::render_rgba_with_options(
                &clean,
                &RenderOptions::quality(tiff_dpi),
            )?;
            let tiff_opts = TiffEncodeOptions {
                compression: TiffCompression::Lzw,
                dpi: tiff_dpi,
                include_alpha: false,
            };
            let bytes = encode_rgba_tiff_bytes(
                &rgba.pixels,
                rgba.width as usize,
                rgba.height as usize,
                tiff_opts,
            )
            .map_err(|e| WindowError::Window(format!("tiff export failed: {e}")))?;
            std::fs::write(path, &bytes)?;
            bytes.len()
        }
        "html" => {
            let html = plotato_wasm::render_interactive_html(spec)
                .map_err(|e| WindowError::Window(format!("html export failed: {e}")))?;
            std::fs::write(path, html.as_bytes())?;
            html.len()
        }
        "png" => {
            let clean = spec.without_interactive();
            let png_dpi = export_dpi.unwrap_or(default_dpi);
            let png = plotato_render_wgpu::render_png_with_options(
                &clean,
                &RenderOptions::quality(png_dpi),
            )?;
            std::fs::write(path, &png)?;
            png.len()
        }
        "json" => {
            let clean = spec.without_interactive();
            let json = serde_json::to_string_pretty(&clean)
                .map_err(|e| WindowError::Window(format!("json export failed: {e}")))?;
            std::fs::write(path, json.as_bytes())?;
            json.len()
        }
        other => {
            return Err(WindowError::Window(format!(
                "unsupported export format '.{other}' (expected svg, pdf, typ, tif, tiff, html, png, json)"
            )));
        }
    };

    Ok(bytes_written)
}

/// Export `spec` in `format` to a non-clobbering path inside `dir`.
///
/// Returns `(path, bytes_written, status_toast)`.
pub(crate) fn export_spec_format(
    spec: &FigureSpec,
    format: ExportFormat,
    dir: &Path,
    default_dpi: f64,
) -> Result<(PathBuf, usize, String), WindowError> {
    let path = next_available_export_path(dir, format.default_stem(), format.extension());
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(format.default_stem())
        .to_string();
    let bytes = export_spec_to_path_bytes(spec, &path, default_dpi, format.dpi_override())?;
    let toast = match format.toast_detail() {
        Some(detail) => format!("Saved {file_name} ({}, {detail})", format_file_size(bytes)),
        None => format!("Saved {file_name} ({})", format_file_size(bytes)),
    };
    Ok((path, bytes, toast))
}

/// Export a clean archival `FigureSpec` JSON (interactive metadata stripped) into `dir`.
pub(crate) fn export_clean_json_to_dir(
    spec: &FigureSpec,
    dir: &Path,
) -> Result<(PathBuf, usize, String), WindowError> {
    let path = next_available_export_path(dir, "plotato_clean_spec", "json");
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("plotato_clean_spec.json")
        .to_string();
    let bytes = export_spec_to_path_bytes(spec, &path, 200.0, None)?;
    let toast = format!("Saved {file_name} ({})", format_file_size(bytes));
    Ok((path, bytes, toast))
}

#[cfg(test)]
mod tests {
    use super::*;
    use plotato_core::{ControlBinding, ControlSpec};

    fn sample_reactive_figure() -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Publication Export Parity");
        fig.size_in = Some((3.0, 2.0));
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0],
            vec![1.0, 2.2, 1.8, 3.1],
            Some("Signal"),
        )
        .unwrap();
        fig.axes_mut(0)
            .unwrap()
            .set_xlim(0.0, 3.0)
            .set_ylim(0.0, 4.0);
        fig.interactive_mut().controls.push(ControlSpec::Toggle {
            id: "grid".to_string(),
            label: "Show Grid".to_string(),
            value: true,
            bindings: vec![ControlBinding::GridVisibility { axes_ids: vec![0] }],
            host_callback: false,
        });
        fig
    }

    fn read_le_u16(bytes: &[u8], off: usize) -> u16 {
        u16::from_le_bytes([bytes[off], bytes[off + 1]])
    }

    fn read_le_u32(bytes: &[u8], off: usize) -> u32 {
        u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    }

    /// Inspect classic little-endian TIFF IFD tags for Compression, X/YResolution, ResolutionUnit.
    fn inspect_tiff_ifd(bytes: &[u8]) -> (u16, (u32, u32), (u32, u32), u16) {
        assert_eq!(&bytes[0..4], b"II*\0", "expected classic LE TIFF header");
        let ifd_off = read_le_u32(bytes, 4) as usize;
        let count = read_le_u16(bytes, ifd_off) as usize;
        let mut compression = 0u16;
        let mut xres = (0u32, 0u32);
        let mut yres = (0u32, 0u32);
        let mut res_unit = 0u16;
        for i in 0..count {
            let entry = ifd_off + 2 + i * 12;
            let tag = read_le_u16(bytes, entry);
            let val_or_off = read_le_u32(bytes, entry + 8);
            match tag {
                259 => compression = read_le_u16(bytes, entry + 8),
                282 => {
                    let o = val_or_off as usize;
                    xres = (read_le_u32(bytes, o), read_le_u32(bytes, o + 4));
                }
                283 => {
                    let o = val_or_off as usize;
                    yres = (read_le_u32(bytes, o), read_le_u32(bytes, o + 4));
                }
                296 => res_unit = read_le_u16(bytes, entry + 8),
                _ => {}
            }
        }
        (compression, xres, yres, res_unit)
    }

    #[test]
    fn publication_exports_match_without_interactive_and_verify_tiff_lzw_dpi_tags() {
        let reactive = sample_reactive_figure();
        let clean = reactive.without_interactive();
        assert!(reactive.interactive.is_some());
        assert!(clean.interactive.is_none());

        let tmp =
            std::env::temp_dir().join(format!("plotato_window_pub_export_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let reactive_dir = tmp.join("reactive");
        let clean_dir = tmp.join("clean");
        std::fs::create_dir_all(&reactive_dir).unwrap();
        std::fs::create_dir_all(&clean_dir).unwrap();

        for (fmt, expected_magic) in [
            (ExportFormat::Pdf, b"%PDF-" as &[u8]),
            (ExportFormat::Svg, b"<svg"),
            (ExportFormat::Typst, b"#set page("),
            (ExportFormat::Tiff300, b"II*\0"),
            (ExportFormat::Tiff600, b"II*\0"),
            (ExportFormat::Png, b"\x89PNG\r\n\x1a\n"),
        ] {
            let (p_re, n_re, toast) = export_spec_format(&reactive, fmt, &reactive_dir, 96.0)
                .unwrap_or_else(|e| panic!("reactive export {fmt:?} failed: {e}"));
            let (p_cl, n_cl, _) = export_spec_format(&clean, fmt, &clean_dir, 96.0)
                .unwrap_or_else(|e| panic!("clean export {fmt:?} failed: {e}"));
            let bytes_re = std::fs::read(&p_re).unwrap();
            let bytes_cl = std::fs::read(&p_cl).unwrap();
            assert_eq!(n_re, bytes_re.len());
            assert_eq!(n_cl, bytes_cl.len());
            assert!(
                bytes_re.starts_with(expected_magic),
                "{fmt:?} did not start with expected magic"
            );
            assert_eq!(
                bytes_re, bytes_cl,
                "{fmt:?} export must be byte-for-byte identical to without_interactive()"
            );

            if matches!(fmt, ExportFormat::Tiff300 | ExportFormat::Tiff600) {
                let expected_dpi = if fmt == ExportFormat::Tiff300 {
                    300
                } else {
                    600
                };
                let (comp, xres, yres, unit) = inspect_tiff_ifd(&bytes_re);
                assert_eq!(comp, 5, "TIFF must use lossless LZW (Compression=5)");
                assert_eq!(xres, (expected_dpi, 1), "exact XResolution DPI tag");
                assert_eq!(yres, (expected_dpi, 1), "exact YResolution DPI tag");
                assert_eq!(unit, 2, "ResolutionUnit=2 (inches)");
                assert!(toast.contains("LZW"));

                let decoded = plotato_geo::read_geotiff_bytes(&bytes_re, None)
                    .expect("exported LZW TIFF must decode cleanly");
                assert!(decoded.width > 0 && decoded.height > 0);
            }
        }

        // HTML export succeeds with doctype header
        let (html_path, _, _) =
            export_spec_format(&reactive, ExportFormat::Html, &reactive_dir, 96.0).unwrap();
        let html_bytes = std::fs::read(&html_path).unwrap();
        assert!(html_bytes.starts_with(b"<!doctype html>"));

        // Clean JSON export strips interactive metadata
        let (json_path, _, _) = export_clean_json_to_dir(&reactive, &reactive_dir).unwrap();
        let parsed = FigureSpec::from_json(&std::fs::read_to_string(&json_path).unwrap()).unwrap();
        assert!(parsed.interactive.is_none());

        let _ = std::fs::remove_dir_all(&tmp);
    }
}
