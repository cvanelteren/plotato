use crate::FigureSpec;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Rendering backend selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum BackendKind {
    #[default]
    Auto,
    WgpuFast,
    WgpuQuality,
    Cpu,
    Svg,
    Pdf,
    Html,
    Typst,
}

impl BackendKind {
    /// Parse a user-facing backend specification string (case-insensitive).
    pub fn from_str_spec(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "gpu" | "wgpu" | "wgpu-fast" | "wgpu_fast" | "fast" => Some(Self::WgpuFast),
            "wgpu-quality" | "wgpu_quality" | "quality" => Some(Self::WgpuQuality),
            "cpu" | "cpu-raster" | "cpu_raster" | "tiny-skia" | "tiny_skia" | "skia" | "resvg" => {
                Some(Self::Cpu)
            }
            "svg" => Some(Self::Svg),
            "pdf" => Some(Self::Pdf),
            "html" => Some(Self::Html),
            "typst" | "typ" | "latex" => Some(Self::Typst),
            _ => None,
        }
    }
}

impl FromStr for BackendKind {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_str_spec(s).ok_or_else(|| format!("unknown backend kind: '{s}'"))
    }
}

/// Quality and performance options passed to a [`RenderBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RenderOptions {
    pub dpi: f64,
    pub msaa: bool,
    pub decimate_lines: bool,
    pub instanced_markers: bool,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self::fast(150.0)
    }
}

impl RenderOptions {
    /// Fast interactive/raster preset (1x analytical SDF anti-aliasing, decimation & instancing enabled).
    pub fn fast(dpi: f64) -> Self {
        Self {
            dpi,
            msaa: false,
            decimate_lines: true,
            instanced_markers: true,
        }
    }

    /// High-quality preset (4x MSAA enabled).
    pub fn quality(dpi: f64) -> Self {
        Self {
            dpi,
            msaa: true,
            decimate_lines: true,
            instanced_markers: true,
        }
    }
}

/// Output produced by a [`RenderBackend`].
#[derive(Debug, Clone, PartialEq)]
pub enum RenderOutput {
    Svg(String),
    Pdf(Vec<u8>),
    Png(Vec<u8>),
    Rgba {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    Html(String),
    Typst(String),
}

/// Pluggable figure rendering backend contract.
pub trait RenderBackend: Send + Sync {
    fn kind(&self) -> BackendKind;
    fn name(&self) -> &'static str;
    fn render(&self, spec: &FigureSpec, options: &RenderOptions) -> Result<RenderOutput, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backend_kind_from_str_spec() {
        assert_eq!(BackendKind::from_str_spec("auto"), Some(BackendKind::Auto));
        assert_eq!(BackendKind::from_str_spec("AUTO"), Some(BackendKind::Auto));
        assert_eq!(
            BackendKind::from_str_spec("gpu"),
            Some(BackendKind::WgpuFast)
        );
        assert_eq!(
            BackendKind::from_str_spec("wgpu"),
            Some(BackendKind::WgpuFast)
        );
        assert_eq!(
            BackendKind::from_str_spec("wgpu-fast"),
            Some(BackendKind::WgpuFast)
        );
        assert_eq!(
            BackendKind::from_str_spec("fast"),
            Some(BackendKind::WgpuFast)
        );
        assert_eq!(
            BackendKind::from_str_spec("wgpu-quality"),
            Some(BackendKind::WgpuQuality)
        );
        assert_eq!(
            BackendKind::from_str_spec("quality"),
            Some(BackendKind::WgpuQuality)
        );
        assert_eq!(BackendKind::from_str_spec("cpu"), Some(BackendKind::Cpu));
        assert_eq!(BackendKind::from_str_spec("CPU"), Some(BackendKind::Cpu));
        assert_eq!(
            BackendKind::from_str_spec("cpu-raster"),
            Some(BackendKind::Cpu)
        );
        assert_eq!(
            BackendKind::from_str_spec("cpu_raster"),
            Some(BackendKind::Cpu)
        );
        assert_eq!(
            BackendKind::from_str_spec("tiny-skia"),
            Some(BackendKind::Cpu)
        );
        assert_eq!(BackendKind::from_str_spec("skia"), Some(BackendKind::Cpu));
        assert_eq!(BackendKind::from_str_spec("resvg"), Some(BackendKind::Cpu));
        assert_eq!(BackendKind::from_str_spec("svg"), Some(BackendKind::Svg));
        assert_eq!(BackendKind::from_str_spec("pdf"), Some(BackendKind::Pdf));
        assert_eq!(BackendKind::from_str_spec("html"), Some(BackendKind::Html));
        assert_eq!(BackendKind::from_str_spec("unknown"), None);
    }

    #[test]
    fn render_options_presets() {
        let fast = RenderOptions::fast(150.0);
        assert_eq!(fast.dpi, 150.0);
        assert!(!fast.msaa);
        assert!(fast.decimate_lines);
        assert!(fast.instanced_markers);

        let qual = RenderOptions::quality(300.0);
        assert_eq!(qual.dpi, 300.0);
        assert!(qual.msaa);
        assert!(qual.decimate_lines);
        assert!(qual.instanced_markers);
    }
}
