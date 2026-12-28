#[allow(unused_imports)]
use crate::{FigureHandle, errors, figure, numpy_extract, parse};
#[allow(unused_imports)]
use numpy::{PyArray2, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
#[allow(unused_imports)]
use plotato_style::{
    ColorCycle, Colormap, CvdType, FontWeight, HYPSOMETRIC_COLORMAP_NAMES, JournalPreset,
    check_palette_cvd, perceptual_delta_e, simulate_cvd_hex, simulate_cvd_rgb,
    simulate_cvd_rgb_f64, simulate_cvd_rgba_buffer, wcag_contrast_ratio,
    wcag_contrast_ratio_rgba_f64,
};
#[allow(unused_imports)]
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
#[allow(unused_imports)]
use pyo3::types::{PyBytes, PyDict, PyList};

/// Return the shared zero-dependency JavaScript runtime defining ``window.__plotatoInitEmbed``.
///
/// Returns
/// -------
/// str
///     JavaScript snippet to emit once on pages embedding multiple figures with ``include_js=False``.
#[pyfunction]
pub fn embed_html_runtime_js() -> &'static str {
    plotato_wasm::embed_runtime_js()
}

pub(crate) fn extract_rgba_images(
    frames: Vec<PyReadonlyArray3<'_, u8>>,
) -> PyResult<Vec<plotato_render_wgpu::RgbaImage>> {
    if frames.is_empty() {
        return Err(PyValueError::new_err(
            "cannot encode animation with 0 frames",
        ));
    }
    let mut out = Vec::with_capacity(frames.len());
    for (idx, arr) in frames.into_iter().enumerate() {
        let shape = arr.shape();
        if shape.len() != 3 || (shape[2] != 4 && shape[2] != 3) {
            return Err(PyValueError::new_err(format!(
                "frame {idx} must have shape (H, W, 4) or (H, W, 3), got {:?}",
                shape
            )));
        }
        let h = shape[0] as u32;
        let w = shape[1] as u32;
        let channels = shape[2];
        let view = arr.as_array();
        let pixels = if channels == 4 {
            if let Some(slice) = view.as_slice() {
                slice.to_vec()
            } else {
                view.iter().copied().collect()
            }
        } else {
            let mut rgba = Vec::with_capacity((w as usize) * (h as usize) * 4);
            for y in 0..shape[0] {
                for x in 0..shape[1] {
                    rgba.push(view[[y, x, 0]]);
                    rgba.push(view[[y, x, 1]]);
                    rgba.push(view[[y, x, 2]]);
                    rgba.push(255);
                }
            }
            rgba
        };
        out.push(plotato_render_wgpu::RgbaImage {
            width: w,
            height: h,
            pixels,
        });
    }
    Ok(out)
}

/// Render a sequence of ``FigureHandle`` frames and encode them as animated PNG (APNG) bytes.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
///
/// Returns
/// -------
/// bytes
///     Encoded APNG bytes.
#[pyfunction]
#[pyo3(signature = (handles, dpi = 144.0, fps = 30.0, loops = 0, backend = "cpu"))]
pub(crate) fn encode_animation_apng<'py>(
    py: Python<'py>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let backend_owned = backend.to_string();
    let bytes = py
        .detach(move || {
            let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
            plotato::encode_apng(&frames, fps, loops)
        })
        .map_err(|e| errors::map_plotato_err(py, e))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Render a sequence of ``FigureHandle`` frames and encode them as animated GIF89a bytes.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
///
/// Returns
/// -------
/// bytes
///     Encoded GIF89a bytes.
#[pyfunction]
#[pyo3(signature = (handles, dpi = 144.0, fps = 30.0, loops = 0, backend = "cpu"))]
pub(crate) fn encode_animation_gif<'py>(
    py: Python<'py>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let backend_owned = backend.to_string();
    let bytes = py
        .detach(move || {
            let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
            plotato::encode_gif(&frames, fps, loops)
        })
        .map_err(|e| errors::map_plotato_err(py, e))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Render ``FigureHandle`` frames natively in Rust and save directly to APNG, GIF, MP4, or WebM.
///
/// Parameters
/// ----------
/// handles : list of FigureHandle
///     Ordered figure frames to render.
/// path : str
///     Output file path whose extension selects the format.
/// dpi : float, default 144.0
///     Rasterization resolution in dots per inch.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count for APNG/GIF (``0`` = infinite loop).
/// backend : str, default 'cpu'
///     Raster backend (``'cpu'``, ``'wgpu-fast'``, or ``'wgpu-quality'``).
/// ffmpeg_bin : str, optional
///     Custom ``ffmpeg`` executable path for video output.
/// codec, bitrate : str, optional
///     Optional video codec and bitrate flags forwarded to ``ffmpeg``.
/// extra_args : list of str, optional
///     Additional CLI flags passed to ``ffmpeg``.
#[pyfunction]
#[pyo3(signature = (
    handles,
    path,
    dpi = 144.0,
    fps = 30.0,
    loops = 0,
    backend = "cpu",
    ffmpeg_bin = None,
    codec = None,
    bitrate = None,
    extra_args = None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_animation_native(
    py: Python<'_>,
    handles: Vec<PyRef<'_, FigureHandle>>,
    path: &str,
    dpi: f64,
    fps: f64,
    loops: u32,
    backend: &str,
    ffmpeg_bin: Option<String>,
    codec: Option<String>,
    bitrate: Option<String>,
    extra_args: Option<Vec<String>>,
) -> PyResult<()> {
    let specs: Vec<plotato_core::FigureSpec> = handles.iter().map(|h| h.spec.clone()).collect();
    let path_owned = std::path::PathBuf::from(path);
    let backend_owned = backend.to_string();
    let extra = extra_args.unwrap_or_default();
    py.detach(move || {
        let format = plotato::AnimationFormat::from_path(&path_owned)?;
        if let Some(parent) = path_owned.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        match format {
            plotato::AnimationFormat::Apng if ffmpeg_bin.is_none() && codec.is_none() => {
                let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
                let bytes = plotato::encode_apng(&frames, fps, loops)?;
                std::fs::write(&path_owned, bytes)?;
                Ok(())
            }
            plotato::AnimationFormat::Gif if ffmpeg_bin.is_none() && codec.is_none() => {
                let frames = plotato::render_animation_frames(&specs, dpi, &backend_owned)?;
                let bytes = plotato::encode_gif(&frames, fps, loops)?;
                std::fs::write(&path_owned, bytes)?;
                Ok(())
            }
            _ => {
                let bin = ffmpeg_bin.as_deref().unwrap_or("ffmpeg");
                plotato::export_animation_ffmpeg_with_bin(
                    &specs,
                    &path_owned,
                    format,
                    fps,
                    dpi,
                    &backend_owned,
                    bin,
                    codec.as_deref(),
                    bitrate.as_deref(),
                    &extra,
                )
            }
        }
    })
    .map_err(|e| errors::map_plotato_err(py, e))
}

/// Encode pre-rendered uint8 RGB/RGBA NumPy arrays directly into animated PNG (APNG) bytes.
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
///
/// Returns
/// -------
/// bytes
///     Encoded APNG bytes.
#[pyfunction]
#[pyo3(signature = (frames, fps = 30.0, loops = 0))]
pub(crate) fn encode_rgba_apng<'py>(
    py: Python<'py>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    fps: f64,
    loops: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let imgs = extract_rgba_images(frames)?;
    let bytes = py
        .detach(move || plotato::encode_apng(&imgs, fps, loops))
        .map_err(|e| errors::map_plotato_err(py, e))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Encode pre-rendered uint8 RGB/RGBA NumPy arrays directly into animated GIF89a bytes.
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// fps : float, default 30.0
///     Target playback frame rate.
/// loops : int, default 0
///     Total loop count (``0`` = infinite loop).
///
/// Returns
/// -------
/// bytes
///     Encoded GIF89a bytes.
#[pyfunction]
#[pyo3(signature = (frames, fps = 30.0, loops = 0))]
pub(crate) fn encode_rgba_gif<'py>(
    py: Python<'py>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    fps: f64,
    loops: u32,
) -> PyResult<Bound<'py, PyBytes>> {
    let imgs = extract_rgba_images(frames)?;
    let bytes = py
        .detach(move || plotato::encode_gif(&imgs, fps, loops))
        .map_err(|e| errors::map_plotato_err(py, e))?;
    Ok(PyBytes::new(py, &bytes))
}

/// Stream pre-rendered uint8 RGB/RGBA NumPy arrays directly into ``ffmpeg`` (zero temporary files).
///
/// Parameters
/// ----------
/// frames : list of numpy.ndarray
///     Identically sized uint8 arrays of shape ``(H, W, 3)`` or ``(H, W, 4)``.
/// path : str
///     Output video file path (e.g. ``.mp4`` or ``.webm``).
/// fps : float, default 30.0
///     Target video frame rate.
/// ffmpeg_bin : str, optional
///     Custom ``ffmpeg`` binary path.
/// codec, bitrate : str, optional
///     Optional video codec and bitrate flags.
/// extra_args : list of str, optional
///     Additional CLI arguments passed to ``ffmpeg``.
#[pyfunction]
#[pyo3(signature = (
    frames,
    path,
    fps = 30.0,
    ffmpeg_bin = None,
    codec = None,
    bitrate = None,
    extra_args = None
))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn save_rgba_ffmpeg(
    py: Python<'_>,
    frames: Vec<PyReadonlyArray3<'_, u8>>,
    path: &str,
    fps: f64,
    ffmpeg_bin: Option<String>,
    codec: Option<String>,
    bitrate: Option<String>,
    extra_args: Option<Vec<String>>,
) -> PyResult<()> {
    let imgs = extract_rgba_images(frames)?;
    let path_owned = std::path::PathBuf::from(path);
    let extra = extra_args.unwrap_or_default();
    py.detach(move || {
        let format = plotato::AnimationFormat::from_path(&path_owned)
            .unwrap_or(plotato::AnimationFormat::Mp4);
        let bin = ffmpeg_bin.as_deref().unwrap_or("ffmpeg");
        plotato::export_rgba_frames_ffmpeg_with_bin(
            &imgs,
            &path_owned,
            format,
            fps,
            bin,
            codec.as_deref(),
            bitrate.as_deref(),
            &extra,
        )
    })
    .map_err(|e| errors::map_plotato_err(py, e))
}
