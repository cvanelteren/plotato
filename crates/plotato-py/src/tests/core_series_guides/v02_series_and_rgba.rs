use super::*;
use numpy::PyUntypedArrayMethods;
use plotato_core::{ColorNorm, PatchSpec, SeriesSpec};

pub(super) fn assert_v02_series_patches_and_rgba(
    py: Python<'_>,
    h: &mut FigureHandle,
    x: &Bound<'_, PyAny>,
    y: &Bound<'_, PyAny>,
    log_norm: &Bound<'_, PyAny>,
) {
    // New Series: HexBin, Stem, Pie, StreamPlot
    let (hvmin, hvmax) = h
        .add_hexbin(
            3,
            x,
            y,
            8,
            Some("Fire".into()),
            None,
            None,
            Some(log_norm),
            0.9,
            Some("Hex".into()),
            None,
        )
        .unwrap();
    assert!(hvmin <= hvmax);
    assert!(matches!(
        h.spec.axes[3].series.last().unwrap(),
        SeriesSpec::HexBin {
            norm: ColorNorm::Log,
            gridsize: 8,
            ..
        }
    ));

    h.add_stem(
        3,
        x,
        y,
        0.0,
        Some("#2b5b84"),
        None,
        Some(1.2),
        Some(4.0),
        1.0,
        Some("Stem".into()),
        None,
    )
    .unwrap();

    let pie_vals = PyList::new(py, [30.0_f64, 50.0, 20.0]).unwrap().into_any();
    h.add_pie(
        0,
        &pie_vals,
        Some(vec!["A".into(), "B".into(), "C".into()]),
        None,
        None,
        90.0,
        true,
        1.0,
        None,
    )
    .unwrap();

    let s_xy = PyList::new(py, [-1.0_f64, 1.0]).unwrap().into_any();
    let r0 = PyList::new(py, [1.0_f64, 0.5]).unwrap();
    let r1 = PyList::new(py, [0.5_f64, 1.0]).unwrap();
    let mat = PyList::new(py, [&r0, &r1]).unwrap().into_any();
    h.add_streamplot(
        3,
        &s_xy,
        &s_xy,
        &mat,
        &mat,
        1.0,
        None,
        Some("Viridis".into()),
        Some(1.0),
        4.0,
        1.0,
        Some("Flow".into()),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    // All 8 PatchSpec variants
    h.add_hline(
        3,
        5.0,
        0.0,
        1.0,
        Some("k"),
        Some(1.0),
        Some("--"),
        0.8,
        Some("HL".into()),
        None,
        None,
        None,
    )
    .unwrap();
    h.add_vline(
        3,
        1.0,
        0.0,
        1.0,
        Some("k"),
        Some(1.0),
        Some(":"),
        0.8,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    h.add_hspan(
        3,
        2.0,
        4.0,
        0.0,
        1.0,
        Some("#2b5b84"),
        0.2,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    h.add_vspan(
        3,
        0.5,
        1.5,
        0.0,
        1.0,
        Some("#c85a32"),
        0.2,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    h.add_rect(
        3,
        0.1,
        0.2,
        0.5,
        0.6,
        Some("#ffffff"),
        Some("k"),
        Some(0.6),
        0.8,
        None,
        None,
    )
    .unwrap();
    h.add_circle(
        3,
        1.0,
        1.0,
        0.4,
        Some("#2a7b76"),
        None,
        None,
        0.7,
        None,
        None,
    )
    .unwrap();
    let p0 = PyList::new(py, [0.0_f64, 0.0]).unwrap();
    let p1 = PyList::new(py, [1.0_f64, 0.0]).unwrap();
    let p2 = PyList::new(py, [0.5_f64, 1.0]).unwrap();
    let poly_pts = PyList::new(py, [&p0, &p1, &p2]).unwrap().into_any();
    h.add_polygon(
        3,
        &poly_pts,
        Some("#d4a03c"),
        None,
        None,
        0.6,
        None,
        None,
        false,
    )
    .unwrap();
    h.add_arrow(
        3,
        1.0,
        2.0,
        [0.5, 1.5],
        Some("Peak".into()),
        Some("k"),
        Some(1.0),
        6.0,
        4.0,
        Some(8.0),
        None,
        None,
        None,
        None,
        None,
        None,
        false,
        false,
        None,
    )
    .unwrap();
    assert_eq!(h.spec.axes[3].patches.len(), 8);
    assert!(matches!(h.spec.axes[3].patches[7], PatchSpec::Arrow { .. }));

    // Swappable backend PNG + zero-copy RGBA
    #[cfg(feature = "wgpu")]
    {
        let png_fast = h
            .to_png_with_backend(py, Some(80.0), Some("wgpu-fast"))
            .unwrap();
        assert!(!png_fast.as_bytes(py).is_empty());
        let png_qual = h
            .to_png_with_backend(py, Some(80.0), Some("wgpu-quality"))
            .unwrap();
        assert!(!png_qual.as_bytes(py).is_empty());
    }
    #[cfg(not(feature = "wgpu"))]
    {
        assert!(
            h.to_png_with_backend(py, Some(80.0), Some("wgpu-fast"))
                .is_err()
        );
        assert!(
            h.to_png_with_backend(py, Some(80.0), Some("wgpu-quality"))
                .is_err()
        );
    }
    for alias in ["cpu", "cpu-raster", "tiny-skia", "skia"] {
        let png_cpu = h.to_png_with_backend(py, Some(80.0), Some(alias)).unwrap();
        assert_eq!(&png_cpu.as_bytes(py)[..8], b"\x89PNG\r\n\x1a\n");
    }
    let rgba = h.to_rgba(py, Some(80.0), Some(true), None).unwrap();
    let shape = rgba.shape();
    assert_eq!(shape.len(), 3);
    assert!(shape[0] > 0 && shape[1] > 0 && shape[2] == 4);
    let rgba_cpu = h.to_rgba(py, Some(80.0), None, Some("cpu")).unwrap();
    assert_eq!(rgba_cpu.shape(), shape);
}
