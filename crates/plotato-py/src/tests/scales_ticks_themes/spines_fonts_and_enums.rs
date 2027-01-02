use super::*;

#[test]
fn pyo3_wave5_spine_bounds_inbounds_and_font_registry() {
    Python::initialize();
    Python::attach(|_py| {
        let mut h = FigureHandle::from_spec(plotato_core::FigureSpec::subplots(1, 1));
        h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((1.0, 3.0)),
            Some((0.2, 0.8)),
            Some(true),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let cfg = &h.spec.axes[0].config;
        assert_eq!(cfg.xlim, None);
        assert_eq!(cfg.ylim, None);
        assert_eq!(cfg.x_bounds, Some((1.0, 3.0)));
        assert_eq!(cfg.y_bounds, Some((0.2, 0.8)));
        assert!(cfg.inbounds);

        // Non-finite x_spine_bounds rejected
        let err = h.format_axes(
            0,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some((f64::NAN, 1.0)),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
        assert!(err.is_err());

        // Font registry wrappers
        clear_registered_fonts();
        assert!(registered_font_paths().is_empty());
        assert!(register_font_file("/nonexistent/path/to/missing.ttf").is_err());
        assert!(register_font_dir("/nonexistent/path/to/missing_dir").is_err());
    });
}

#[test]
fn parse_unified_core_enum_aliases_in_pyo3() {
    Python::initialize();
    Python::attach(|py| {
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "log10").as_any()).unwrap(),
            ScaleKind::Log { base: 10.0 }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "log2").as_any()).unwrap(),
            ScaleKind::Log { base: 2.0 }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "ln").as_any()).unwrap(),
            ScaleKind::Log {
                base: std::f64::consts::E
            }
        );
        assert_eq!(
            parse::parse_scale_kind(PyString::new(py, "loge").as_any()).unwrap(),
            ScaleKind::Log {
                base: std::f64::consts::E
            }
        );
        assert_eq!(parse::parse_side("r").unwrap(), Side::Right);
        assert_eq!(
            parse::parse_legend_location("best").unwrap(),
            LegendLocation::UpperRight
        );
        assert_eq!(
            parse::parse_step_mode("default").unwrap(),
            plotato_core::StepMode::None
        );
        assert_eq!(
            parse::parse_interpolation("linear").unwrap(),
            plotato_core::Interpolation::Bilinear
        );
    });
}
