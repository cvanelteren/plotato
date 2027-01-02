use super::*;

#[test]
fn parse_locator_and_formatter_specs_and_wire_into_axes_and_colorbar() {
    use crate::parse::{parse_formatter_spec, parse_locator_spec};
    use plotato_core::{FormatterSpec, GuideSpec, LocatorSpec};

    Python::initialize();
    Python::attach(|py| {
        // Locator strings
        assert_eq!(
            parse_locator_spec(&"auto".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Auto
        );
        assert_eq!(
            parse_locator_spec(&"null".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Null
        );
        assert_eq!(
            parse_locator_spec(&"none".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Null
        );
        assert_eq!(
            parse_locator_spec(&"log".into_pyobject(py).unwrap().into_any()).unwrap(),
            LocatorSpec::Log { base: 10.0 }
        );

        // Locator dicts
        let d_maxn = PyDict::new(py);
        d_maxn.set_item("kind", "maxn").unwrap();
        d_maxn.set_item("nbins", 7_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_maxn.into_any()).unwrap(),
            LocatorSpec::MaxN { nbins: 7 }
        );

        let d_mult = PyDict::new(py);
        d_mult.set_item("kind", "multiple").unwrap();
        d_mult.set_item("base", 2.5_f64).unwrap();
        d_mult.set_item("offset", 0.5_f64).unwrap();
        assert_eq!(
            parse_locator_spec(&d_mult.into_any()).unwrap(),
            LocatorSpec::Multiple {
                base: 2.5,
                offset: 0.5
            }
        );

        let d_lin = PyDict::new(py);
        d_lin.set_item("kind", "linear").unwrap();
        d_lin.set_item("numticks", 5_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_lin.into_any()).unwrap(),
            LocatorSpec::Linear { numticks: 5 }
        );

        let d_fix = PyDict::new(py);
        d_fix.set_item("kind", "fixed").unwrap();
        d_fix.set_item("values", [0.0_f64, 1.5, 3.0]).unwrap();
        assert_eq!(
            parse_locator_spec(&d_fix.into_any()).unwrap(),
            LocatorSpec::Fixed(vec![0.0, 1.5, 3.0])
        );

        let d_disc = PyDict::new(py);
        d_disc.set_item("kind", "discrete").unwrap();
        d_disc.set_item("values", [1.0_f64, 2.0, 4.0, 8.0]).unwrap();
        d_disc.set_item("nbins", 3_usize).unwrap();
        assert_eq!(
            parse_locator_spec(&d_disc.into_any()).unwrap(),
            LocatorSpec::Discrete {
                values: vec![1.0, 2.0, 4.0, 8.0],
                nbins: Some(3)
            }
        );

        let d_log = PyDict::new(py);
        d_log.set_item("kind", "log").unwrap();
        d_log.set_item("base", 2.0_f64).unwrap();
        assert_eq!(
            parse_locator_spec(&d_log.into_any()).unwrap(),
            LocatorSpec::Log { base: 2.0 }
        );

        // Formatter strings
        assert_eq!(
            parse_formatter_spec(&"auto".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Auto {
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"null".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Null
        );
        assert_eq!(
            parse_formatter_spec(&"none".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Null
        );
        assert_eq!(
            parse_formatter_spec(&"simple".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Simple {
                precision: None,
                zerotrim: true,
                prefix: String::new(),
                suffix: String::new()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"sci".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Sci { precision: 1 }
        );
        assert_eq!(
            parse_formatter_spec(&"sigfig".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::SigFig {
                sigfig: 3,
                base: 1.0,
                zerotrim: true
            }
        );
        assert_eq!(
            parse_formatter_spec(&"percent".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Percent {
                xmax: 100.0,
                decimals: None,
                symbol: "%".into()
            }
        );
        assert_eq!(
            parse_formatter_spec(&"deg".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: None
            }
        );
        assert_eq!(
            parse_formatter_spec(&"lon".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: Some(true)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"lat".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: false,
                is_lon: Some(false)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dms".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: None
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dmslon".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: Some(true)
            }
        );
        assert_eq!(
            parse_formatter_spec(&"dmslat".into_pyobject(py).unwrap().into_any()).unwrap(),
            FormatterSpec::Degree {
                dms: true,
                is_lon: Some(false)
            }
        );

        // Formatter dicts
        let d_pct = PyDict::new(py);
        d_pct.set_item("kind", "percent").unwrap();
        d_pct.set_item("xmax", 1.0_f64).unwrap();
        d_pct.set_item("decimals", 1_usize).unwrap();
        d_pct.set_item("symbol", "%").unwrap();
        assert_eq!(
            parse_formatter_spec(&d_pct.into_any()).unwrap(),
            FormatterSpec::Percent {
                xmax: 1.0,
                decimals: Some(1),
                symbol: "%".into()
            }
        );

        let d_frac = PyDict::new(py);
        d_frac.set_item("kind", "frac").unwrap();
        d_frac.set_item("symbol", "pi").unwrap();
        d_frac.set_item("number", std::f64::consts::PI).unwrap();
        assert_eq!(
            parse_formatter_spec(&d_frac.into_any()).unwrap(),
            FormatterSpec::Frac {
                symbol: "pi".into(),
                number: std::f64::consts::PI
            }
        );

        let d_fixed_fmt = PyDict::new(py);
        d_fixed_fmt.set_item("kind", "fixed").unwrap();
        d_fixed_fmt.set_item("labels", ["lo", "mid", "hi"]).unwrap();
        assert_eq!(
            parse_formatter_spec(&d_fixed_fmt.into_any()).unwrap(),
            FormatterSpec::Fixed(vec!["lo".into(), "mid".into(), "hi".into()])
        );

        // Objects with .to_plotato_spec()
        let ns = PyDict::new(py);
        py.run(
            c"
class CustomLoc:
    def to_plotato_spec(self):
        return {'kind': 'multiple', 'base': 5.0, 'offset': 1.0}

class CustomFmt:
    def to_plotato_spec(self):
        return {'kind': 'sci', 'precision': 2}

loc_obj = CustomLoc()
fmt_obj = CustomFmt()
",
            None,
            Some(&ns),
        )
        .unwrap();
        let loc_obj = ns.get_item("loc_obj").unwrap().unwrap();
        let fmt_obj = ns.get_item("fmt_obj").unwrap().unwrap();
        assert_eq!(
            parse_locator_spec(&loc_obj).unwrap(),
            LocatorSpec::Multiple {
                base: 5.0,
                offset: 1.0
            }
        );
        assert_eq!(
            parse_formatter_spec(&fmt_obj).unwrap(),
            FormatterSpec::Sci { precision: 2 }
        );

        // Wire through format_axes and add_colorbar
        let mut h = FigureHandle::subplots(
            1, 1, None, None, None, None, None, None, true, true, None, 120.0, None, None, None,
            None, None, None,
        )
        .unwrap();
        let yloc = "log".into_pyobject(py).unwrap().into_any();
        let yfmt = "dmslat".into_pyobject(py).unwrap().into_any();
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
            Some(&loc_obj),
            Some(&yloc),
            Some(&fmt_obj),
            Some(&yfmt),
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
        )
        .unwrap();
        assert_eq!(
            h.spec.axes[0].config.x_locator,
            Some(LocatorSpec::Multiple {
                base: 5.0,
                offset: 1.0
            })
        );
        assert_eq!(
            h.spec.axes[0].config.y_locator,
            Some(LocatorSpec::Log { base: 10.0 })
        );
        assert_eq!(
            h.spec.axes[0].config.x_formatter,
            Some(FormatterSpec::Sci { precision: 2 })
        );
        assert_eq!(
            h.spec.axes[0].config.y_formatter,
            Some(FormatterSpec::Degree {
                dms: true,
                is_lon: Some(false)
            })
        );

        h.add_colorbar(
            "axes",
            Some(0),
            None,
            None,
            None,
            None,
            "right",
            Some("Viridis".into()),
            0.0,
            100.0,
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
            Some(&loc_obj),
            Some(&fmt_obj),
            Some("top"),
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
        assert!(matches!(
            h.spec.guides.last().unwrap(),
            GuideSpec::Colorbar {
                locator: Some(LocatorSpec::Multiple { base, offset }),
                formatter: Some(FormatterSpec::Sci { precision: 2 }),
                align: plotato_core::GuideAlign::Start,
                ..
            } if (*base - 5.0).abs() < 1e-12 && (*offset - 1.0).abs() < 1e-12
        ));
    });
}

#[test]
fn parse_rejects_cyclic_color_norm_and_legend_entry() {
    use crate::parse::{parse_color_norm, parse_legend_entries};
    use plotato_style::ColorCycle;
    use pyo3::types::PyDict;

    Python::initialize();
    Python::attach(|py| {
        // Cyclic discrete color_norm dict
        let norm_dict = PyDict::new(py);
        norm_dict.set_item("kind", "discrete").unwrap();
        norm_dict
            .set_item("boundaries", vec![0.0_f64, 1.0])
            .unwrap();
        norm_dict.set_item("inner", &norm_dict).unwrap();
        let err = parse_color_norm(norm_dict.as_any()).unwrap_err();
        assert!(
            err.to_string().contains("maximum depth"),
            "unexpected error: {err}"
        );

        // Cyclic tuple legend entry dict
        let entry_dict = PyDict::new(py);
        entry_dict.set_item("label", "Cycle").unwrap();
        entry_dict.set_item("kind", "tuple").unwrap();
        let swatches = PyList::new(py, [&entry_dict]).unwrap();
        entry_dict.set_item("swatches", swatches).unwrap();
        let entries = PyList::new(py, [&entry_dict]).unwrap();
        let cycle = ColorCycle::by_name("default").unwrap();
        let err = parse_legend_entries(entries.as_any(), &cycle, 1.5).unwrap_err();
        assert!(
            err.to_string().contains("maximum depth"),
            "unexpected error: {err}"
        );
    });
}
