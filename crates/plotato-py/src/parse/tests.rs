use super::*;
use plotato_core::{FormatterSpec, LocatorSpec};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

#[test]
fn parse_datetime_locator_and_formatter_specs() {
    Python::initialize();
    Python::attach(|py| {
        // String forms
        let loc_s = parse_locator_spec(PyString::new(py, "datetime").as_any()).unwrap();
        assert_eq!(
            loc_s,
            LocatorSpec::DateTime {
                interval: None,
                count: None
            }
        );
        let loc_d = parse_locator_spec(PyString::new(py, "date").as_any()).unwrap();
        assert_eq!(
            loc_d,
            LocatorSpec::DateTime {
                interval: None,
                count: None
            }
        );

        // Dict form matching DateLocator.to_plotato_spec()
        let d_loc = PyDict::new(py);
        d_loc.set_item("kind", "datetime").unwrap();
        d_loc.set_item("interval", "month").unwrap();
        d_loc.set_item("count", 6usize).unwrap();
        let parsed_loc = parse_locator_spec(d_loc.as_any()).unwrap();
        assert_eq!(
            parsed_loc,
            LocatorSpec::DateTime {
                interval: Some("month".to_string()),
                count: Some(6),
            }
        );

        // Invalid count = 0 rejected
        let bad_loc = PyDict::new(py);
        bad_loc.set_item("kind", "datetime").unwrap();
        bad_loc.set_item("count", 0usize).unwrap();
        assert!(parse_locator_spec(bad_loc.as_any()).is_err());

        // Formatter string forms
        let fmt_s = parse_formatter_spec(PyString::new(py, "datetime").as_any()).unwrap();
        assert_eq!(
            fmt_s,
            FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: 0,
            }
        );
        let fmt_d = parse_formatter_spec(PyString::new(py, "date").as_any()).unwrap();
        assert_eq!(
            fmt_d,
            FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: 0,
            }
        );

        // Dict form matching DateFormatter.to_plotato_spec()
        let d_fmt = PyDict::new(py);
        d_fmt.set_item("kind", "datetime").unwrap();
        d_fmt.set_item("format", "%b %Y").unwrap();
        d_fmt.set_item("tz_offset_secs", 3600i32).unwrap();
        let parsed_fmt = parse_formatter_spec(d_fmt.as_any()).unwrap();
        assert_eq!(
            parsed_fmt,
            FormatterSpec::DateTime {
                format: Some("%b %Y".to_string()),
                tz_offset_secs: 3600,
            }
        );

        // Dict form matching ConciseDateFormatter.to_plotato_spec() (format=None)
        let d_concise = PyDict::new(py);
        d_concise.set_item("kind", "datetime").unwrap();
        d_concise.set_item("format", py.None()).unwrap();
        d_concise.set_item("tz_offset_secs", -18000i32).unwrap();
        let parsed_concise = parse_formatter_spec(d_concise.as_any()).unwrap();
        assert_eq!(
            parsed_concise,
            FormatterSpec::DateTime {
                format: None,
                tz_offset_secs: -18000,
            }
        );
    });
}
