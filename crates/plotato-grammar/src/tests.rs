use std::ffi::{CString, c_void};

use plotato_core::{GuideSpec, GuideTarget, PatchSpec, SeriesSpec, ShareMode};
use plotato_export_pdf::render_pdf;
use plotato_export_svg::render_svg;
use plotato_render_wgpu::render_png_cpu;

use crate::arrow_c::{ArrowArray, ArrowArrayStream, ArrowSchema};
use crate::{
    Aes, AxisScaleSpec, ColorScaleSpec, Column, FacetScales, GrammarBuilder, GrammarError,
    GrammarSpec, Position, SmoothMethod, Table, compile_grammar_json,
};

fn sample_experiment_table() -> Table {
    let mut x = Vec::new();
    let mut y = Vec::new();
    let mut ymin = Vec::new();
    let mut ymax = Vec::new();
    let mut group = Vec::new();
    let mut panel = Vec::new();
    let mut row_var = Vec::new();
    let mut score = Vec::new();
    let mut weight = Vec::new();
    let mut labels = Vec::new();

    for (ri, rname) in ["Low", "High"].iter().enumerate() {
        for (ci, cname) in ["Alpha", "Beta", "Gamma"].iter().enumerate() {
            for (gi, gname) in ["Control", "Treated"].iter().enumerate() {
                for step in 0..8 {
                    let xv = step as f64 + 1.0;
                    let slope = 0.6 + 0.35 * gi as f64 + 0.15 * ci as f64;
                    let base = 1.0 + 1.5 * ri as f64 + slope * xv;
                    let jitter = ((step * 7 + ci * 3 + gi * 5) % 5) as f64 * 0.12 - 0.24;
                    let yv = base + jitter;
                    x.push(xv);
                    y.push(yv);
                    ymin.push(yv - 0.45);
                    ymax.push(yv + 0.45);
                    group.push((*gname).to_string());
                    panel.push((*cname).to_string());
                    row_var.push((*rname).to_string());
                    score.push(xv * 10.0 + (ci as f64) * 5.0);
                    weight.push(1.0 + (step % 4) as f64);
                    labels.push(if step == 7 {
                        format!("{cname}-{gname}")
                    } else {
                        String::new()
                    });
                }
            }
        }
    }

    Table::new()
        .with_f64("x", x)
        .unwrap()
        .with_f64("y", y)
        .unwrap()
        .with_f64("ymin", ymin)
        .unwrap()
        .with_f64("ymax", ymax)
        .unwrap()
        .with_str("treatment", group)
        .unwrap()
        .with_str("cohort", panel)
        .unwrap()
        .with_str("dose", row_var)
        .unwrap()
        .with_f64("score", score)
        .unwrap()
        .with_f64("weight", weight)
        .unwrap()
        .with_str("tag", labels)
        .unwrap()
}

#[test]
fn table_rejects_mismatched_column_lengths() {
    let err = Table::new()
        .with_f64("x", vec![1.0, 2.0, 3.0])
        .unwrap()
        .with_f64("y", vec![1.0, 2.0])
        .unwrap_err();
    assert!(matches!(err, GrammarError::ColumnLengthMismatch { .. }));
}

#[test]
fn facet_grid_point_and_smooth_renders_svg_pdf_png() {
    let table = sample_experiment_table();
    let spec = GrammarBuilder::new(table)
        .aes(Aes::new().x("x").y("y").color("treatment").size("weight"))
        .geom_point()
        .geom_smooth(SmoothMethod::Ols, true)
        .geom_hline(5.0)
        .facet_grid(Some("dose"), Some("cohort"), true, true)
        .title("Dose-Cohort Response Grid")
        .xlabel("Time ($t$)")
        .ylabel("Response ($y$)")
        .abc("(a)")
        .build_spec()
        .expect("compile facet_grid");

    assert_eq!(spec.grid.nrows, 2);
    assert_eq!(spec.grid.ncols, 3);
    assert_eq!(spec.axes.len(), 6);
    assert_eq!(spec.grid.share_x, ShareMode::All);
    assert_eq!(spec.grid.share_y, ShareMode::All);
    assert_eq!(spec.grid.top_labels.len(), 3);
    assert_eq!(spec.grid.right_labels.len(), 2);
    // Unified figure-level legend
    assert_eq!(spec.guides.len(), 1);
    match &spec.guides[0] {
        GuideSpec::Legend {
            target,
            entries,
            title,
            ..
        } => {
            assert_eq!(*target, GuideTarget::Figure);
            assert_eq!(entries.len(), 2);
            assert_eq!(title.as_deref(), Some("treatment"));
        }
        other => panic!("expected figure legend, got {other:?}"),
    }

    let svg = render_svg(&spec).expect("svg");
    assert!(svg.starts_with("<svg"));
    assert!(svg.contains("Dose-Cohort Response Grid"));
    assert!(svg.contains("Control"));
    assert!(svg.contains("Treated"));

    let pdf = render_pdf(&spec).expect("pdf");
    assert!(pdf.starts_with(b"%PDF-"));

    let png = render_png_cpu(&spec, 96.0).expect("png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn facet_wrap_handles_sparse_trailing_cells_and_free_scales() {
    let table = Table::new()
        .with_f64("x", vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 1.0, 2.0, 3.0])
        .unwrap()
        .with_f64("y", vec![1.0, 4.0, 9.0, 2.0, 4.0, 6.0, 5.0, 3.0, 1.0])
        .unwrap()
        .with_str("grp", vec!["A", "A", "A", "B", "B", "B", "C", "C", "C"])
        .unwrap();

    let spec = GrammarBuilder::new(table)
        .aes(Aes::new().x("x").y("y"))
        .geom_line()
        .geom_point()
        .facet_wrap("grp", Some(2), FacetScales::FreeX)
        .build_spec()
        .expect("compile facet_wrap");

    assert_eq!(spec.grid.nrows, 2);
    assert_eq!(spec.grid.ncols, 2);
    // Only 3 panels exist; trailing 4th cell is cleanly omitted.
    assert_eq!(spec.axes.len(), 3);
    assert_eq!(spec.grid.share_x, ShareMode::None);
    assert_eq!(spec.grid.share_y, ShareMode::All);

    let svg = render_svg(&spec).expect("svg");
    assert!(svg.contains("grp = A"));
    assert!(svg.contains("grp = B"));
    assert!(svg.contains("grp = C"));
}

#[test]
fn empty_facet_cells_render_cleanly_without_panic() {
    // Only (Low, Alpha) and (High, Beta) have data; (Low, Beta) and (High, Alpha) are empty!
    let table = Table::new()
        .with_f64("x", vec![1.0, 2.0, 3.0, 4.0])
        .unwrap()
        .with_f64("y", vec![2.0, 4.0, 1.0, 3.0])
        .unwrap()
        .with_str("r", vec!["Low", "Low", "High", "High"])
        .unwrap()
        .with_str("c", vec!["Alpha", "Alpha", "Beta", "Beta"])
        .unwrap();

    let spec = GrammarBuilder::new(table)
        .aes(Aes::new().x("x").y("y"))
        .geom_point()
        .geom_smooth(SmoothMethod::Loess { span: 0.7 }, true)
        .facet_grid(Some("r"), Some("c"), true, true)
        .build_spec()
        .expect("compile sparse facet grid");

    assert_eq!(spec.axes.len(), 4);
    assert!(!spec.axes[0].series.is_empty());
    assert!(spec.axes[1].series.is_empty());
    assert!(spec.axes[2].series.is_empty());
    assert!(!spec.axes[3].series.is_empty());

    let svg = render_svg(&spec).expect("render empty facet cells");
    assert!(svg.starts_with("<svg"));
}

#[test]
fn continuous_color_scale_produces_unified_figure_colorbar() {
    let table = sample_experiment_table();
    let spec = GrammarBuilder::new(table)
        .aes(Aes::new().x("x").y("y").color("score").shape("treatment"))
        .geom_point()
        .scale_color(ColorScaleSpec {
            palette: Some("Viridis".to_string()),
            discrete: Some(false),
            ..ColorScaleSpec::default()
        })
        .facet_wrap("cohort", Some(3), FacetScales::Fixed)
        .build_spec()
        .expect("compile continuous color");

    assert!(spec.guides.iter().any(|g| matches!(
        g,
        GuideSpec::Colorbar {
            target: GuideTarget::Figure,
            colormap,
            ..
        } if colormap == "Viridis"
    )));
    assert!(spec.guides.iter().any(|g| matches!(
        g,
        GuideSpec::Legend {
            target: GuideTarget::Figure,
            ..
        }
    )));

    let svg = render_svg(&spec).expect("svg");
    assert!(svg.contains("score"));
}

#[test]
fn all_geoms_compile_and_render_cleanly() {
    let table = sample_experiment_table();

    // Ribbon + Line + Area + VLine + HLine
    let spec_ribbon = GrammarBuilder::new(table.clone())
        .aes(
            Aes::new()
                .x("x")
                .y("y")
                .ymin("ymin")
                .ymax("ymax")
                .color("treatment"),
        )
        .geom_ribbon()
        .geom_line()
        .geom_vline(4.5)
        .geom_hline(3.0)
        .facet_wrap("cohort", Some(3), FacetScales::Fixed)
        .build_spec()
        .expect("ribbon + line");
    assert!(
        spec_ribbon.axes[0]
            .patches
            .iter()
            .any(|p| matches!(p, PatchSpec::VLine { .. }))
    );
    assert!(render_svg(&spec_ribbon).is_ok());

    // Stacked Area
    let spec_area = GrammarBuilder::new(table.clone())
        .aes(Aes::new().x("x").y("y").color("treatment"))
        .geom_area()
        .facet_wrap("dose", Some(2), FacetScales::Fixed)
        .build_spec()
        .expect("area");
    assert!(render_svg(&spec_area).is_ok());

    // Dodged & Stacked Bar
    let cat_table = Table::new()
        .with_str("cat", vec!["A", "A", "B", "B", "C", "C"])
        .unwrap()
        .with_f64("val", vec![3.0, 5.0, 4.0, 2.0, 6.0, 3.5])
        .unwrap()
        .with_str("hue", vec!["G1", "G2", "G1", "G2", "G1", "G2"])
        .unwrap();
    let spec_bar = GrammarBuilder::new(cat_table)
        .aes(Aes::new().x("cat").y("val").color("hue"))
        .geom_bar_position(Position::Dodge)
        .build_spec()
        .expect("bar dodge");
    assert!(
        spec_bar.axes[0]
            .series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Bar { .. }))
    );
    assert!(render_svg(&spec_bar).is_ok());

    // Histogram
    let spec_hist = GrammarBuilder::new(table.clone())
        .aes(Aes::new().x("y").color("treatment"))
        .geom_hist(10)
        .facet_wrap("dose", Some(2), FacetScales::Fixed)
        .build_spec()
        .expect("hist");
    assert!(
        spec_hist.axes[0]
            .series
            .iter()
            .any(|s| matches!(s, SeriesSpec::Histogram { .. }))
    );
    assert!(render_svg(&spec_hist).is_ok());

    // Grouped Boxplot
    let spec_box = GrammarBuilder::new(table.clone())
        .aes(Aes::new().x("cohort").y("y").color("treatment"))
        .geom_box()
        .facet_wrap("dose", Some(2), FacetScales::Fixed)
        .build_spec()
        .expect("box");
    assert!(render_svg(&spec_box).is_ok());

    // Grouped Violin
    let spec_violin = GrammarBuilder::new(table.clone())
        .aes(Aes::new().x("cohort").y("y").color("treatment"))
        .geom_violin()
        .facet_wrap("dose", Some(2), FacetScales::Fixed)
        .build_spec()
        .expect("violin");
    assert!(render_svg(&spec_violin).is_ok());

    // Rolling smooth + log y scale
    let spec_roll = GrammarBuilder::new(table)
        .aes(Aes::new().x("x").y("y").color("treatment"))
        .geom_point()
        .geom_smooth(SmoothMethod::Rolling { window: 3 }, true)
        .scale_y(AxisScaleSpec::Log { base: 10.0 })
        .theme("dark")
        .build_spec()
        .expect("rolling smooth");
    assert!(render_svg(&spec_roll).is_ok());
}

#[test]
fn json_spec_roundtrip_and_inline_data_compilation() {
    let json = r#"{
        "aes": {"x": "x", "y": "y", "hue": "grp"},
        "layers": [
            {"geom": "point", "size": 30.0},
            {"geom": "smooth", "method": {"kind": "ols"}, "se": true}
        ],
        "facet": {"kind": "wrap", "by": "panel", "ncol": 2, "scales": "fixed"},
        "labels": {"title": "JSON Grammar", "xlabel": "X", "ylabel": "Y"},
        "theme": {"name": "publication"},
        "data": {
            "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
            "y": [1.1, 2.0, 2.9, 4.2, 2.0, 3.1, 4.2, 5.0],
            "grp": ["A", "A", "B", "B", "A", "A", "B", "B"],
            "panel": ["P1", "P1", "P1", "P1", "P2", "P2", "P2", "P2"]
        }
    }"#;

    let parsed: GrammarSpec = serde_json::from_str(json).expect("deserialize GrammarSpec");
    assert_eq!(parsed.aes.color.as_deref(), Some("grp"));

    let fig = compile_grammar_json(json, None).expect("compile inline json");
    assert_eq!(fig.axes.len(), 2);
    assert_eq!(fig.suptitle.as_deref(), Some("JSON Grammar"));
    let svg = render_svg(&fig).expect("svg");
    assert!(svg.contains("JSON Grammar"));
}

#[test]
fn arrow_c_data_interface_imports_f64_i64_utf8_and_nulls() {
    // Construct an in-memory Arrow C Data Interface struct batch (+s) with:
    //   col 0: "x" (g = f64, with 1 null in validity bitmap)
    //   col 1: "k" (l = i64, no nulls)
    //   col 2: "label" (u = utf8, with 1 null)
    let fmt_struct = CString::new("+s").unwrap();
    let fmt_f64 = CString::new("g").unwrap();
    let fmt_i64 = CString::new("l").unwrap();
    let fmt_utf8 = CString::new("u").unwrap();

    let name_x = CString::new("x").unwrap();
    let name_k = CString::new("k").unwrap();
    let name_lbl = CString::new("label").unwrap();

    let mut s_x = ArrowSchema {
        format: fmt_f64.as_ptr(),
        name: name_x.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut s_k = ArrowSchema {
        format: fmt_i64.as_ptr(),
        name: name_k.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut s_lbl = ArrowSchema {
        format: fmt_utf8.as_ptr(),
        name: name_lbl.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut schema_children = [
        &mut s_x as *mut ArrowSchema,
        &mut s_k as *mut ArrowSchema,
        &mut s_lbl as *mut ArrowSchema,
    ];
    let root_schema = ArrowSchema {
        format: fmt_struct.as_ptr(),
        n_children: 3,
        children: schema_children.as_mut_ptr(),
        ..ArrowSchema::empty()
    };

    // Column 0: [1.5, null, 3.5] -> validity bitmap 0b101 = 5
    let x_valid: [u8; 1] = [0b0000_0101];
    let x_vals: [f64; 3] = [1.5, 0.0, 3.5];
    let mut x_bufs: [*const c_void; 2] = [x_valid.as_ptr().cast(), x_vals.as_ptr().cast()];
    let mut a_x = ArrowArray {
        length: 3,
        null_count: 1,
        n_buffers: 2,
        buffers: x_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    // Column 1: [10, 20, 30]
    let k_vals: [i64; 3] = [10, 20, 30];
    let mut k_bufs: [*const c_void; 2] = [std::ptr::null(), k_vals.as_ptr().cast()];
    let mut a_k = ArrowArray {
        length: 3,
        null_count: 0,
        n_buffers: 2,
        buffers: k_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    // Column 2: ["Alpha", "Beta", null] -> validity bitmap 0b011 = 3
    let lbl_valid: [u8; 1] = [0b0000_0011];
    let lbl_offsets: [i32; 4] = [0, 5, 9, 9];
    let lbl_bytes = b"AlphaBeta";
    let mut lbl_bufs: [*const c_void; 3] = [
        lbl_valid.as_ptr().cast(),
        lbl_offsets.as_ptr().cast(),
        lbl_bytes.as_ptr().cast(),
    ];
    let mut a_lbl = ArrowArray {
        length: 3,
        null_count: 1,
        n_buffers: 3,
        buffers: lbl_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    let mut array_children = [
        &mut a_x as *mut ArrowArray,
        &mut a_k as *mut ArrowArray,
        &mut a_lbl as *mut ArrowArray,
    ];
    let root_array = ArrowArray {
        length: 3,
        n_children: 3,
        children: array_children.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    let table = unsafe { Table::from_arrow_c_struct(&root_schema, &root_array) }
        .expect("import Arrow C struct");
    assert_eq!(table.nrows(), 3);
    assert_eq!(table.ncols(), 3);
    assert_eq!(table.column("x").unwrap().get_f64(0), Some(1.5));
    assert_eq!(table.column("x").unwrap().get_f64(1), None);
    assert_eq!(table.column("x").unwrap().get_f64(2), Some(3.5));
    assert_eq!(table.column("k").unwrap().get_f64(1), Some(20.0));
    assert_eq!(
        table.column("label").unwrap().get_category(0).as_deref(),
        Some("Alpha")
    );
    assert_eq!(
        table.column("label").unwrap().get_category(1).as_deref(),
        Some("Beta")
    );
    assert_eq!(table.column("label").unwrap().get_category(2), None);

    // Also validate null stream error path cleanly.
    let err = unsafe { Table::from_arrow_c_stream(std::ptr::null_mut::<ArrowArrayStream>()) }
        .unwrap_err();
    assert!(matches!(err, GrammarError::ArrowImport(_)));
    assert!(matches!(table.column("k").unwrap(), Column::Int64 { .. }));
}
