use std::ffi::{CString, c_void};
use std::ptr;

use plotato_grammar::{
    Aes, ArrowArray, ArrowSchema, ColorScaleSpec, Column, FacetScales, FacetSpec, GeomSpec,
    GrammarBuilder, GrammarError, GrammarSpec, LayerSpec, Position, ScaleSpec, SmoothMethod, Table,
    compile_grammar,
};
use serde_json::json;

#[test]
fn arrow_c_covers_large_utf8_temporal_units_offsets_all_dict_index_widths_and_errors() {
    let fmt_s = CString::new("+s").unwrap();
    let fmt_big_u = CString::new("U").unwrap();
    let fmt_tsm = CString::new("tsm:UTC").unwrap();
    let fmt_tsu = CString::new("tsu:").unwrap();
    let fmt_tdm = CString::new("tdm").unwrap();
    let fmt_tts = CString::new("tts").unwrap();
    let fmt_ttm = CString::new("ttm").unwrap();
    let fmt_ttn = CString::new("ttn").unwrap();
    let fmt_ttu = CString::new("ttu").unwrap();
    let fmt_c8 = CString::new("c").unwrap();
    let fmt_u16 = CString::new("S").unwrap();
    let fmt_i32 = CString::new("i").unwrap();
    let fmt_u64 = CString::new("L").unwrap();
    let fmt_u = CString::new("u").unwrap();

    // LargeUtf8 with non-zero offset = 1 (reads rows 1, 2 -> "bb", "ccc").
    let big_offsets: [i64; 4] = [0, 1, 3, 6];
    let big_data = b"abbccc";
    let t_i64: [i64; 3] = [0, 1_000, 2_000];
    let t_i32: [i32; 3] = [0, 100, 200];

    let dict_offsets: [i32; 3] = [0, 1, 2];
    let dict_data = b"xy";
    let mut dict_bufs: [[*const c_void; 3]; 4] = [[
        ptr::null(),
        dict_offsets.as_ptr().cast(),
        dict_data.as_ptr().cast(),
    ]; 4];
    // Separate dictionary schema/array backing objects per dictionary column (no &mut aliasing).
    let mut dict_schemas: [ArrowSchema; 4] = std::array::from_fn(|_| ArrowSchema {
        format: fmt_u.as_ptr(),
        ..ArrowSchema::empty()
    });
    let mut dict_arrays: [ArrowArray; 4] = std::array::from_fn(|k| ArrowArray {
        length: 2,
        n_buffers: 3,
        buffers: dict_bufs[k].as_mut_ptr(),
        ..ArrowArray::empty()
    });

    let idx_c8: [i8; 3] = [0, 1, 0];
    let idx_u16: [u16; 3] = [0, 0, 1];
    let idx_i32: [i32; 3] = [0, 1, 1];
    let idx_u64: [u64; 3] = [0, 0, 1];

    let mut bufs: Vec<Vec<*const c_void>> = vec![
        vec![
            ptr::null(),
            big_offsets.as_ptr().cast(),
            big_data.as_ptr().cast(),
        ],
        vec![ptr::null(), t_i64.as_ptr().cast()],
        vec![ptr::null(), t_i64.as_ptr().cast()],
        vec![ptr::null(), t_i64.as_ptr().cast()],
        vec![ptr::null(), t_i32.as_ptr().cast()],
        vec![ptr::null(), t_i32.as_ptr().cast()],
        vec![ptr::null(), t_i64.as_ptr().cast()],
        vec![ptr::null(), t_i64.as_ptr().cast()],
        vec![ptr::null(), idx_c8.as_ptr().cast()],
        vec![ptr::null(), idx_u16.as_ptr().cast()],
        vec![ptr::null(), idx_i32.as_ptr().cast()],
        vec![ptr::null(), idx_u64.as_ptr().cast()],
    ];
    let fmts = [
        &fmt_big_u, &fmt_tsm, &fmt_tsu, &fmt_tdm, &fmt_tts, &fmt_ttm, &fmt_ttn, &fmt_ttu, &fmt_c8,
        &fmt_u16, &fmt_i32, &fmt_u64,
    ];
    let mut dict_s_ptrs: Vec<*mut ArrowSchema> = dict_schemas
        .iter_mut()
        .map(|s| s as *mut ArrowSchema)
        .collect();
    let mut dict_a_ptrs: Vec<*mut ArrowArray> = dict_arrays
        .iter_mut()
        .map(|a| a as *mut ArrowArray)
        .collect();
    let mut schemas: Vec<ArrowSchema> = fmts
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let mut s = ArrowSchema {
                format: f.as_ptr(),
                // Exercise null name fallback -> "col_{i}"
                name: ptr::null(),
                ..ArrowSchema::empty()
            };
            if i >= 8 {
                s.dictionary = dict_s_ptrs[i - 8];
            }
            s
        })
        .collect();
    let mut arrays: Vec<ArrowArray> = bufs
        .iter_mut()
        .enumerate()
        .map(|(i, b)| {
            let mut a = ArrowArray {
                length: 2,
                offset: 1,
                n_buffers: b.len() as i64,
                buffers: b.as_mut_ptr(),
                ..ArrowArray::empty()
            };
            if i >= 8 {
                a.dictionary = dict_a_ptrs[i - 8];
            }
            a
        })
        .collect();

    let mut s_ptrs: Vec<*mut ArrowSchema> = schemas.iter_mut().map(|s| s as *mut _).collect();
    let mut a_ptrs: Vec<*mut ArrowArray> = arrays.iter_mut().map(|a| a as *mut _).collect();
    let root_s = ArrowSchema {
        format: fmt_s.as_ptr(),
        n_children: s_ptrs.len() as i64,
        children: s_ptrs.as_mut_ptr(),
        ..ArrowSchema::empty()
    };
    let root_a = ArrowArray {
        length: 2,
        n_children: a_ptrs.len() as i64,
        children: a_ptrs.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    let tbl = unsafe { Table::from_arrow_c_struct(&root_s, &root_a) }.unwrap();
    assert_eq!(tbl.nrows(), 2);
    assert_eq!(
        tbl.column("col_0").unwrap().get_category(0).as_deref(),
        Some("bb")
    );
    assert_eq!(
        tbl.column("col_0").unwrap().get_category(1).as_deref(),
        Some("ccc")
    );
    // Verify exact decoded temporal unit values with offset=1 (rows 1 and 2 of t_i64/t_i32):
    let assert_close = |col: &str, row: usize, expected: f64| {
        let got = tbl.column(col).unwrap().get_f64(row).unwrap();
        assert!(
            (got - expected).abs() < 1e-12,
            "{col}[{row}]: expected {expected}, got {got}"
        );
    };
    assert_close("col_1", 0, 1.0); // tsm: 1_000 ms -> 1.0 s
    assert_close("col_1", 1, 2.0);
    assert_close("col_2", 0, 1e-3); // tsu: 1_000 us -> 1e-3 s
    assert_close("col_2", 1, 2e-3);
    assert_close("col_3", 0, 1.0); // tdm: 1_000 ms -> 1.0 s
    assert_close("col_3", 1, 2.0);
    assert_close("col_4", 0, 100.0); // tts: 100 s -> 100.0 s
    assert_close("col_4", 1, 200.0);
    assert_close("col_5", 0, 0.1); // ttm: 100 ms -> 0.1 s
    assert_close("col_5", 1, 0.2);
    assert_close("col_6", 0, 1e-6); // ttn: 1_000 ns -> 1e-6 s
    assert_close("col_6", 1, 2e-6);
    assert_close("col_7", 0, 1e-3); // ttu: 1_000 us -> 1e-3 s
    assert_close("col_7", 1, 2e-3);
    assert_eq!(
        tbl.column("col_8").unwrap().get_category(0).as_deref(),
        Some("y")
    );
    assert_eq!(
        tbl.column("col_11").unwrap().get_category(1).as_deref(),
        Some("y")
    );

    // Error paths: unsupported format, negative length, insufficient buffers, missing dict array.
    let run_single_err = |child_s: &mut ArrowSchema, child_a: &mut ArrowArray| {
        let mut bs_ptr = child_s as *mut ArrowSchema;
        let mut ba_ptr = child_a as *mut ArrowArray;
        let rs = ArrowSchema {
            format: fmt_s.as_ptr(),
            n_children: 1,
            children: &mut bs_ptr,
            ..ArrowSchema::empty()
        };
        let ra = ArrowArray {
            length: child_a.length.max(0),
            n_children: 1,
            children: &mut ba_ptr,
            ..ArrowArray::empty()
        };
        unsafe { Table::from_arrow_c_struct(&rs, &ra) }
    };

    // 1. Unsupported format
    let bad_fmt = CString::new("zz_unsupported").unwrap();
    let mut bad_child_s = ArrowSchema {
        format: bad_fmt.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut bad_child_a = ArrowArray::empty();
    assert!(matches!(
        run_single_err(&mut bad_child_s, &mut bad_child_a),
        Err(GrammarError::ArrowImport(_))
    ));
    // 2. Negative length
    let mut neg_s = ArrowSchema {
        format: fmt_tts.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut neg_a = ArrowArray {
        length: -1,
        ..ArrowArray::empty()
    };
    assert!(matches!(
        run_single_err(&mut neg_s, &mut neg_a),
        Err(GrammarError::ArrowImport(_))
    ));
    // 3. Insufficient buffers
    let mut insuff_s = ArrowSchema {
        format: fmt_tts.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut insuff_a = ArrowArray {
        length: 1,
        n_buffers: 1,
        buffers: ptr::null_mut(),
        ..ArrowArray::empty()
    };
    assert!(matches!(
        run_single_err(&mut insuff_s, &mut insuff_a),
        Err(GrammarError::ArrowImport(_))
    ));
    // 4. Missing dictionary array when dictionary schema is set
    let mut missing_dict_bufs: [*const c_void; 2] = [ptr::null(), idx_c8.as_ptr().cast()];
    let mut missing_dict_s = ArrowSchema {
        format: fmt_c8.as_ptr(),
        dictionary: dict_s_ptrs[0],
        ..ArrowSchema::empty()
    };
    let mut missing_dict_a = ArrowArray {
        length: 1,
        n_buffers: 2,
        buffers: missing_dict_bufs.as_mut_ptr(),
        dictionary: ptr::null_mut(),
        ..ArrowArray::empty()
    };
    assert!(matches!(
        run_single_err(&mut missing_dict_s, &mut missing_dict_a),
        Err(GrammarError::ArrowImport(ref m)) if m.contains("dictionary")
    ));
    let _ = (&mut dict_s_ptrs, &mut dict_a_ptrs);
}

#[test]
fn table_json_parsing_and_compiler_edge_geoms_and_errors() {
    // Table::from_json_value across float, int, bool, string, and mixed-null arrays + error cases.
    let val = json!({
        "x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0],
        "y": [10.0, 20.0, 15.0, 25.0, 12.0, 18.0, 22.0, 28.0],
        "cat": ["North", "North", "North", "North", "South", "South", "South", "South"],
        "flag": [true, false, true, false, true, false, true, false],
        "ints": [1, 2, null, 4, 5, 6, 7, 8],
        "floats_null": [1.5, null, 2.25, 3.0, 4.0, 5.0, 6.0, 7.0]
    });
    let tbl = Table::from_json_value(&val).unwrap();
    assert_eq!(tbl.nrows(), 8);
    assert_eq!(
        tbl.column("floats_null")
            .unwrap()
            .get_category(0)
            .as_deref(),
        Some("1.5")
    );
    assert_eq!(
        tbl.column("floats_null")
            .unwrap()
            .get_category(3)
            .as_deref(),
        Some("3")
    );
    assert_eq!(tbl.column("ints").unwrap().get_category(2), None);

    // Invalid JSON table shapes error cleanly.
    assert!(Table::from_json_value(&json!([1, 2, 3])).is_err());
    assert!(Table::from_json_value(&json!({"a": [1, 2], "b": [1]})).is_err());

    // Column::from_opt_str & is_empty.
    let opt_s = Column::from_opt_str([Some("a"), None, Some("b")]);
    assert!(!opt_s.is_empty());
    assert_eq!(opt_s.get_category(1), None);

    // Horizontal stacked bars, stacked area, density+cumulative histogram, Rolling smooth,
    // manual colors, FreeX/FreeY facets.
    let spec = GrammarSpec {
        aes: Aes::new().x("cat").y("y").color("flag"),
        layers: vec![
            LayerSpec {
                geom: GeomSpec::Bar {
                    width: Some(0.6),
                    position: Position::Stack,
                    horizontal: true,
                    alpha: Some(0.85),
                    color: None,
                    edgecolor: Some("#111827".to_string()),
                },
                aes: None,
                label: None,
            },
            LayerSpec {
                geom: GeomSpec::Area {
                    position: Position::Stack,
                    alpha: Some(0.5),
                    color: None,
                    outline: true,
                },
                aes: Some(Aes::new().x("x").y("y")),
                label: None,
            },
            LayerSpec {
                geom: GeomSpec::Hist {
                    bins: 4,
                    density: true,
                    cumulative: true,
                    alpha: Some(0.5),
                    color: None,
                    edgecolor: Some("#000000".to_string()),
                },
                aes: Some(Aes::new().x("y")),
                label: None,
            },
            LayerSpec {
                geom: GeomSpec::Smooth {
                    method: SmoothMethod::Rolling { window: 3 },
                    se: true,
                    linewidth: Some(1.5),
                    alpha: Some(0.9),
                    color: None,
                },
                aes: Some(Aes::new().x("x").y("y")),
                label: None,
            },
        ],
        facet: FacetSpec::Wrap {
            by: "cat".to_string(),
            ncol: Some(2),
            scales: FacetScales::FreeY,
            order: Some(vec!["South".to_string(), "North".to_string()]),
        },
        scales: ScaleSpec {
            color: Some(ColorScaleSpec {
                palette: None,
                colors: Some(vec!["#2563eb".to_string(), "#dc2626".to_string()]),
                order: None,
                limits: None,
                discrete: Some(true),
            }),
            ..ScaleSpec::default()
        },
        ..GrammarSpec::default()
    };
    let fig = compile_grammar(&tbl, &spec).unwrap();
    assert_eq!(fig.axes.len(), 2);

    // Missing column & missing aesthetic errors.
    let miss_col = GrammarBuilder::new(tbl.clone())
        .aes(Aes::new().x("does_not_exist").y("y"))
        .geom_point()
        .build_spec()
        .unwrap_err();
    assert!(matches!(miss_col, GrammarError::MissingColumn { .. }));

    let miss_aes = GrammarBuilder::new(tbl)
        .aes(Aes::new().x("x"))
        .geom_ribbon()
        .build_spec()
        .unwrap_err();
    assert!(matches!(miss_aes, GrammarError::MissingAesthetic { .. }));
}
