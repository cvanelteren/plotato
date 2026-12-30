use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr;

use plotato_grammar::{
    Aes, ArrowArray, ArrowArrayStream, ArrowSchema, AxisScaleSpec, ColorScaleSpec, Column,
    FacetScales, FacetSpec, GeomSpec, GrammarBuilder, GrammarError, GrammarSpec, LayerSpec,
    Position, ScaleSpec, SmoothMethod, Table, compile_grammar, compile_grammar_json,
    compute_smooth,
};

unsafe extern "C" fn noop_release_schema(s: *mut ArrowSchema) {
    unsafe { (*s).release = None };
}

unsafe extern "C" fn noop_release_array(a: *mut ArrowArray) {
    unsafe { (*a).release = None };
}

#[test]
fn arrow_c_struct_imports_all_primitive_temporal_utf8_bool_and_dictionary_types() {
    let fmt_s = CString::new("+s").unwrap();
    let fmt_g = CString::new("g").unwrap();
    let fmt_f = CString::new("f").unwrap();
    let fmt_l = CString::new("l").unwrap();
    let fmt_i = CString::new("i").unwrap();
    let fmt_s16 = CString::new("s").unwrap();
    let fmt_c8 = CString::new("c").unwrap();
    let fmt_u64 = CString::new("L").unwrap();
    let fmt_u32 = CString::new("I").unwrap();
    let fmt_u16 = CString::new("S").unwrap();
    let fmt_u8 = CString::new("C").unwrap();
    let fmt_b = CString::new("b").unwrap();
    let fmt_u = CString::new("u").unwrap();
    let fmt_tdd = CString::new("tdD").unwrap();
    let fmt_tsn = CString::new("tsn:UTC").unwrap();

    let n_names: Vec<CString> = [
        "f64_col",
        "f32_col",
        "i64_col",
        "i32_col",
        "i16_col",
        "i8_col",
        "u64_col",
        "u32_col",
        "u16_col",
        "u8_col",
        "bool_col",
        "utf8_col",
        "date_col",
        "ts_col",
        "dict_str",
        "dict_i64",
        "dict_f64",
        "dict_bool",
    ]
    .iter()
    .map(|s| CString::new(*s).unwrap())
    .collect();

    // 4 rows, with validity bitmap 0b0000_1011 (row 2 is null).
    let valid_bits: [u8; 1] = [0b0000_1011];
    let v_f64: [f64; 4] = [1.5, 2.5, 99.0, 4.5];
    let v_f32: [f32; 4] = [1.0, 2.0, 99.0, 4.0];
    let v_i64: [i64; 4] = [10, 20, 99, 40];
    let v_i32: [i32; 4] = [-1, 2, 99, 4];
    let v_i16: [i16; 4] = [3, 6, 99, 12];
    let v_i8: [i8; 4] = [1, -2, 99, 3];
    let v_u64: [u64; 4] = [100, 200, 99, 400];
    let v_u32: [u32; 4] = [5, 10, 99, 20];
    let v_u16: [u16; 4] = [7, 14, 99, 28];
    let v_u8: [u8; 4] = [2, 4, 99, 8];
    let v_bool_bits: [u8; 1] = [0b0000_1001]; // T, F, (null), T
    let utf8_offsets: [i32; 5] = [0, 1, 3, 3, 6];
    let utf8_data = b"abccat";
    let v_tdd: [i32; 4] = [1, 2, 0, 4];
    let v_tsn: [i64; 4] = [1_000_000_000, 2_000_000_000, 0, 4_000_000_000];

    // Dictionaries
    let dict_str_offsets: [i32; 3] = [0, 3, 6];
    let dict_str_data = b"redblu";
    let mut dict_str_bufs: [*const c_void; 3] = [
        ptr::null(),
        dict_str_offsets.as_ptr().cast(),
        dict_str_data.as_ptr().cast(),
    ];
    let mut dict_str_schema = ArrowSchema {
        format: fmt_u.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut dict_str_array = ArrowArray {
        length: 2,
        n_buffers: 3,
        buffers: dict_str_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };
    let dict_idx_u8: [u8; 4] = [0, 1, 0, 1];

    let dict_i64_vals: [i64; 2] = [100, 200];
    let mut dict_i64_bufs: [*const c_void; 2] = [ptr::null(), dict_i64_vals.as_ptr().cast()];
    let mut dict_i64_schema = ArrowSchema {
        format: fmt_l.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut dict_i64_array = ArrowArray {
        length: 2,
        n_buffers: 2,
        buffers: dict_i64_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };
    let dict_idx_i16: [i16; 4] = [0, 1, 0, 1];

    let dict_f64_vals: [f64; 2] = [0.5, 1.5];
    let mut dict_f64_bufs: [*const c_void; 2] = [ptr::null(), dict_f64_vals.as_ptr().cast()];
    let mut dict_f64_schema = ArrowSchema {
        format: fmt_g.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut dict_f64_array = ArrowArray {
        length: 2,
        n_buffers: 2,
        buffers: dict_f64_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };
    let dict_idx_u32: [u32; 4] = [1, 0, 0, 1];

    let dict_bool_vals: [u8; 1] = [0b0000_0010]; // [false, true]
    let mut dict_bool_bufs: [*const c_void; 2] = [ptr::null(), dict_bool_vals.as_ptr().cast()];
    let mut dict_bool_schema = ArrowSchema {
        format: fmt_b.as_ptr(),
        ..ArrowSchema::empty()
    };
    let mut dict_bool_array = ArrowArray {
        length: 2,
        n_buffers: 2,
        buffers: dict_bool_bufs.as_mut_ptr(),
        ..ArrowArray::empty()
    };
    let dict_idx_i64: [i64; 4] = [0, 1, 0, 1];

    let mut bufs: Vec<Vec<*const c_void>> = vec![
        vec![valid_bits.as_ptr().cast(), v_f64.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_f32.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_i64.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_i32.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_i16.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_i8.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_u64.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_u32.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_u16.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_u8.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_bool_bits.as_ptr().cast()],
        vec![
            valid_bits.as_ptr().cast(),
            utf8_offsets.as_ptr().cast(),
            utf8_data.as_ptr().cast(),
        ],
        vec![valid_bits.as_ptr().cast(), v_tdd.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), v_tsn.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), dict_idx_u8.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), dict_idx_i16.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), dict_idx_u32.as_ptr().cast()],
        vec![valid_bits.as_ptr().cast(), dict_idx_i64.as_ptr().cast()],
    ];

    let fmts = [
        &fmt_g, &fmt_f, &fmt_l, &fmt_i, &fmt_s16, &fmt_c8, &fmt_u64, &fmt_u32, &fmt_u16, &fmt_u8,
        &fmt_b, &fmt_u, &fmt_tdd, &fmt_tsn, &fmt_u8, &fmt_s16, &fmt_u32, &fmt_l,
    ];
    let mut child_schemas: Vec<ArrowSchema> = fmts
        .iter()
        .enumerate()
        .map(|(idx, f)| {
            let mut s = ArrowSchema {
                format: f.as_ptr(),
                name: n_names[idx].as_ptr(),
                ..ArrowSchema::empty()
            };
            if idx == 14 {
                s.dictionary = &mut dict_str_schema;
            } else if idx == 15 {
                s.dictionary = &mut dict_i64_schema;
            } else if idx == 16 {
                s.dictionary = &mut dict_f64_schema;
            } else if idx == 17 {
                s.dictionary = &mut dict_bool_schema;
            }
            s
        })
        .collect();
    let mut child_arrays: Vec<ArrowArray> = bufs
        .iter_mut()
        .enumerate()
        .map(|(idx, b)| {
            let mut a = ArrowArray {
                length: 4,
                null_count: 1,
                n_buffers: b.len() as i64,
                buffers: b.as_mut_ptr(),
                ..ArrowArray::empty()
            };
            if idx == 14 {
                a.dictionary = &mut dict_str_array;
            } else if idx == 15 {
                a.dictionary = &mut dict_i64_array;
            } else if idx == 16 {
                a.dictionary = &mut dict_f64_array;
            } else if idx == 17 {
                a.dictionary = &mut dict_bool_array;
            }
            a
        })
        .collect();

    let mut schema_ptrs: Vec<*mut ArrowSchema> = child_schemas
        .iter_mut()
        .map(|s| s as *mut ArrowSchema)
        .collect();
    let mut array_ptrs: Vec<*mut ArrowArray> = child_arrays
        .iter_mut()
        .map(|a| a as *mut ArrowArray)
        .collect();

    let root_schema = ArrowSchema {
        format: fmt_s.as_ptr(),
        n_children: schema_ptrs.len() as i64,
        children: schema_ptrs.as_mut_ptr(),
        ..ArrowSchema::empty()
    };
    let root_array = ArrowArray {
        length: 4,
        n_children: array_ptrs.len() as i64,
        children: array_ptrs.as_mut_ptr(),
        ..ArrowArray::empty()
    };

    let tbl = unsafe { Table::from_arrow_c_struct(&root_schema, &root_array) }
        .expect("Arrow C struct import should succeed");
    assert_eq!(tbl.nrows(), 4);
    assert_eq!(tbl.column("f64_col").unwrap().get_f64(0), Some(1.5));
    assert_eq!(tbl.column("f64_col").unwrap().get_f64(2), None);
    assert_eq!(tbl.column("i32_col").unwrap().get_f64(0), Some(-1.0));
    assert_eq!(tbl.column("u8_col").unwrap().get_f64(3), Some(8.0));
    assert_eq!(
        tbl.column("utf8_col").unwrap().get_category(3).as_deref(),
        Some("cat")
    );
    assert_eq!(
        tbl.column("bool_col").unwrap().get_category(0).as_deref(),
        Some("true")
    );
    assert_eq!(tbl.column("date_col").unwrap().get_f64(0), Some(86400.0));
    assert_eq!(tbl.column("ts_col").unwrap().get_f64(1), Some(2.0));
    assert_eq!(
        tbl.column("dict_str").unwrap().get_category(1).as_deref(),
        Some("blu")
    );
    assert_eq!(tbl.column("dict_str").unwrap().get_category(2), None);
    assert_eq!(tbl.column("dict_i64").unwrap().get_f64(1), Some(200.0));
    assert_eq!(tbl.column("dict_f64").unwrap().get_f64(0), Some(1.5));
    assert_eq!(
        tbl.column("dict_bool").unwrap().get_category(1).as_deref(),
        Some("true")
    );
}

#[test]
fn arrow_c_stream_imports_multi_batch_and_validates_errors() {
    struct MockStreamState {
        fmt_s: CString,
        fmt_g: CString,
        col_name: CString,
        child_schema: ArrowSchema,
        child_schema_ptr: *mut ArrowSchema,
        batch1: [f64; 2],
        batch2: [f64; 2],
        bufs1: [*const c_void; 2],
        bufs2: [*const c_void; 2],
        child_arr1: ArrowArray,
        child_arr2: ArrowArray,
        child_arr1_ptr: *mut ArrowArray,
        child_arr2_ptr: *mut ArrowArray,
        step: usize,
        fail_get_next: bool,
        err_msg: CString,
    }

    unsafe extern "C" fn get_schema(stream: *mut ArrowArrayStream, out: *mut ArrowSchema) -> c_int {
        let st = unsafe { &mut *((*stream).private_data as *mut MockStreamState) };
        st.child_schema = ArrowSchema {
            format: st.fmt_g.as_ptr(),
            name: st.col_name.as_ptr(),
            release: Some(noop_release_schema),
            ..ArrowSchema::empty()
        };
        st.child_schema_ptr = &mut st.child_schema;
        unsafe {
            *out = ArrowSchema {
                format: st.fmt_s.as_ptr(),
                n_children: 1,
                children: &mut st.child_schema_ptr,
                release: Some(noop_release_schema),
                ..ArrowSchema::empty()
            };
        }
        0
    }

    unsafe extern "C" fn get_next(stream: *mut ArrowArrayStream, out: *mut ArrowArray) -> c_int {
        let st = unsafe { &mut *((*stream).private_data as *mut MockStreamState) };
        if st.fail_get_next {
            return 22;
        }
        st.step += 1;
        match st.step {
            1 => {
                st.bufs1 = [ptr::null(), st.batch1.as_ptr().cast()];
                st.child_arr1 = ArrowArray {
                    length: 2,
                    n_buffers: 2,
                    buffers: st.bufs1.as_mut_ptr(),
                    release: Some(noop_release_array),
                    ..ArrowArray::empty()
                };
                st.child_arr1_ptr = &mut st.child_arr1;
                unsafe {
                    *out = ArrowArray {
                        length: 2,
                        n_children: 1,
                        children: &mut st.child_arr1_ptr,
                        release: Some(noop_release_array),
                        ..ArrowArray::empty()
                    };
                }
            }
            2 => {
                st.bufs2 = [ptr::null(), st.batch2.as_ptr().cast()];
                st.child_arr2 = ArrowArray {
                    length: 2,
                    n_buffers: 2,
                    buffers: st.bufs2.as_mut_ptr(),
                    release: Some(noop_release_array),
                    ..ArrowArray::empty()
                };
                st.child_arr2_ptr = &mut st.child_arr2;
                unsafe {
                    *out = ArrowArray {
                        length: 2,
                        n_children: 1,
                        children: &mut st.child_arr2_ptr,
                        release: Some(noop_release_array),
                        ..ArrowArray::empty()
                    };
                }
            }
            _ => unsafe {
                *out = ArrowArray::empty();
            },
        }
        0
    }

    unsafe extern "C" fn get_last_error(stream: *mut ArrowArrayStream) -> *const c_char {
        let st = unsafe { &*((*stream).private_data as *const MockStreamState) };
        st.err_msg.as_ptr()
    }

    unsafe extern "C" fn release_mock_stream(stream: *mut ArrowArrayStream) {
        if stream.is_null() {
            return;
        }
        unsafe {
            (*stream).release = None;
            (*stream).private_data = ptr::null_mut();
        }
    }

    // Null stream pointer and missing callback errors (matches arrow_c.rs::from_arrow_c_stream).
    let err_null = unsafe { Table::from_arrow_c_stream(ptr::null_mut()) }.unwrap_err();
    assert!(
        matches!(err_null, GrammarError::ArrowImport(ref m) if m.contains("null")),
        "expected null stream pointer error, got {err_null:?}"
    );
    let mut missing_schema_stream = ArrowArrayStream {
        get_schema: None,
        get_next: Some(get_next),
        get_last_error: None,
        release: Some(release_mock_stream),
        private_data: ptr::null_mut(),
    };
    let err_no_schema =
        unsafe { Table::from_arrow_c_stream(&mut missing_schema_stream) }.unwrap_err();
    assert!(matches!(err_no_schema, GrammarError::ArrowImport(ref m) if m.contains("get_schema")));
    let mut missing_next_stream = ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: None,
        get_last_error: None,
        release: Some(release_mock_stream),
        private_data: ptr::null_mut(),
    };
    let err_no_next = unsafe { Table::from_arrow_c_stream(&mut missing_next_stream) }.unwrap_err();
    assert!(matches!(err_no_next, GrammarError::ArrowImport(ref m) if m.contains("get_next")));

    // Multi-batch happy path with real Arrow C Stream release callback.
    let mut state = Box::new(MockStreamState {
        fmt_s: CString::new("+s").unwrap(),
        fmt_g: CString::new("g").unwrap(),
        col_name: CString::new("val").unwrap(),
        child_schema: ArrowSchema::empty(),
        child_schema_ptr: ptr::null_mut(),
        batch1: [1.0, 2.0],
        batch2: [3.0, 4.0],
        bufs1: [ptr::null(); 2],
        bufs2: [ptr::null(); 2],
        child_arr1: ArrowArray::empty(),
        child_arr2: ArrowArray::empty(),
        child_arr1_ptr: ptr::null_mut(),
        child_arr2_ptr: ptr::null_mut(),
        step: 0,
        fail_get_next: false,
        err_msg: CString::new("mock stream failure").unwrap(),
    });
    let mut stream = ArrowArrayStream {
        get_schema: Some(get_schema),
        get_next: Some(get_next),
        get_last_error: Some(get_last_error),
        release: Some(release_mock_stream),
        private_data: (&mut *state as *mut MockStreamState).cast(),
    };
    let tbl = unsafe { Table::from_arrow_c_stream(&mut stream) }.unwrap();
    assert_eq!(tbl.nrows(), 4);
    assert_eq!(tbl.column("val").unwrap().get_f64(0), Some(1.0));
    assert_eq!(tbl.column("val").unwrap().get_f64(3), Some(4.0));

    // Error propagation via get_last_error.
    state.fail_get_next = true;
    let err = unsafe { Table::from_arrow_c_stream(&mut stream) }.unwrap_err();
    assert!(err.to_string().contains("mock stream failure"));
    if let Some(rel) = stream.release {
        unsafe { rel(&mut stream) };
    }
    assert!(stream.release.is_none());

    // Invalid struct format error.
    let bad_fmt = CString::new("g").unwrap();
    let bad_schema = ArrowSchema {
        format: bad_fmt.as_ptr(),
        ..ArrowSchema::empty()
    };
    let err_fmt =
        unsafe { Table::from_arrow_c_struct(&bad_schema, &ArrowArray::empty()) }.unwrap_err();
    assert!(matches!(err_fmt, GrammarError::ArrowImport(_)));
}

#[test]
fn table_columns_json_and_all_geoms_scales_facets_and_smoothers() {
    let mut tbl = Table::new();
    let n = 24usize;
    let xs: Vec<f64> = (0..n).map(|i| (i % 6) as f64 + 1.0).collect();
    let ys: Vec<f64> = (0..n)
        .map(|i| 2.0 + 1.5 * ((i % 6) as f64) + (i as f64 * 0.2).sin())
        .collect();
    let ymins: Vec<f64> = ys.iter().map(|v| v - 0.4).collect();
    let ymaxs: Vec<f64> = ys.iter().map(|v| v + 0.4).collect();
    let groups: Vec<String> = (0..n)
        .map(|i| if i % 2 == 0 { "A" } else { "B" }.to_string())
        .collect();
    let panels: Vec<String> = (0..n).map(|i| format!("P{}", (i / 6) % 2)).collect();
    let rows_f: Vec<String> = (0..n)
        .map(|i| if i < 12 { "R1" } else { "R2" }.to_string())
        .collect();
    let sizes: Vec<f64> = (0..n).map(|i| 1.0 + (i % 4) as f64).collect();
    let cats_hi: Vec<String> = (0..n).map(|i| format!("C{i}")).collect();

    tbl.add_column("x", Column::from_f64(xs.clone())).unwrap();
    tbl.add_column("y", Column::from_f64(ys.clone())).unwrap();
    tbl.add_column("ymin", Column::from_f64(ymins)).unwrap();
    tbl.add_column("ymax", Column::from_f64(ymaxs)).unwrap();
    tbl.add_column("g", Column::from_str(groups)).unwrap();
    tbl.add_column("p", Column::from_str(panels)).unwrap();
    tbl.add_column("r", Column::from_str(rows_f)).unwrap();
    tbl.add_column("sz", Column::from_f64(sizes)).unwrap();
    tbl.add_column("hi", Column::from_str(cats_hi)).unwrap();
    tbl.add_column("flag", Column::from_bool((0..n).map(|i| i % 2 == 0)))
        .unwrap();
    tbl.add_column(
        "opt_i",
        Column::from_opt_i64((0..n).map(|i| if i == 3 { None } else { Some(i as i64) })),
    )
    .unwrap();
    tbl.add_column(
        "opt_f",
        Column::from_opt_f64((0..n).map(|i| if i == 4 { None } else { Some(i as f64 + 0.5) })),
    )
    .unwrap();

    // High-cardinality unique_categories spills to HashSet cleanly.
    assert_eq!(tbl.column("hi").unwrap().unique_categories().len(), n);
    assert!(tbl.column("opt_i").unwrap().is_numeric());
    assert!(tbl.column("flag").unwrap().is_categorical());
    assert_eq!(tbl.column("opt_i").unwrap().get_f64(3), None);
    assert_eq!(tbl.column("opt_f").unwrap().get_f64(4), None);

    // Mismatched length error.
    let len_err = tbl
        .add_column("bad", Column::from_f64(vec![1.0, 2.0]))
        .unwrap_err();
    assert!(matches!(len_err, GrammarError::ColumnLengthMismatch { .. }));

    // Smoothers directly (OLS, LOESS, Rolling).
    let ols = compute_smooth(&xs, &ys, &SmoothMethod::Ols, true).unwrap();
    assert_eq!(ols.x.len(), ols.y.len());
    assert!(ols.ymin.is_some() && ols.ymax.is_some());
    let loess = compute_smooth(&xs, &ys, &SmoothMethod::Loess { span: 0.7 }, true).unwrap();
    assert!(!loess.x.is_empty());
    let roll = compute_smooth(&xs, &ys, &SmoothMethod::Rolling { window: 3 }, true).unwrap();
    assert!(!roll.x.is_empty());

    // Multi-layer faceted grammar builder (point + line + ribbon + smooth + hline + vline).
    let fig1 = GrammarBuilder::new(tbl.clone())
        .aes(
            Aes::new()
                .x("x")
                .y("y")
                .color("g")
                .size("sz")
                .shape("flag")
                .ymin("ymin")
                .ymax("ymax"),
        )
        .geom_point_with(Some(24.0), Some("o"), Some(0.85), None)
        .geom_line()
        .geom_ribbon()
        .geom_smooth(SmoothMethod::Loess { span: 0.8 }, true)
        .geom_hline(5.0)
        .geom_vline(3.0)
        .facet_grid(Some("r"), Some("p"), true, false)
        .scale_x(AxisScaleSpec::Log { base: 10.0 })
        .scale_y(AxisScaleSpec::Symlog {
            linthresh: 1.0,
            linscale: 1.0,
            base: 10.0,
        })
        .scale_color(ColorScaleSpec {
            palette: Some("tab10".to_string()),
            colors: None,
            order: Some(vec!["B".to_string(), "A".to_string()]),
            limits: None,
            discrete: Some(true),
        })
        .scale_size_range(12.0, 64.0)
        .title("Facet Grid")
        .xlabel("X")
        .ylabel("Y")
        .theme("publication")
        .size_in(7.0, 5.0)
        .dpi(120.0)
        .legend_loc("right")
        .abc("(a)")
        .build_spec()
        .expect("facet grid grammar should compile");
    assert_eq!(fig1.axes.len(), 4);

    // Bars (Dodge, Stack, horizontal), Area (Stack), Hist (density + cumulative), Box, Violin, FacetWrap.
    let fig_bars = GrammarBuilder::new(tbl.clone())
        .aes(Aes::new().x("p").y("y").color("g"))
        .geom_bar_position(Position::Dodge)
        .facet_wrap("r", Some(2), FacetScales::Free)
        .scale_y(AxisScaleSpec::Sqrt)
        .build_spec()
        .unwrap();
    assert_eq!(fig_bars.axes.len(), 2);

    let fig_stack = GrammarBuilder::new(tbl.clone())
        .aes(Aes::new().x("p").y("y").color("g"))
        .geom_bar_position(Position::Stack)
        .geom_area()
        .scale_y(AxisScaleSpec::Asinh { linear_width: 1.0 })
        .build_spec()
        .unwrap();
    assert_eq!(fig_stack.axes.len(), 1);

    let fig_dist = GrammarBuilder::new(tbl.clone())
        .aes(Aes::new().x("x").y("y").color("g"))
        .geom_hist(8)
        .geom_box()
        .geom_violin()
        .build_spec()
        .unwrap();
    assert!(!fig_dist.axes[0].series.is_empty());

    // Continuous color scale (generates colorbar guide).
    let cont_spec = GrammarSpec {
        aes: Aes::new().x("x").y("y").color("sz"),
        layers: vec![LayerSpec {
            geom: GeomSpec::Point {
                size: Some(25.0),
                marker: Some("o".to_string()),
                alpha: Some(0.9),
                color: None,
                edgecolor: Some("#000000".to_string()),
            },
            aes: None,
            label: Some("Pts".to_string()),
        }],
        facet: FacetSpec::None,
        scales: ScaleSpec {
            color: Some(ColorScaleSpec {
                palette: Some("Viridis".to_string()),
                colors: None,
                order: None,
                limits: Some((0.0, 5.0)),
                discrete: Some(false),
            }),
            xlim: Some((0.0, 8.0)),
            ylim: Some((0.0, 15.0)),
            ..ScaleSpec::default()
        },
        ..GrammarSpec::default()
    };
    let cont_fig = compile_grammar(&tbl, &cont_spec).unwrap();
    assert!(!cont_fig.guides.is_empty());

    // JSON compile path with inline data and missing-data error.
    let inline_json = r#"{
        "data": {"x": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 3.0], "g": ["a", "b", "a"]},
        "aes": {"x": "x", "y": "y", "color": "g"},
        "layers": [{"geom": "point"}, {"geom": "line", "sort_x": true}]
    }"#;
    let json_fig = compile_grammar_json(inline_json, None).unwrap();
    assert!(!json_fig.axes[0].series.is_empty());

    let no_data_err = compile_grammar_json(r#"{"layers":[{"geom":"point"}]}"#, None).unwrap_err();
    assert!(matches!(no_data_err, GrammarError::InvalidSpec(_)));
}
