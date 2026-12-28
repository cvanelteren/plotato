use super::*;

fn assert_f64_slice_eq_with_nan(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if e.is_nan() {
            assert!(a.is_nan(), "index {idx}: expected NaN, got {a}");
        } else {
            assert!((a - e).abs() < 1e-12, "index {idx}: expected {e}, got {a}");
        }
    }
}

#[test]
fn nan_data_series_json_round_trip() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(
        0,
        vec![0.0, 1.0, f64::NAN, 2.0, 3.0],
        vec![1.0, 2.0, f64::NAN, 0.5, 1.5],
        Some("Segmented"),
    )
    .unwrap();
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, f64::NAN, 2.0],
        y: vec![1.0, 2.0, f64::NAN],
        sizes: vec![16.0, f64::NAN, 25.0],
        color: Color::BLACK,
        c_values: Some(vec![0.1, f64::NAN, 0.9]),
        colormap: Some("Viridis".into()),
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: Some("Pts".into()),
        zorder: 1,
        source_len: None,
        source_indices: None,
    });
    fig.axes[0].add_series(SeriesSpec::Scatter {
        x: vec![0.0, 1.0],
        y: vec![1.0, 2.0],
        sizes: vec![16.0],
        color: Color::BLACK,
        c_values: None,
        colormap: None,
        vmin: None,
        vmax: None,
        marker: MarkerShape::Circle,
        edgecolor: None,
        edgewidth: 0.5,
        alpha: 1.0,
        label: None,
        zorder: 2,
        source_len: None,
        source_indices: None,
    });
    let theme = fig.theme.clone();
    fig.axes[0].add_fill_between(
        vec![0.0, 1.0, f64::NAN, 2.0],
        vec![0.0, 0.5, f64::NAN, 1.0],
        vec![1.0, 1.5, f64::NAN, 2.0],
        Some("Band"),
        &theme,
    );
    fig.axes[0].add_series(SeriesSpec::ErrorBar {
        x: vec![0.0, f64::NAN, 2.0],
        y: vec![1.0, 2.0, f64::NAN],
        xerr: Some(vec![0.1, f64::NAN, 0.2]),
        yerr: Some(vec![f64::NAN, 0.3, 0.4]),
        color: Color::BLACK,
        linewidth: 1.0,
        capsize: 3.0,
        xerr_low: None,
        yerr_low: None,
        ecolor: None,
        elinewidth: None,
        capthick: None,
        marker: MarkerShape::Circle,
        markersize: 4.0,
        alpha: 1.0,
        label: Some("Err".into()),
        zorder: 4,
    });
    fig.axes[0].add_series(SeriesSpec::Image {
        data: vec![1.0, f64::NAN, 3.0, f64::INFINITY],
        nrows: 2,
        ncols: 2,
        extent: None,
        colormap: "Viridis".into(),
        vmin: None,
        vmax: None,
        origin_lower: false,
        interpolation: Interpolation::Nearest,
        alpha: 1.0,
        label: None,
        zorder: 5,
    });
    fig.axes[0].add_series(SeriesSpec::BoxPlot {
        groups: vec![BoxGroupData {
            label: Some("G1".into()),
            values: vec![1.0, f64::NAN, 3.0],
        }],
        positions: vec![0.0],
        width: 0.5,
        horizontal: false,
        show_fliers: true,
        show_means: false,
        color: Color::BLACK,
        edgecolor: Color::BLACK,
        alpha: 1.0,
        label: None,
        hatch: HatchPattern::None,
        zorder: 6,
    });
    fig.axes[0].add_series(SeriesSpec::ViolinPlot {
        groups: vec![ViolinGroupData {
            label: Some("V1".into()),
            values: vec![2.0, f64::NAN, 4.0],
        }],
        positions: vec![0.0],
        width: 0.5,
        horizontal: false,
        side: ViolinSide::Both,
        show_box: true,
        show_median: true,
        color: Color::BLACK,
        edgecolor: Color::BLACK,
        alpha: 1.0,
        label: None,
        zorder: 7,
    });
    fig.axes[0].add_series(SeriesSpec::Mesh3D {
        vertices: vec![[0.0, 0.0, 0.0], [1.0, f64::NAN, 0.0], [0.0, 1.0, 0.0]],
        indices: vec![[0, 1, 2]],
        vertex_colors: None,
        face_color: Color::BLACK,
        alpha: 1.0,
        label: None,
    });

    let json = fig.to_json().unwrap();
    assert!(json.contains("null"));
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert!(decoded.validate().is_ok());

    // Re-serializing produces identical JSON (NaN and +INF both serialize to null -> NaN -> null)
    assert_eq!(decoded.to_json().unwrap(), json);

    match &decoded.axes[0].series[0] {
        SeriesSpec::Line { x, y, .. } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0, 3.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN, 0.5, 1.5]);
        }
        other => panic!("expected Line, got {other:?}"),
    }
    match &decoded.axes[0].series[1] {
        SeriesSpec::Scatter {
            x,
            y,
            sizes,
            c_values,
            ..
        } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
            assert_f64_slice_eq_with_nan(sizes, &[16.0, f64::NAN, 25.0]);
            assert_f64_slice_eq_with_nan(c_values.as_deref().unwrap(), &[0.1, f64::NAN, 0.9]);
        }
        other => panic!("expected Scatter, got {other:?}"),
    }
    match &decoded.axes[0].series[2] {
        SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
        other => panic!("expected Scatter, got {other:?}"),
    }
    match &decoded.axes[0].series[3] {
        SeriesSpec::FillBetween { x, y1, y2, .. } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, 1.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y1, &[0.0, 0.5, f64::NAN, 1.0]);
            assert_f64_slice_eq_with_nan(y2, &[1.0, 1.5, f64::NAN, 2.0]);
        }
        other => panic!("expected FillBetween, got {other:?}"),
    }
    match &decoded.axes[0].series[4] {
        SeriesSpec::ErrorBar {
            x, y, xerr, yerr, ..
        } => {
            assert_f64_slice_eq_with_nan(x, &[0.0, f64::NAN, 2.0]);
            assert_f64_slice_eq_with_nan(y, &[1.0, 2.0, f64::NAN]);
            assert_f64_slice_eq_with_nan(xerr.as_deref().unwrap(), &[0.1, f64::NAN, 0.2]);
            assert_f64_slice_eq_with_nan(yerr.as_deref().unwrap(), &[f64::NAN, 0.3, 0.4]);
        }
        other => panic!("expected ErrorBar, got {other:?}"),
    }
    match &decoded.axes[0].series[5] {
        SeriesSpec::Image { data, .. } => {
            // Serialized f64::INFINITY also collapses to f64::NAN via JSON null
            assert_f64_slice_eq_with_nan(data, &[1.0, f64::NAN, 3.0, f64::NAN]);
        }
        other => panic!("expected Image, got {other:?}"),
    }
    match &decoded.axes[0].series[6] {
        SeriesSpec::BoxPlot { groups, .. } => {
            assert_f64_slice_eq_with_nan(&groups[0].values, &[1.0, f64::NAN, 3.0]);
        }
        other => panic!("expected BoxPlot, got {other:?}"),
    }
    match &decoded.axes[0].series[7] {
        SeriesSpec::ViolinPlot { groups, .. } => {
            assert_f64_slice_eq_with_nan(&groups[0].values, &[2.0, f64::NAN, 4.0]);
        }
        other => panic!("expected ViolinPlot, got {other:?}"),
    }
    match &decoded.axes[0].series[8] {
        SeriesSpec::Mesh3D { vertices, .. } => {
            assert_f64_slice_eq_with_nan(&vertices[1], &[1.0, f64::NAN, 0.0]);
        }
        other => panic!("expected Mesh3D, got {other:?}"),
    }

    // Missing optional data field (`#[serde(default)]`) deserializes to `None`
    let mut val = serde_json::to_value(&fig).unwrap();
    val["axes"][0]["series"][2]["Scatter"]
        .as_object_mut()
        .unwrap()
        .remove("c_values");
    let missing_opt = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    match &missing_opt.axes[0].series[2] {
        SeriesSpec::Scatter { c_values, .. } => assert!(c_values.is_none()),
        other => panic!("expected Scatter, got {other:?}"),
    }
}

#[test]
fn scalar_null_in_non_data_fields_is_rejected() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("L"))
        .unwrap();
    fig.add_scatter(0, vec![0.0, 1.0], vec![1.0, 2.0], Some("S"))
        .unwrap();
    fig.axes[0].set_xlim(0.0, 10.0);

    let base = serde_json::to_value(&fig).unwrap();

    // Scalar non-data fields must still reject JSON null
    let mut bad_dpi = base.clone();
    bad_dpi["dpi"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_dpi).unwrap()).is_err());

    let mut bad_lw = base.clone();
    bad_lw["axes"][0]["series"][0]["Line"]["linewidth"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_lw).unwrap()).is_err());

    let mut bad_ms = base.clone();
    bad_ms["axes"][0]["series"][0]["Line"]["markersize"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ms).unwrap()).is_err());

    let mut bad_rot = base.clone();
    bad_rot["axes"][0]["config"]["tick_rotation_x"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_rot).unwrap()).is_err());

    let mut bad_xlim = base.clone();
    bad_xlim["axes"][0]["config"]["xlim"] = serde_json::json!([0.0, null]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_xlim).unwrap()).is_err());

    let mut bad_ref_w = base.clone();
    bad_ref_w["grid"]["ref_width_in"] = serde_json::Value::Null;
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ref_w).unwrap()).is_err());

    let mut bad_ratio = base.clone();
    bad_ratio["grid"]["width_ratios"] = serde_json::json!([null]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_ratio).unwrap()).is_err());

    // Wrong element type inside data vectors and wrong type for optional data vectors still fail
    let mut bad_elem = base.clone();
    bad_elem["axes"][0]["series"][0]["Line"]["x"] = serde_json::json!([0.0, "not-a-number"]);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_elem).unwrap()).is_err());

    let mut bad_opt_vec = base;
    bad_opt_vec["axes"][0]["series"][1]["Scatter"]["c_values"] = serde_json::json!(42);
    assert!(FigureSpec::from_json(&serde_json::to_string(&bad_opt_vec).unwrap()).is_err());
}

#[test]
fn figure_spec_schema_version_roundtrip_legacy_and_validation() {
    let fig = FigureSpec::subplots(1, 1);
    assert_eq!(fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
    let json_str = fig.to_json().unwrap();
    let mut doc: serde_json::Value = serde_json::from_str(&json_str).unwrap();
    assert_eq!(
        doc["schema_version"],
        serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION)
    );

    // Legacy JSON payload omitting `schema_version` defaults to current schema version
    doc.as_object_mut().unwrap().remove("schema_version");
    let legacy_fig = FigureSpec::from_json(&serde_json::to_string(&doc).unwrap()).unwrap();
    assert_eq!(legacy_fig.schema_version, FIGURE_SPEC_SCHEMA_VERSION);
    assert!(legacy_fig.validate().is_ok());

    // Unsupported / malformed schema versions are rejected cleanly
    for bad in [
        serde_json::json!(0),
        serde_json::json!(FIGURE_SPEC_SCHEMA_VERSION + 1),
        serde_json::json!(999),
        serde_json::json!(-1),
        serde_json::json!(1.5),
        serde_json::json!("1"),
        serde_json::Value::Null,
        serde_json::json!(true),
    ] {
        let mut bad_doc = doc.clone();
        bad_doc["schema_version"] = bad;
        assert!(
            FigureSpec::from_json(&serde_json::to_string(&bad_doc).unwrap()).is_err(),
            "expected invalid schema_version to fail deserialization"
        );
    }

    // Direct in-memory mutation is rejected by both validate() and to_json()/Serde serialization
    let mut mutated = fig;
    for bad_v in [0, FIGURE_SPEC_SCHEMA_VERSION + 1, 999] {
        mutated.schema_version = bad_v;
        assert!(mutated.validate().is_err());
        assert!(mutated.to_json().is_err());
        assert!(serde_json::to_string(&mutated).is_err());
    }
}

#[test]
fn theme_override_label_color_applies_and_round_trips() {
    let base = Theme::ultraplot();
    let pink = Color::from_hex("#ff00aa").unwrap();
    let ov = ThemeOverride {
        label_color: Some(pink),
        ..ThemeOverride::default()
    };
    let applied = ov.apply_to(&base);
    assert_eq!(applied.label_color, pink);
    assert_eq!(applied.title_color, base.title_color);
    assert_eq!(ThemeOverride::default().apply_to(&base), base);

    let json = serde_json::to_string(&ov).unwrap();
    let back: ThemeOverride = serde_json::from_str(&json).unwrap();
    assert_eq!(back, ov);
    // Legacy payloads without the key deserialize with `None`.
    let legacy: ThemeOverride = serde_json::from_str("{}").unwrap();
    assert_eq!(legacy.label_color, None);
}

#[test]
fn legend_text_colors_json_round_trip_and_legacy_defaults() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_line(0, vec![0.0, 1.0], vec![0.0, 1.0], Some("A"))
        .unwrap();
    fig.add_line(0, vec![0.0, 1.0], vec![1.0, 0.0], Some("B"))
        .unwrap();
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::UpperRight, None, None);

    // No overrides: no new keys are serialized (existing JSON stays byte-identical).
    let plain = serde_json::to_string(&fig).unwrap();
    assert!(!plain.contains("text_color"));
    let guides_json = serde_json::to_string(&fig.guides).unwrap();
    assert!(!guides_json.contains("label_color") && !guides_json.contains("title_color"));

    let pink = Color::from_hex("#ff00aa").unwrap();
    let teal = Color::from_hex("#00aabb").unwrap();
    let gold = Color::from_hex("#ddaa00").unwrap();
    if let Some(GuideSpec::Legend {
        entries,
        label_color,
        title_color,
        ..
    }) = fig.guides.last_mut()
    {
        *label_color = Some(pink);
        *title_color = Some(gold);
        entries[1].text_color = Some(teal);
    }
    let json = serde_json::to_string(&fig).unwrap();
    let back: FigureSpec = serde_json::from_str(&json).unwrap();
    assert_eq!(back, fig);
    match back.guides.last().unwrap() {
        GuideSpec::Legend {
            entries,
            label_color,
            title_color,
            ..
        } => {
            assert_eq!(*label_color, Some(pink));
            assert_eq!(*title_color, Some(gold));
            assert_eq!(entries[0].text_color, None);
            assert_eq!(entries[1].text_color, Some(teal));
        }
        _ => panic!("expected legend"),
    }

    // Legacy legend payloads (no color keys) still deserialize.
    let legacy: FigureSpec = serde_json::from_str(&plain).unwrap();
    match legacy.guides.last().unwrap() {
        GuideSpec::Legend {
            entries,
            label_color,
            title_color,
            ..
        } => {
            assert!(label_color.is_none() && title_color.is_none());
            assert!(entries.iter().all(|e| e.text_color.is_none()));
        }
        _ => panic!("expected legend"),
    }
}

#[test]
fn legend_display_order_matches_alphabetize_and_reverse() {
    let mk = |label: &str| LegendEntry {
        label: label.to_string(),
        color: Color::BLACK,
        kind: LegendSwatchKind::Patch,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: None,
        source: None,
    };
    let entries = vec![mk("zebra"), mk("apple"), mk("Mango"), mk("apple")];
    assert_eq!(legend_display_order(&entries, false, false), [0, 1, 2, 3]);
    assert_eq!(legend_display_order(&entries, false, true), [3, 2, 1, 0]);
    // Stable, case-insensitive sort.
    assert_eq!(legend_display_order(&entries, true, false), [1, 3, 2, 0]);
    assert_eq!(legend_display_order(&entries, true, true), [0, 2, 3, 1]);
    assert!(legend_display_order(&[], true, true).is_empty());
}

#[test]
fn add_legend_assigns_unique_monotonic_ids_preserved_by_json() {
    let mut fig = FigureSpec::subplots(1, 2);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    fig.add_legend(
        GuideTarget::Axes(1),
        LegendLocation::LowerRight,
        Some(vec![]),
        None,
    );
    let ids: Vec<Option<u64>> = fig
        .guides
        .iter()
        .filter_map(|g| match g {
            GuideSpec::Legend { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(ids, [Some(1), Some(2)]);
    assert_eq!(max_legend_id(&fig.guides), 2);
    // Removing the first legend never lets a later legend reuse a live id.
    fig.guides.remove(0);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    assert!(matches!(
        fig.guides.last(),
        Some(GuideSpec::Legend { id: Some(3), .. })
    ));
    let back: FigureSpec = serde_json::from_str(&serde_json::to_string(&fig).unwrap()).unwrap();
    assert_eq!(back.guides, fig.guides);
    // Legacy payloads without an id deserialize to `None`.
    let mut legacy = serde_json::to_value(&fig).unwrap();
    for g in legacy["guides"].as_array_mut().unwrap() {
        g["Legend"].as_object_mut().unwrap().remove("id");
    }
    let legacy: FigureSpec = serde_json::from_value(legacy).unwrap();
    assert!(
        legacy
            .guides
            .iter()
            .all(|g| matches!(g, GuideSpec::Legend { id: None, .. }))
    );
}

#[test]
fn validate_rejects_duplicate_legend_ids_and_add_legend_never_saturates() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![]),
        None,
    );
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::LowerRight,
        Some(vec![]),
        None,
    );
    fig.validate().unwrap();
    if let GuideSpec::Legend { id, .. } = &mut fig.guides[1] {
        *id = Some(1);
    }
    assert!(
        fig.validate().is_err(),
        "duplicate legend ids must be rejected"
    );
    // At the top of the id space the builder emits an id-less legend, never a duplicate.
    if let GuideSpec::Legend { id, .. } = &mut fig.guides[1] {
        *id = Some(u64::MAX);
    }
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperRight,
        Some(vec![]),
        None,
    );
    assert!(matches!(
        fig.guides.last(),
        Some(GuideSpec::Legend { id: None, .. })
    ));
    fig.validate().unwrap();
}

#[test]
fn auto_legend_entries_carry_series_provenance() {
    let mut fig = FigureSpec::subplots(1, 1);
    for (i, label) in ["A", "", "A"].iter().enumerate() {
        fig.axes[0].add_series(SeriesSpec::Line {
            x: vec![0.0, 1.0],
            y: vec![0.0, i as f64],
            label: (!label.is_empty()).then(|| label.to_string()),
            color: Color::BLACK,
            linewidth: 1.0,
            linestyle: plotato_style::LineStyle::Solid,
            dash_pattern: None,
            dash_offset: None,
            capstyle: None,
            marker: plotato_style::MarkerShape::None,
            markersize: 6.0,
            markerfacecolor: None,
            markeredgecolor: None,
            markeredgewidth: None,
            alpha: 1.0,
            step: StepMode::None,
            zorder: 1,
            bounds_override: None,
            exclude_from_bounds: false,
        });
    }
    let entries = fig.auto_legend_entries(&GuideTarget::Axes(0));
    let sources: Vec<_> = entries.iter().map(|e| e.source.as_deref()).collect();
    assert_eq!(sources, [Some("s:0:0"), Some("s:0:2")]);
    assert!(entries.iter().all(|e| e.entry_id.is_none()));
}

#[test]
fn validate_rejects_duplicate_entry_ids_within_a_legend() {
    let mk = |label: &str, eid: u64| LegendEntry {
        label: label.to_string(),
        color: Color::BLACK,
        kind: LegendSwatchKind::Patch,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: Some(eid),
        source: None,
    };
    let mut fig = FigureSpec::subplots(1, 1);
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::UpperLeft,
        Some(vec![mk("a", 1), mk("b", 2)]),
        None,
    );
    // The same entry id in a *different* legend is fine (ids are per legend).
    fig.add_legend(
        GuideTarget::Axes(0),
        LegendLocation::LowerRight,
        Some(vec![mk("c", 1)]),
        None,
    );
    fig.validate().unwrap();
    if let GuideSpec::Legend { entries, .. } = &mut fig.guides[0] {
        entries[1].entry_id = Some(1);
    }
    assert!(fig.validate().is_err());
    // A copy patch gives the copied entry a fresh id (so it validates), while a patch that
    // explicitly duplicates an id is refused atomically.
    if let GuideSpec::Legend { entries, .. } = &mut fig.guides[0] {
        entries[1].entry_id = Some(2);
    }
    let copy = r#"[{"op":"copy","from":"/guides/0/Legend/entries/0","path":"/guides/0/Legend/entries/-"}]"#;
    let cand = fig.patched_candidate(copy).unwrap();
    cand.validate().unwrap();
    let dup = r#"[{"op":"replace","path":"/guides/0/Legend/entries/1/entry_id","value":1}]"#;
    let before = fig.clone();
    assert!(fig.apply_patch(dup).is_err());
    assert_eq!(fig, before);
    fig.apply_patch(copy).unwrap();
    if let GuideSpec::Legend { entries, .. } = &fig.guides[0] {
        assert_eq!(entries[2].entry_id, Some(3));
    }
}

#[test]
fn theme_override_font_size_cascades_and_respects_explicit_overrides() {
    let base = Theme::ultraplot();
    let ov_cascade = ThemeOverride {
        font_size: Some(13.5),
        ..Default::default()
    };
    let eff = ov_cascade.apply_to(&base);
    let scale = 13.5 / base.font_size;
    assert!((eff.font_size - 13.5).abs() < 1e-9);
    assert!((eff.label_size - base.label_size * scale).abs() < 1e-9);
    assert!((eff.tick_label_size - base.tick_label_size * scale).abs() < 1e-9);
    assert!((eff.title_size - base.title_size * scale).abs() < 1e-9);
    assert!((eff.suptitle_size - base.suptitle_size * scale).abs() < 1e-9);

    // Explicit individual overrides win over the font_size cascade
    let ov_explicit = ThemeOverride {
        font_size: Some(13.5),
        label_size: Some(15.0),
        tick_label_size: Some(7.5),
        title_size: Some(16.0),
        suptitle_size: Some(18.0),
        ..Default::default()
    };
    let eff_ex = ov_explicit.apply_to(&base);
    assert!((eff_ex.font_size - 13.5).abs() < 1e-9);
    assert!((eff_ex.label_size - 15.0).abs() < 1e-9);
    assert!((eff_ex.tick_label_size - 7.5).abs() < 1e-9);
    assert!((eff_ex.title_size - 16.0).abs() < 1e-9);
    assert!((eff_ex.suptitle_size - 18.0).abs() < 1e-9);
}

#[test]
fn suptitle_style_fields_json_roundtrip_and_legacy_compat() {
    let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Styled Title");
    fig.suptitle_color = Some(Color::from_hex("#2255aa").unwrap());
    fig.suptitle_x = Some(0.12);
    fig.suptitle_y = Some(0.95);
    fig.suptitle_ha = Some(TextAlign::Left);
    fig.suptitle_va = Some(plotato_style::TextVAlign::Center);

    let json = fig.to_json().unwrap();
    let decoded = FigureSpec::from_json(&json).unwrap();
    assert_eq!(decoded, fig);

    // Legacy JSON omitting new suptitle_* fields still deserializes cleanly
    let mut val: serde_json::Value = serde_json::from_str(&json).unwrap();
    let obj = val.as_object_mut().unwrap();
    for k in [
        "suptitle_color",
        "suptitle_x",
        "suptitle_y",
        "suptitle_ha",
        "suptitle_va",
    ] {
        obj.remove(k);
    }
    let legacy = FigureSpec::from_json(&serde_json::to_string(&val).unwrap()).unwrap();
    assert_eq!(legacy.suptitle.as_deref(), Some("Styled Title"));
    assert!(legacy.suptitle_color.is_none());
    assert!(legacy.suptitle_x.is_none());
    assert!(legacy.suptitle_y.is_none());
    assert!(legacy.suptitle_ha.is_none());
    assert!(legacy.suptitle_va.is_none());
}
