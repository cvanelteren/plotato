use super::*;

fn sample_annotation(text: &str, font_family: Option<&str>) -> AnnotationSpec {
    AnnotationSpec {
        text: text.to_string(),
        x: 0.25,
        y: 0.75,
        color: Some(Color::BLACK),
        font_size: Some(12.0),
        align: TextAlign::Left,
        valign: plotato_style::TextVAlign::Center,
        font_weight: plotato_style::FontWeight::Normal,
        italic: false,
        linespacing: None,
        in_axes_fraction: true,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        clip_on: None,
        font_family: font_family.map(ToOwned::to_owned),
    }
}

#[test]
fn pdf_3d_axis_off_and_axes_fraction_annotation() {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = AxesProjection::ThreeD(Camera3D::default());
    fig.axes[0].series.push(SeriesSpec::Line3D {
        x: vec![0.0, 0.5, 1.0],
        y: vec![0.0, 0.5, 1.0],
        z: vec![0.0, 0.5, 1.0],
        label: None,
        color: Color::from_hex("#1e4e79").unwrap(),
        linewidth: 1.5,
        linestyle: LineStyle::Solid,
        dash_pattern: None,
        dash_offset: None,
        alpha: 1.0,
    });
    fig.axes[0].config.xlabel = Some("X3D".into());
    fig.axes[0].config.ylabel = Some("Y3D".into());
    fig.axes[0].config.zlabel = Some("Z3D".into());

    let pdf_on = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf_on);

    fig.axes[0]
        .annotations
        .push(sample_annotation("Axes overlay text", Some("DejaVu Serif")));
    let pdf_ann = render_pdf(&fig).unwrap();
    assert_valid_pdf(&pdf_ann);
    assert!(
        pdf_ann.len() > pdf_on.len(),
        "adding axes-fraction annotation to 3D PDF should emit additional content"
    );

    let mut fig_off = fig.clone();
    fig_off.axes[0].annotations.clear();
    fig_off.axes[0].config.axis_on = false;
    let pdf_off = render_pdf(&fig_off).unwrap();
    assert_valid_pdf(&pdf_off);
    assert!(
        pdf_off.len() < pdf_on.len(),
        "axis_on=false on 3D PDF should suppress cube/panes/ticks/labels"
    );
}

#[test]
fn pdf_per_annotation_font_family_embeds_distinct_fonts() {
    let make_fig = |fam: Option<&str>| {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].config.axis_on = false;
        fig.axes[0]
            .annotations
            .push(sample_annotation("iiiiiWWWWW 001|AAQQV", fam));
        fig
    };

    let p_sans = render_pdf(&make_fig(Some("sans-serif"))).unwrap();
    let p_serif = render_pdf(&make_fig(Some("DejaVu Serif"))).unwrap();
    let p_mono = render_pdf(&make_fig(Some("DejaVu Sans Mono"))).unwrap();

    assert_valid_pdf(&p_sans);
    assert_valid_pdf(&p_serif);
    assert_valid_pdf(&p_mono);
    assert_ne!(p_serif, p_sans);
    assert_ne!(p_mono, p_sans);
}
