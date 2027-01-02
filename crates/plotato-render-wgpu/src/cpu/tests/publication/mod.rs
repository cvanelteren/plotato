use super::*;

fn make_publication_benchmark_figure() -> FigureSpec {
    use plotato_core::{
        AbcConfig, AbcLocation, AnnotationSpec, AxesSpec, GridCell, PatchSpec, TwinKind,
    };
    use plotato_style::{FontWeight, HatchPattern, LineStyle, TextAlign, TextVAlign};

    let mut fig = FigureSpec::subplots(1, 1)
        .with_size_in(6.0, 4.0)
        .with_abc(AbcConfig {
            style: "a)".into(),
            loc: AbcLocation::UpperLeftInner,
        });
    let theme = fig.theme.clone();
    let xs: Vec<f64> = (0..200).map(|i| i as f64 * 0.05).collect();
    let y1: Vec<f64> = xs
        .iter()
        .map(|&x| (x * 1.2).sin() * (-0.08 * x).exp())
        .collect();
    let y2: Vec<f64> = xs
        .iter()
        .map(|&x| 0.6 * (x * 0.9).cos() * (-0.05 * x).exp())
        .collect();
    fig.add_line(0, xs.clone(), y1, Some(r"Model $\Phi_1(t)$"))
        .unwrap();
    fig.add_line(0, xs.clone(), y2, Some(r"Model $\Phi_2(t)$"))
        .unwrap();
    let sx: Vec<f64> = (0..25).map(|i| i as f64 * 0.4 + 0.2).collect();
    let sy: Vec<f64> = sx
        .iter()
        .map(|&x| (x * 1.2).sin() * (-0.08 * x).exp() + 0.05 * (x * 7.0).sin())
        .collect();
    fig.add_scatter(0, sx, sy, Some("Observations")).unwrap();
    {
        let ax = fig.axes_mut(0).unwrap();
        ax.set_title(r"Damped Oscillator: $\alpha + \sqrt{x^2 + y^2} = \frac{E_0}{k_B T}$")
            .set_xlabel("Time ($t$)")
            .set_ylabel(r"Response ($\frac{d\Phi}{dt}$)");
        ax.add_patch(PatchSpec::HLine {
            y: 0.0,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: Color::from_hex("#6b7280").unwrap(),
            linewidth: 1.0,
            linestyle: LineStyle::Dashed,
            alpha: 0.85,
            label: None,
            zorder: None,
            dash_pattern: None,
            dash_offset: None,
        });
        ax.add_patch(PatchSpec::VSpan {
            xmin: 2.0,
            xmax: 4.0,
            ymin_frac: 0.0,
            ymax_frac: 1.0,
            color: Color::from_hex("#93c5fd").unwrap(),
            alpha: 0.22,
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: None,
        });
        ax.add_patch(PatchSpec::Arrow {
            x: 1.3,
            y: 0.90,
            xytext: [4.2, 0.78],
            text: None,
            color: Color::from_hex("#b91c1c").unwrap(),
            linewidth: 1.1,
            head_length: 5.5,
            head_width: 4.0,
            font_size: Some(8.5),
            clip_text: Some("Peak response\n$\\omega_0 = 1.2$".into()),
            clip_ha: Some(TextAlign::Left),
            clip_va: Some(TextVAlign::Center),
            clip_pad_pt: Some(3.0),
            clip_rotation_deg: None,
            clip_bold: false,
            clip_italic: false,
            clip_linespacing: None,
            zorder: None,
        });
        ax.add_annotation(AnnotationSpec {
            text: "Peak response\n$\\omega_0 = 1.2$".into(),
            x: 4.2,
            y: 0.78,
            color: Some(Color::from_hex("#7f1d1d").unwrap()),
            font_size: Some(8.5),
            align: TextAlign::Left,
            valign: TextVAlign::Center,
            font_weight: FontWeight::Normal,
            linespacing: Some(1.2),
            in_axes_fraction: false,
            rotation_deg: 0.0,
            border_color: None,
            border_width: 0.0,
            bbox_facecolor: Some(Color::rgba(1.0, 0.97, 0.88, 0.92)),
            bbox_edgecolor: Some(Color::from_hex("#b91c1c").unwrap()),
            bbox_pad: 3.0,
            bbox_radius_pt: Some(4.0),
            bbox_linewidth: Some(0.85),
            italic: false,
            clip_on: None,
            font_family: None,
        });

        let mut tx = AxesSpec::new(
            10,
            GridCell {
                row: 0,
                col: 0,
                rowspan: 1,
                colspan: 1,
            },
        );
        tx.twin_kind = Some(TwinKind::TwinX);
        tx.config.y_color = Some(Color::from_hex("#059669").unwrap());
        tx.set_ylabel(r"Cumulative Energy ($\int \Phi^2\,dt$)");
        let mut cum = 0.0;
        let energy: Vec<f64> = xs
            .iter()
            .map(|&x| {
                let v = (x * 1.2).sin() * (-0.08 * x).exp();
                cum += v * v * 0.05;
                cum
            })
            .collect();
        tx.add_line(xs, energy, Some("Energy"), &theme);
        ax.twin_x = Some(Box::new(tx));
    }
    fig.add_legend(GuideTarget::Axes(0), LegendLocation::LowerRight, None, None);
    fig
}

mod benchmark;
mod eligibility_and_parity;
mod wave2_audit_regressions;
