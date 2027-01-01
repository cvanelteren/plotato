use super::*;
use plotato_core::{
    AnnotationSpec, AxesProjection, GuideSpec, GuideTarget, LegendEntry, LegendLocation,
    LegendSwatchKind, PatchSpec, SeriesSpec, Side, TextMode,
};
use plotato_style::{Color, LineStyle, MarkerShape, TextAlign};

fn build_scientific_figure() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 2).with_suptitle(
        r"Diffusion & Gaussian: $\frac{\partial u}{\partial t} = \alpha \nabla^2 u$",
    );

    fig.add_line(
        0,
        vec![0.0, 1.0, 2.0, 3.0],
        vec![1.0, 0.3679, 0.1353, 0.0498],
        Some(r"$e^{-x^2}$ decay"),
    )
    .unwrap();
    let ax0 = fig.axes_mut(0).unwrap();
    ax0.set_title(r"$\int_0^\infty e^{-x^2}\,dx = \frac{\sqrt{\pi}}{2}$")
        .set_xlabel(r"Time $t$ ($\mu\text{s}$)")
        .set_ylabel(r"Flux $\frac{\partial u}{\partial t}$");
    ax0.config.tick_rotation_x = -30.0;
    ax0.add_annotation(AnnotationSpec {
        text: r"Peak: $10^{-3}$ & #1 [raw]".to_string(),
        x: 0.5,
        y: 0.75,
        in_axes_fraction: true,
        color: None,
        font_size: Some(8.0),
        align: TextAlign::Center,
        valign: Default::default(),
        font_weight: Default::default(),
        linespacing: None,
        rotation_deg: 0.0,
        border_color: None,
        border_width: 0.0,
        bbox_facecolor: None,
        bbox_edgecolor: None,
        bbox_pad: 0.0,
        bbox_radius_pt: None,
        bbox_linewidth: None,
        italic: false,
        clip_on: None,
        font_family: None,
    });

    fig.axes_mut(1).unwrap().series.push(SeriesSpec::QuadMesh {
        x_edges: vec![0.0, 1.0, 2.0],
        y_edges: vec![0.0, 1.0, 2.0],
        z: vec![0.1, 0.4, 0.7, 1.0],
        nrows: 2,
        ncols: 2,
        colormap: "Viridis".to_string(),
        vmin: Some(0.0),
        vmax: Some(1.0),
        alpha: 1.0,
        edgecolor: None,
        linewidth: None,
        label: None,
        zorder: 1,
    });
    fig.axes_mut(1)
        .unwrap()
        .set_title(r"Field $\Delta\Omega$ ($\hbar\omega$)")
        .set_xlabel(r"$x_{max}$ (m)")
        .set_ylabel(r"$y$ (m)");

    fig.guides.push(GuideSpec::Colorbar {
        target: GuideTarget::Axes(1),
        side: Side::Right,
        colormap: "Viridis".to_string(),
        vmin: 0.0,
        vmax: 1.0,
        label: Some(r"Intensity ($\mathrm{W/m^2}$)".to_string()),
        ticks: None,
        width_pt: None,
        pad_pt: None,
        extend: plotato_core::ColorbarExtend::Neither,
        inset: None,
        norm: None,
        length_frac: None,
        draw_edges: false,
        reverse: false,
        tick_loc: None,
        locator: None,
        formatter: None,
        align: plotato_core::GuideAlign::Center,
        tick_len_pt: None,
        tick_dir: None,
        minor_ticks: false,
        label_loc: None,
        label_weight: None,
        label_rotation: None,
        extend_size_pt: None,
        extend_rect: false,
        label_size: None,
        tick_label_size: None,
        id: None,
    });

    fig.guides.push(GuideSpec::Legend {
        target: GuideTarget::Axes(0),
        loc: LegendLocation::UpperRight,
        entries: vec![LegendEntry {
            label: r"$\alpha = 10^{-3}$".to_string(),
            color: Color::from_hex("#2b5b84").unwrap(),
            kind: LegendSwatchKind::Line {
                linewidth: 1.45,
                linestyle: LineStyle::Solid,
                marker: MarkerShape::None,
            },
            markersize: None,
            edgecolor: None,
            hatch: None,
            markerfacecolor: None,
            markeredgewidth: None,
            text_color: None,
            entry_id: None,
            source: None,
        }],
        title: Some(r"Params ($\mathbf{k}$)".to_string()),
        ncols: None,
        frameon: None,
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: plotato_core::GuideAlign::Center,
        fancybox: None,
        shadow: false,
        columnspacing_pt: None,
        pad_pt: None,
        borderpad_pt: None,
        handlelength_pt: None,
        handletextpad_pt: None,
        labelspacing_pt: None,
        bbox_to_anchor: None,
        bbox_to_anchor_size: None,
        label_color: None,
        title_color: None,
        id: None,
    });

    fig
}

fn typst_cli_available() -> bool {
    Command::new("typst")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
        || Command::new("/usr/bin/typst")
            .arg("--version")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success())
}

mod core_and_projections;
mod waves_and_text_modes;
