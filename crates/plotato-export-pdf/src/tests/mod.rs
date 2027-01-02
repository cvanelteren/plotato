use super::*;
use plotato_core::{
    AbcConfig, AnnotationSpec, AxesProjection, BoxGroupData, Camera3D, GuideTarget, Interpolation,
    LegendLocation, ScaleKind, SeriesSpec, Side, StepMode, ViolinGroupData,
};
use plotato_layout::solve_layout;
use plotato_style::{Color, HatchPattern, LineStyle, MarkerShape, TextAlign};

fn assert_valid_pdf(pdf: &[u8]) {
    assert!(
        pdf.len() > 250,
        "PDF output unexpectedly small: {}",
        pdf.len()
    );
    assert!(pdf.starts_with(b"%PDF-"), "missing %PDF- header");
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
    assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
}

fn assert_valid_pdf_17(pdf: &[u8]) {
    assert!(
        pdf.starts_with(b"%PDF-1.7"),
        "expected %PDF-1.7 header, got {:?}",
        String::from_utf8_lossy(&pdf[..pdf.len().min(16)])
    );
    assert!(
        pdf.len() > 250,
        "PDF output unexpectedly small: {} bytes",
        pdf.len()
    );
    let tail = String::from_utf8_lossy(&pdf[pdf.len().saturating_sub(64)..]);
    assert!(tail.contains("%%EOF"), "missing %%EOF trailer in: {tail:?}");
}

fn make_geo_fig(projection: plotato_geo::GeoProjection, land: bool) -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = AxesProjection::Geo {
        projection,
        show_coastlines: true,
        show_graticules: true,
        ocean_color: Some(Color::from_hex("#dcebf7").unwrap()),
        land_color: land.then(|| Color::from_hex("#e8e2d5").unwrap()),
        show_borders: false,
        show_rivers: false,
        center_lon: 0.0,
        lonlim: None,
        latlim: None,
        boundinglat: None,
        lon_step: None,
        lat_step: None,
        show_labels: false,
        show_lon_labels: None,
        show_lat_labels: None,
        dms: false,
        show_lakes: false,
        round_boundary: true,
        show_minor_graticules: Some(false),
        coast_color: None,
        border_color: None,
        river_color: None,
        lake_color: None,
        show_innerborders: false,
        innerborders_color: None,
        lon_label_sides: None,
        lat_label_sides: None,
        rotate_labels: false,
        lon_lines: None,
        lat_lines: None,
    };
    fig
}

fn make_polar_fig() -> FigureSpec {
    let mut fig = FigureSpec::subplots(1, 1);
    fig.axes[0].projection = AxesProjection::Polar;
    fig
}

mod basics;
mod geo_polar_styling;
mod parity_3d_fonts;
mod series_features;
mod waves_parity;
