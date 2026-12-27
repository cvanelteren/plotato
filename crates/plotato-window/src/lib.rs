//! Interactive native desktop figure viewer for Plotato powered by Zed's standalone `gpui 0.3`.

pub mod app;
pub mod camera;
pub mod export;
pub mod ipc;
pub mod selection;
pub mod state;
pub mod widgets;
pub mod worker;

use plotato_core::FigureSpec;
use thiserror::Error;

pub use app::{FigureView, show_figure_watching, show_figure_with_callbacks, show_figure_with_ipc};
pub use export::ExportFormat;
pub use ipc::{HostCommand, InteractiveEvent, InteractiveEventSink};
pub use selection::{InteractionTool, SelectedDataPoint, SelectionBounds, SelectionState};
pub use state::{
    AxesViewSnapshot, DEFAULT_HOVER_SNAP_TOLERANCE, DEFAULT_VIEW_HISTORY_CAP, HoveredPoint,
    ViewSnapshot, ViewerState,
};

#[derive(Debug, Error)]
pub enum WindowError {
    #[error("layout error: {0}")]
    Layout(#[from] plotato_layout::LayoutError),
    #[error("gpu render error: {0}")]
    Gpu(#[from] plotato_render_wgpu::WgpuError),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("window error: {0}")]
    Window(String),
}

/// Launch the interactive native desktop figure viewer window for `spec`.
pub fn show_figure(spec: FigureSpec, title: Option<&str>) -> Result<(), WindowError> {
    app::show_figure(spec, title)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::bgra_to_render_image;
    use plotato_core::{AxesProjection, Camera3D, ScaleKind, SeriesSpec};
    use plotato_style::Color;

    fn sample_2d_figure() -> FigureSpec {
        let mut fig = FigureSpec::subplots(1, 1).with_suptitle("Viewer 2D Test");
        fig.add_line(
            0,
            vec![0.0, 1.0, 2.0, 3.0, 4.0],
            vec![1.0, 2.5, 1.8, 3.2, 2.9],
            Some("Signal"),
        )
        .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);
        fig
    }

    #[test]
    fn viewer_state_2d_zoom_pan_cursor_reset_and_quality_toggle() {
        let fig = sample_2d_figure();
        let mut state = ViewerState::new(fig).expect("ViewerState::new should succeed");
        assert!(!state.fast_mode);
        assert_eq!(state.backend_label(), "wgpu-quality");

        let pb = state.layout.axes[0].plot_box;
        let cx = pb.center_x();
        let cy = pb.center_y();

        // Hit test inside and outside plot_box
        assert_eq!(state.hit_test_axes(cx, cy), Some(0));
        assert_eq!(state.hit_test_axes(-10.0, -10.0), None);
        assert_eq!(state.hit_test_axes(f64::NAN, cy), None);

        // Cursor readout in center of [0, 10] x [0, 10]
        state.update_cursor(cx, cy);
        let readout = state.cursor_readout.as_deref().expect("cursor readout");
        assert!(
            readout.contains("x=5.0000"),
            "unexpected readout: {readout}"
        );
        assert!(
            readout.contains("y=5.0000"),
            "unexpected readout: {readout}"
        );

        // Zoom in 0.5x around center -> [2.5, 7.5] x [2.5, 7.5]
        assert!(state.zoom_at(cx, cy, 0.5));
        let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
        let (y0, y1) = state.current_spec.axes[0].config.ylim.unwrap();
        assert!((x0 - 2.5).abs() < 1e-6 && (x1 - 7.5).abs() < 1e-6);
        assert!((y0 - 2.5).abs() < 1e-6 && (y1 - 7.5).abs() < 1e-6);

        // Pan right by 20% of plot width -> xlim shifts left by 1.0
        assert!(state.drag(cx, cy, pb.width * 0.2, 0.0));
        let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
        assert!((px0 - 1.5).abs() < 1e-6 && (px1 - 6.5).abs() < 1e-6);

        // Toggle quality
        state.toggle_quality();
        assert!(state.fast_mode);
        assert_eq!(state.backend_label(), "wgpu-fast");
        state.toggle_quality();
        assert!(!state.fast_mode);

        // Reset restores original limits
        state.reset_view();
        assert_eq!(state.current_spec.axes[0].config.xlim, Some((0.0, 10.0)));
        assert_eq!(state.current_spec.axes[0].config.ylim, Some((0.0, 10.0)));
    }

    #[test]
    fn viewer_state_log_scale_zoom_preserves_positive_bounds() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![1.0, 10.0, 100.0], vec![1.0, 10.0, 100.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.config.xscale = ScaleKind::Log { base: 10.0 };
        ax.config.yscale = ScaleKind::Log { base: 10.0 };
        ax.set_xlim(1.0, 100.0).set_ylim(1.0, 100.0);

        let mut state = ViewerState::new(fig).unwrap();
        let pb = state.layout.axes[0].plot_box;
        assert!(state.zoom_at(pb.center_x(), pb.center_y(), 2.0));
        let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
        assert!(x0 > 0.0 && x1 > x0);
    }

    #[test]
    fn viewer_state_3d_and_globe_orbit_and_zoom() {
        let mut fig = FigureSpec::subplots(1, 2);
        fig.axes[0].projection = AxesProjection::ThreeD(Camera3D {
            elev_deg: 25.0,
            azim_deg: -45.0,
            distance: 2.5,
            ..Camera3D::default()
        });
        fig.axes[0].add_series(SeriesSpec::Line3D {
            x: vec![0.0, 1.0],
            y: vec![0.0, 1.0],
            z: vec![0.0, 1.0],
            color: Color::from_hex("#2b5b84").unwrap(),
            linewidth: 1.5,
            alpha: 1.0,
            label: None,
        });

        fig.axes[1].projection = AxesProjection::Globe3D {
            camera: Camera3D {
                elev_deg: 20.0,
                azim_deg: 10.0,
                distance: 2.8,
                ..Camera3D::default()
            },
            show_coastlines: true,
            show_graticules: true,
            ocean_color: Color::from_hex("#2b5b84").unwrap(),
            land_color: Color::from_hex("#7ea870").unwrap(),
            show_borders: false,
            show_rivers: false,
        };

        let mut state = ViewerState::new(fig).unwrap();
        let pb0 = state.layout.axes[0].plot_box;
        let pb1 = state.layout.axes[1].plot_box;

        // Orbit & zoom 3D axes (Shoemake arcball preserves drag direction and clamps poles)
        assert!(state.drag(pb0.center_x(), pb0.center_y(), 20.0, 10.0));
        assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.8));
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!(cam.azim_deg < -45.0, "positive dx orbits azimuth negative");
            assert!(cam.elev_deg > 25.0, "positive dy orbits elevation positive");
            assert!((cam.distance - 2.0).abs() < 1e-6);
        } else {
            panic!("expected ThreeD projection");
        }

        // Orbit & zoom Globe3D axes
        assert!(state.drag(pb1.center_x(), pb1.center_y(), -15.0, -5.0));
        assert!(state.zoom_at(pb1.center_x(), pb1.center_y(), 1.25));
        if let AxesProjection::Globe3D { camera, .. } = &state.current_spec.axes[1].projection {
            assert!(
                camera.azim_deg > 10.0,
                "negative dx orbits azimuth positive"
            );
            assert!(
                camera.elev_deg < 20.0,
                "negative dy orbits elevation negative"
            );
            assert!((camera.distance - 3.5).abs() < 1e-6);
        } else {
            panic!("expected Globe3D projection");
        }

        // Cursor readout shows elev/azim
        state.update_cursor(pb1.center_x(), pb1.center_y());
        let readout = state.cursor_readout.as_deref().unwrap();
        assert!(readout.contains("elev=") && readout.contains("azim="));
    }

    #[test]
    fn viewer_state_render_frame_bgra_swizzle_and_all_exports() {
        let fig = sample_2d_figure();
        let mut state = ViewerState::new(fig).unwrap();
        state.dpi = 96.0;

        // Render frame via wgpu-fast
        let img = state.render_frame().expect("render_frame should succeed");
        assert!(img.width > 0 && img.height > 0);
        assert!(state.last_render_ms >= 0.0);

        // Verify BGRA framebuffer wrapping into gpui::RenderImage
        let red_bgra = plotato_render_wgpu::RgbaImage {
            width: 1,
            height: 1,
            pixels: vec![15, 40, 220, 255],
        };
        let render_img = bgra_to_render_image(red_bgra).unwrap();
        assert_eq!(render_img.as_bytes(0).unwrap(), &[15, 40, 220, 255]);

        // Export to all 6 supported formats in temp_dir
        let tmp = std::env::temp_dir().join(format!("plotato_window_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();

        let cases = [
            ("plot.svg", b"<svg" as &[u8]),
            ("plot.pdf", b"%PDF-"),
            ("plot.typ", b"#set page("),
            ("plot.html", b"<!doctype html>"),
            ("plot.png", b"\x89PNG\r\n\x1a\n"),
            ("plot.json", b"{"),
        ];
        for (name, magic) in cases {
            let path = tmp.join(name);
            let msg = state
                .export_to_path(&path)
                .unwrap_or_else(|e| panic!("export {name} failed: {e}"));
            assert!(msg.starts_with("Saved "));
            let bytes = std::fs::read(&path).unwrap();
            assert!(
                bytes.starts_with(magic),
                "{name} did not start with expected magic"
            );
            let _ = std::fs::remove_file(&path);
        }

        // Unsupported extension returns clean error
        assert!(state.export_to_path(&tmp.join("plot.xyz")).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn viewer_state_taylor_cursor_readout() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.axes[0].projection = AxesProjection::Taylor {
            quadrant: 1,
            std_max: Some(2.0),
            ref_std: Some(1.0),
            show_rmsd: true,
            corr_ticks: Vec::new(),
            theta_unit: None,
            corr_label: None,
        };
        let mut state = ViewerState::new(fig).unwrap();
        let pb = state.layout.axes[0].plot_box;
        let (cx, cy, outer_r) = plotato_render_wgpu::taylor_circle_geometry(pb, 1);
        // Point at r_std = 1.0, corr = 0.8 -> x_data = 0.8, y_data = 0.6
        let px = cx + (0.8 / 2.0) * outer_r;
        let py = cy - (0.6 / 2.0) * outer_r;
        state.update_cursor(px, py);
        let readout = state.cursor_readout.as_deref().unwrap();
        assert!(
            readout.contains("r (std)=1") && readout.contains("corr=0.800"),
            "got: {readout}"
        );
        assert!(!state.drag(pb.center_x(), pb.center_y(), 10.0, 5.0));
        assert!(!state.zoom_at(pb.center_x(), pb.center_y(), 0.8));
    }

    #[test]
    fn viewer_state_new_scales_zoom_and_pan_clamping() {
        // 1. Logit clamped inside (1e-6, 1 - 1e-6)
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![0.1, 0.5, 0.9], vec![0.1, 0.5, 0.9], None)
                .unwrap();
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = ScaleKind::Logit;
            ax.config.yscale = ScaleKind::Logit;
            ax.set_xlim(0.05, 0.95).set_ylim(0.05, 0.95);

            let mut state = ViewerState::new(fig).unwrap();
            let pb = state.layout.axes[0].plot_box;
            // Aggressive zoom out clamps to [1e-6, 1 - 1e-6]
            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 10.0));
            let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(x0 >= 1e-6 && x1 <= 1.0 - 1e-6 && x1 > x0);
            // Pan keeps bounds strictly inside [1e-6, 1 - 1e-6]
            assert!(state.drag(
                pb.center_x(),
                pb.center_y(),
                pb.width * 2.0,
                -pb.height * 2.0
            ));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(px0 >= 1e-6 && px1 <= 1.0 - 1e-6 && px1 > px0);
        }

        // 2. Inverse kept > 0
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![1.0, 5.0, 10.0], vec![1.0, 5.0, 10.0], None)
                .unwrap();
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = ScaleKind::Inverse;
            ax.config.yscale = ScaleKind::Inverse;
            ax.set_xlim(1.0, 10.0).set_ylim(1.0, 10.0);

            let mut state = ViewerState::new(fig).unwrap();
            let pb = state.layout.axes[0].plot_box;
            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 2.5));
            let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(x0 > 0.0 && x1 > x0);
            assert!(state.drag(pb.center_x(), pb.center_y(), -pb.width * 0.8, 0.0));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(px0 > 0.0 && px1 > px0);
        }

        // 3. SineLat clamped to [-90, 90] and MercatorLat clamped to [-85, 85]
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![-60.0, 0.0, 60.0], vec![-60.0, 0.0, 60.0], None)
                .unwrap();
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = ScaleKind::SineLat;
            ax.config.yscale = ScaleKind::MercatorLat { thresh: 85.0 };
            ax.set_xlim(-60.0, 60.0).set_ylim(-60.0, 60.0);

            let mut state = ViewerState::new(fig).unwrap();
            let pb = state.layout.axes[0].plot_box;
            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 5.0));
            let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
            let (y0, y1) = state.current_spec.axes[0].config.ylim.unwrap();
            assert!(x0 >= -90.0 && x1 <= 90.0 && x1 > x0);
            assert!(y0 >= -85.0 && y1 <= 85.0 && y1 > y0);
            assert!(state.drag(
                pb.center_x(),
                pb.center_y(),
                pb.width * 0.25,
                pb.height * 0.25
            ));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            let (py0, py1) = state.current_spec.axes[0].config.ylim.unwrap();
            assert!(px0 >= -90.0 && px1 <= 90.0 && px1 > px0);
            assert!(py0 >= -85.0 && py1 <= 85.0 && py1 > py0);
        }

        // 4. Power uses scale_forward / scale_inverse
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![-16.0, 0.0, 16.0], vec![0.0, 4.0, 16.0], None)
                .unwrap();
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = ScaleKind::Power {
                gamma: 0.5,
                inverse: false,
            };
            ax.config.yscale = ScaleKind::Power {
                gamma: 0.5,
                inverse: false,
            };
            ax.set_xlim(-16.0, 16.0).set_ylim(0.0, 16.0);

            let mut state = ViewerState::new(fig).unwrap();
            let pb = state.layout.axes[0].plot_box;
            // Center of [-16, 16] in sqrt-power space is 0.0; center of [0, 16] in sqrt space is 4.0
            state.update_cursor(pb.center_x(), pb.center_y());
            let readout = state.cursor_readout.as_deref().unwrap();
            assert!(
                readout.contains("x=0.0000") && readout.contains("y=4.0000"),
                "got: {readout}"
            );

            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.5));
            let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(
                (x0 + 4.0).abs() < 1e-6 && (x1 - 4.0).abs() < 1e-6,
                "got ({x0}, {x1})"
            );
            assert!(state.drag(pb.center_x(), pb.center_y(), -pb.width * 0.25, 0.0));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(px0 > x0 && px1 > x1);
        }

        // 5. Symlog, Exp, Cutoff, Asinh, Power(inverse=true), MercatorLat(custom thresh)
        for scale in [
            ScaleKind::Symlog {
                linthresh: 1.0,
                linscale: 1.0,
                base: 10.0,
            },
            ScaleKind::Power {
                gamma: 2.0,
                inverse: true,
            },
            ScaleKind::MercatorLat { thresh: 75.0 },
            ScaleKind::Exp {
                a: 2.0,
                b: 1.0,
                c: 1.0,
                inverse: false,
            },
            ScaleKind::Cutoff {
                thresholds: vec![1.0, 5.0],
                scales: vec![1.0, 0.2, 1.0],
            },
            ScaleKind::Asinh { linear_width: 1.0 },
            ScaleKind::logicle_default(),
        ] {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![0.1, 2.0, 8.0], vec![0.1, 2.0, 8.0], None)
                .unwrap();
            let ax = fig.axes_mut(0).unwrap();
            ax.config.xscale = scale.clone();
            ax.config.yscale = scale;
            ax.set_xlim(0.2, 8.0).set_ylim(0.2, 8.0);
            let mut state = ViewerState::new(fig).unwrap();
            let pb = state.layout.axes[0].plot_box;
            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.75));
            assert!(state.drag(pb.center_x(), pb.center_y(), pb.width * 0.1, 0.0));
        }
    }

    #[test]
    fn viewer_state_toggle_grid_status_and_reset() {
        let mut fig = FigureSpec::subplots(1, 3);
        fig.add_line(0, vec![0.0, 1.0, 2.0], vec![0.0, 1.0, 4.0], None)
            .unwrap();
        fig.axes[1].projection = AxesProjection::Polar;
        fig.add_line(1, vec![0.0, 1.0, 2.0], vec![1.0, 2.0, 1.5], None)
            .unwrap();
        fig.axes[2].projection = AxesProjection::ThreeD(Camera3D::default());

        let mut state = ViewerState::new(fig).unwrap();
        assert_eq!(state.status_message(), None);
        assert!(state.is_grid_enabled());

        // Toggle OFF: disables grid on 2D and Polar axes, leaves 3D untouched
        state.toggle_grid();
        assert!(!state.is_grid_enabled());
        assert_eq!(state.current_spec.axes[0].config.grid_x, Some(false));
        assert_eq!(state.current_spec.axes[0].config.grid_y, Some(false));
        assert_eq!(state.current_spec.axes[1].config.grid_x, Some(false));
        assert_eq!(state.current_spec.axes[1].config.grid_y, Some(false));
        assert_eq!(state.current_spec.axes[2].config.grid_x, None);
        assert_eq!(state.status_message(), Some("Grid: OFF"));

        // Toggle ON again
        state.toggle_grid();
        assert!(state.is_grid_enabled());
        assert_eq!(state.current_spec.axes[0].config.grid_x, Some(true));
        assert_eq!(state.current_spec.axes[0].config.grid_y, Some(true));
        assert_eq!(state.current_spec.axes[1].config.grid_x, Some(true));
        assert_eq!(state.current_spec.axes[1].config.grid_y, Some(true));
        assert_eq!(state.status_message(), Some("Grid: ON"));

        // Reset restores original None values and records status
        state.reset_view();
        assert_eq!(state.current_spec.axes[0].config.grid_x, None);
        assert_eq!(state.current_spec.axes[1].config.grid_x, None);
        assert_eq!(state.status_message(), Some("View reset"));
    }

    #[test]
    fn viewer_state_default_exports_and_render_timing() {
        let fig = sample_2d_figure();
        let tmp = std::env::temp_dir().join(format!(
            "plotato_window_default_exports_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp).unwrap();

        let mut state = ViewerState::new(fig).unwrap().with_export_dir(&tmp);
        state.dpi = 96.0;
        assert_eq!(state.last_render_ms, 0.0);
        assert_eq!(state.status_message(), None);

        // render_frame updates last_render_ms
        let frame = state.render_frame().expect("render_frame should succeed");
        assert!(frame.width > 0 && frame.height > 0);
        assert!(state.last_render_ms > 0.0 && state.last_render_ms.is_finite());

        // PNG default export
        let png_path = state
            .export_default_png()
            .expect("export_default_png should succeed");
        assert_eq!(png_path, tmp.join("plotato_export.png"));
        assert!(
            std::fs::read(&png_path)
                .unwrap()
                .starts_with(b"\x89PNG\r\n\x1a\n")
        );
        let msg = state.status_message().expect("status message after PNG");
        assert!(msg.starts_with("Saved plotato_export.png ("), "got: {msg}");

        // SVG default export
        let svg_path = state
            .export_default_svg()
            .expect("export_default_svg should succeed");
        assert_eq!(svg_path, tmp.join("plotato_export.svg"));
        assert!(std::fs::read(&svg_path).unwrap().starts_with(b"<svg"));
        let msg = state.status_message().expect("status message after SVG");
        assert!(msg.starts_with("Saved plotato_export.svg ("), "got: {msg}");

        // PDF default export
        let pdf_path = state
            .export_default_pdf()
            .expect("export_default_pdf should succeed");
        assert_eq!(pdf_path, tmp.join("plotato_export.pdf"));
        assert!(std::fs::read(&pdf_path).unwrap().starts_with(b"%PDF-"));
        let msg = state.status_message().expect("status message after PDF");
        assert!(msg.starts_with("Saved plotato_export.pdf ("), "got: {msg}");

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn viewer_state_geo_cursor_readout_and_inverse_projection() {
        use plotato_core::GeoProjection;

        let make_geo_axes =
            |projection: GeoProjection, lonlim: Option<(f64, f64)>, latlim: Option<(f64, f64)>| {
                AxesProjection::Geo {
                    projection,
                    show_coastlines: true,
                    show_graticules: true,
                    ocean_color: None,
                    land_color: None,
                    show_borders: false,
                    show_rivers: false,
                    center_lon: 0.0,
                    lonlim,
                    latlim,
                    boundinglat: None,
                    lon_step: None,
                    lat_step: None,
                    show_labels: false,
                    show_lon_labels: None,
                    show_lat_labels: None,
                    dms: false,
                    show_lakes: false,
                    round_boundary: true,
                    show_minor_graticules: None,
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
                }
            };

        // 1. Regional PlateCarree Europe: center of plot_box -> lon=15.00°, lat=+52.50°
        let mut fig = FigureSpec::subplots(1, 3);
        fig.axes[0].projection = make_geo_axes(
            GeoProjection::PlateCarree,
            Some((-15.0, 45.0)),
            Some((35.0, 70.0)),
        );
        // 2. Global Robinson: center -> lon=0.00°, lat=+0.00°; extreme corner -> projected fallback
        fig.axes[1].projection = make_geo_axes(GeoProjection::Robinson, None, None);
        // 3. Orthographic centered at (10°, 45°): center -> lon=10.00°, lat=+45.00°; corner outside disk -> projected fallback
        fig.axes[2].projection = make_geo_axes(
            GeoProjection::Orthographic {
                center_lon: 10.0,
                center_lat: 45.0,
            },
            None,
            None,
        );

        let mut state = ViewerState::new(fig).unwrap();

        let pb0 = state.layout.axes[0].plot_box;
        state.update_cursor(pb0.center_x(), pb0.center_y());
        let r0 = state.cursor_readout().expect("platecarree readout");
        assert!(
            r0.contains("lon=15.00°") && r0.contains("lat=+52.50°"),
            "unexpected PlateCarree readout: {r0}"
        );

        let pb1 = state.layout.axes[1].plot_box;
        state.update_cursor(pb1.center_x(), pb1.center_y());
        let r1 = state.cursor_readout().expect("robinson center readout");
        assert!(
            r1.contains("lon=0.00°") && r1.contains("lat=+0.00°") && r1.contains("robinson"),
            "unexpected Robinson center readout: {r1}"
        );
        // Far corner outside Robinson oval falls back cleanly to projected coordinates
        state.update_cursor(pb1.x + 1.0, pb1.y + 1.0);
        let r1_corner = state.cursor_readout().expect("robinson corner readout");
        assert!(
            r1_corner.contains("x=") && r1_corner.contains("y=") && r1_corner.contains("robinson"),
            "unexpected Robinson corner readout: {r1_corner}"
        );

        let pb2 = state.layout.axes[2].plot_box;
        state.update_cursor(pb2.center_x(), pb2.center_y());
        let r2 = state.cursor_readout().expect("ortho center readout");
        assert!(
            r2.contains("lon=10.00°") && r2.contains("lat=+45.00°"),
            "unexpected Orthographic center readout: {r2}"
        );
        // Corner of orthographic bounding square is at radius ~sqrt(2) > 1 -> projected fallback
        state.update_cursor(pb2.x + 0.5, pb2.y + 0.5);
        let r2_corner = state.cursor_readout().expect("ortho corner readout");
        assert!(
            r2_corner.contains("x=") && r2_corner.contains("y="),
            "unexpected Orthographic corner readout: {r2_corner}"
        );

        // Verify analytical + numeric inverse accuracy across diverse projections
        for (proj, test_lon, test_lat) in [
            (GeoProjection::Mercator, -73.98, 40.75),
            (GeoProjection::Robinson, 139.69, 35.68),
            (GeoProjection::EqualEarth, 2.35, 48.85),
            (
                GeoProjection::NorthPolarStereo { center_lon: 0.0 },
                30.0,
                72.0,
            ),
            (GeoProjection::Healpix { center_lon: 0.0 }, 25.0, 20.0),
            (GeoProjection::Spilhaus, -140.0, -25.0),
            (
                GeoProjection::ObliqueMercator {
                    center_lon: 0.0,
                    center_lat: 0.0,
                    azimuth_deg: 45.0,
                },
                15.0,
                10.0,
            ),
            (GeoProjection::NaturalEarth { center_lon: 0.0 }, 12.5, 41.9),
            (
                GeoProjection::NaturalEarthII { center_lon: 0.0 },
                -43.2,
                -22.9,
            ),
            (GeoProjection::WagnerIV { center_lon: 0.0 }, 103.8, 1.35),
            (GeoProjection::WagnerVII { center_lon: 0.0 }, -99.1, 19.4),
            (
                GeoProjection::Bonne {
                    center_lon: 0.0,
                    std_parallel: 40.0,
                },
                10.0,
                45.0,
            ),
            (
                GeoProjection::TwoPointEquidistant {
                    lon1: -60.0,
                    lat1: 30.0,
                    lon2: 60.0,
                    lat2: 30.0,
                },
                5.0,
                25.0,
            ),
        ] {
            let [mx, my] = plotato_geo::project_lonlat_shifted(test_lon, test_lat, proj, 0.0)
                .expect("forward projection should succeed");
            let (ilon, ilat) = state::inverse_project_geo(mx, my, proj, 0.0, None, None, None)
                .expect("inverse projection should succeed");
            assert!(
                (ilon - test_lon).abs() < 0.05 && (ilat - test_lat).abs() < 0.05,
                "round-trip mismatch for {proj:?}: expected ({test_lon}, {test_lat}), got ({ilon}, {ilat})"
            );
        }
    }

    #[test]
    fn hover_readout_uses_live_limits_during_fast_pan_and_zoom() {
        let mut fig = FigureSpec::subplots(1, 1);
        fig.add_line(0, vec![0.0, 10.0], vec![0.0, 10.0], None)
            .unwrap();
        let ax = fig.axes_mut(0).unwrap();
        ax.set_xlim(0.0, 10.0).set_ylim(0.0, 10.0);

        let mut state = ViewerState::new(fig).unwrap();
        let pb = state.layout.axes[0].plot_box;

        // Fast drag right by 50% of plot width without calling solve_layout:
        // xlim shifts from (0, 10) -> (-5, 5), so center x becomes 0.0 instead of stale 5.0.
        assert!(state.drag_locked(0, pb, 0.5 * pb.width, 0.0));
        assert_eq!(state.layout.axes[0].x_bounds, (0.0, 10.0)); // layout bounds still stale
        state.update_cursor(pb.center_x(), pb.center_y());
        let after_drag = state.cursor_readout().expect("readout after fast drag");
        assert!(
            after_drag.contains("x=0.0000") && after_drag.contains("y=5.0000"),
            "expected live readout after fast drag, got: {after_drag}"
        );

        // Fast zoom at top-right corner without calling solve_layout:
        // center readout must reflect live zoomed bounds immediately.
        assert!(state.zoom_at_fast(pb.right(), pb.y, 0.5));
        state.update_cursor(pb.center_x(), pb.center_y());
        let after_zoom = state.cursor_readout().expect("readout after fast zoom");
        assert!(
            after_zoom.contains("x=2.5000") && after_zoom.contains("y=7.5000"),
            "expected live readout after fast zoom, got: {after_zoom}"
        );
    }

    #[test]
    fn hud_palette_uses_agg_off_white_for_light_and_dark_slate_for_dark_figures() {
        let light_fig = sample_2d_figure();
        let light_pal = crate::app::hud_palette_for_spec(&light_fig);
        assert_ne!(
            light_pal.canvas_bg, 0xFFFFFF,
            "light viewer surround should use soft off-white, not harsh pure white"
        );
        assert!(
            light_pal.canvas_bg == 0xF0F0F0 || light_pal.canvas_bg == 0xF2F2F2,
            "expected Agg off-white surround, got {:#08X}",
            light_pal.canvas_bg
        );
        assert_eq!(light_pal.bar_bg, 0xF5F5F5);
        assert_eq!(light_pal.bar_border, 0xDCDCDC);
        assert_eq!(light_pal.btn_bg, 0xFAFAFA);
        assert_eq!(light_pal.btn_hover, 0xEAEAEA);
        assert_eq!(light_pal.btn_active, 0xDFDFDF);
        assert_eq!(light_pal.btn_border, 0xCCCCCC);
        assert_eq!(light_pal.frame_border, 0xD4D8DF);

        let mut dark_fig = sample_2d_figure();
        dark_fig.theme.figure_facecolor = Color::from_hex("#0F172A").unwrap();
        let dark_pal = crate::app::hud_palette_for_spec(&dark_fig);
        assert_eq!(dark_pal.canvas_bg, 0x0F172A);
        assert_eq!(dark_pal.bar_bg, 0x111827);
        assert_eq!(dark_pal.frame_border, 0x2D3748);
    }

    #[test]
    fn viewer_state_replace_spec_updates_series_layout_and_clears_stale_state() {
        let fig1 = sample_2d_figure();
        let mut state = ViewerState::new(fig1).unwrap();
        assert_eq!(state.current_spec.axes[0].series.len(), 1);

        // Build up zoom history and hover/cursor state before hot-reload
        let pb = state.layout.axes[0].plot_box;
        assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.5));
        state.update_cursor(pb.center_x(), pb.center_y());
        assert!(state.can_undo());
        assert!(state.cursor_readout().is_some());

        // Construct updated spec with an additional series and new bounds
        let mut fig2 = sample_2d_figure();
        fig2.add_line(
            0,
            vec![0.0, 5.0, 10.0, 20.0],
            vec![0.0, 10.0, 5.0, 25.0],
            Some("Updated Signal"),
        )
        .unwrap();
        fig2.axes_mut(0)
            .unwrap()
            .set_xlim(0.0, 20.0)
            .set_ylim(0.0, 25.0);

        state
            .replace_spec(fig2.clone())
            .expect("replace_spec should succeed");

        assert_eq!(state.current_spec.axes[0].series.len(), 2);
        assert_eq!(state.original_spec.axes[0].series.len(), 2);
        assert_eq!(state.current_spec, fig2);
        assert_eq!(state.layout.axes[0].x_bounds, (0.0, 20.0));
        assert_eq!(state.layout.axes[0].y_bounds, (0.0, 25.0));
        assert_eq!(state.cursor_readout(), None);
        assert_eq!(state.hovered_point(), None);
        assert!(!state.can_undo());
        assert!(!state.can_redo());
        assert_eq!(state.status_message(), Some("Live updated"));
    }
}
