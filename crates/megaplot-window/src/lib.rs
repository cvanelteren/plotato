//! Interactive native desktop figure viewer for MegaPlot powered by Zed's standalone `gpui 0.3`.

pub mod app;
pub mod state;

use megaplot_core::FigureSpec;
use thiserror::Error;

pub use app::FigureView;
pub use state::ViewerState;

#[derive(Debug, Error)]
pub enum WindowError {
    #[error("layout error: {0}")]
    Layout(#[from] megaplot_layout::LayoutError),
    #[error("gpu render error: {0}")]
    Gpu(#[from] megaplot_render_wgpu::WgpuError),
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
    use crate::app::rgba_to_render_image;
    use megaplot_core::{AxesProjection, Camera3D, ScaleKind, SeriesSpec};
    use megaplot_style::Color;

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
        assert!(readout.contains("x=5.0000"), "unexpected readout: {readout}");
        assert!(readout.contains("y=5.0000"), "unexpected readout: {readout}");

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

        // Orbit & zoom 3D axes
        assert!(state.drag(pb0.center_x(), pb0.center_y(), 20.0, 10.0));
        assert!(state.zoom_at(pb0.center_x(), pb0.center_y(), 0.8));
        if let AxesProjection::ThreeD(cam) = &state.current_spec.axes[0].projection {
            assert!((cam.azim_deg - (-57.0)).abs() < 1e-6);
            assert!((cam.elev_deg - 31.0).abs() < 1e-6);
            assert!((cam.distance - 2.0).abs() < 1e-6);
        } else {
            panic!("expected ThreeD projection");
        }

        // Orbit & zoom Globe3D axes
        assert!(state.drag(pb1.center_x(), pb1.center_y(), -15.0, -5.0));
        assert!(state.zoom_at(pb1.center_x(), pb1.center_y(), 1.25));
        if let AxesProjection::Globe3D { camera, .. } = &state.current_spec.axes[1].projection {
            assert!((camera.azim_deg - 19.0).abs() < 1e-6);
            assert!((camera.elev_deg - 17.0).abs() < 1e-6);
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

        // Verify RGBA -> BGRA swizzle into gpui::RenderImage
        let red_rgba = megaplot_render_wgpu::RgbaImage {
            width: 1,
            height: 1,
            pixels: vec![220, 40, 15, 255],
        };
        let render_img = rgba_to_render_image(red_rgba).unwrap();
        assert_eq!(render_img.as_bytes(0).unwrap(), &[15, 40, 220, 255]);

        // Export to all 6 supported formats in temp_dir
        let tmp = std::env::temp_dir().join(format!("megaplot_window_test_{}", std::process::id()));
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
        let (cx, cy, outer_r) = megaplot_render_wgpu::taylor_circle_geometry(pb, 1);
        // Point at r_std = 1.0, corr = 0.8 -> x_data = 0.8, y_data = 0.6
        let px = cx + (0.8 / 2.0) * outer_r;
        let py = cy - (0.6 / 2.0) * outer_r;
        state.update_cursor(px, py);
        let readout = state.cursor_readout.as_deref().unwrap();
        assert!(readout.contains("r (std)=1") && readout.contains("corr=0.800"), "got: {readout}");
        assert!(!state.drag(pb.center_x(), pb.center_y(), 10.0, 5.0));
        assert!(!state.zoom_at(pb.center_x(), pb.center_y(), 0.8));
    }

    #[test]
    fn viewer_state_new_scales_zoom_and_pan_clamping() {
        // 1. Logit clamped inside (1e-6, 1 - 1e-6)
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![0.1, 0.5, 0.9], vec![0.1, 0.5, 0.9], None).unwrap();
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
            assert!(state.drag(pb.center_x(), pb.center_y(), pb.width * 2.0, -pb.height * 2.0));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!(px0 >= 1e-6 && px1 <= 1.0 - 1e-6 && px1 > px0);
        }

        // 2. Inverse kept > 0
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![1.0, 5.0, 10.0], vec![1.0, 5.0, 10.0], None).unwrap();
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
            fig.add_line(0, vec![-60.0, 0.0, 60.0], vec![-60.0, 0.0, 60.0], None).unwrap();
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
            assert!(state.drag(pb.center_x(), pb.center_y(), pb.width * 0.25, pb.height * 0.25));
            let (px0, px1) = state.current_spec.axes[0].config.xlim.unwrap();
            let (py0, py1) = state.current_spec.axes[0].config.ylim.unwrap();
            assert!(px0 >= -90.0 && px1 <= 90.0 && px1 > px0);
            assert!(py0 >= -85.0 && py1 <= 85.0 && py1 > py0);
        }

        // 4. Power uses scale_forward / scale_inverse
        {
            let mut fig = FigureSpec::subplots(1, 1);
            fig.add_line(0, vec![-16.0, 0.0, 16.0], vec![0.0, 4.0, 16.0], None).unwrap();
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
            assert!(readout.contains("x=0.0000") && readout.contains("y=4.0000"), "got: {readout}");

            assert!(state.zoom_at(pb.center_x(), pb.center_y(), 0.5));
            let (x0, x1) = state.current_spec.axes[0].config.xlim.unwrap();
            assert!((x0 + 4.0).abs() < 1e-6 && (x1 - 4.0).abs() < 1e-6, "got ({x0}, {x1})");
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
}
