//! Cartesian 2D streamline field (`StreamPlot`) tessellation adapter.

use plotato_core::marks::{
    Ink, MarkSink, PROFILE_DEFAULT, Profile, Role, ShapeStyle, StreamDialect, StreamPlotMark,
    StrokeJoin, lower_streamplot,
};
use plotato_core::{ColorNorm, CoreError, FigureSpec};
use plotato_style::{Color, Colormap, LineStyle, MarkerShape, Theme};

use crate::WgpuError;
use crate::tessellate::{DataMapper2D, MeshBuilder2D, color_to_arr, resolve_cmap};

struct StreamMeshSink<'a, 'm> {
    b2: &'a mut MeshBuilder2D,
    mapper: &'a DataMapper2D<'m>,
}

impl MarkSink for StreamMeshSink<'_, '_> {
    type S = f64;

    const PROFILE: Profile = Profile {
        stream_dialect: StreamDialect::Wgpu,
        ..PROFILE_DEFAULT
    };

    fn map(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        self.mapper.map_point(x, y)
    }

    fn map_x(&self, x: f64) -> Option<f64> {
        let v = self.mapper.map_x(x);
        v.is_finite().then_some(v)
    }

    fn map_y(&self, y: f64) -> Option<f64> {
        let v = self.mapper.map_y(y);
        v.is_finite().then_some(v)
    }

    fn axis_x(&self, frac: f64) -> f64 {
        self.mapper.plot_box.x + frac * self.mapper.plot_box.width
    }

    fn axis_y(&self, frac: f64) -> f64 {
        self.mapper.plot_box.y + (1.0 - frac) * self.mapper.plot_box.height
    }

    fn resolve_colormap(&self, spec: &FigureSpec, name: &str) -> Result<Colormap, CoreError> {
        Ok(resolve_cmap(spec, name))
    }

    fn len(&self, pt: f64) -> f64 {
        pt
    }

    fn data_line(&mut self, _: &[f64], _: &[f64], _: Ink) {}

    fn segment(&mut self, _: Role, a: (f64, f64), b: (f64, f64), ink: Ink) {
        self.b2.push_line_segment(
            a.0,
            a.1,
            b.0,
            b.1,
            ink.width_pt,
            color_to_arr(ink.color, ink.alpha),
        );
    }

    fn marker(
        &mut self,
        _: MarkerShape,
        _: (f64, f64),
        _: f64,
        _: Color,
        _: Option<(Color, f64)>,
        _: f32,
    ) {
    }
    fn hatched_rect(&mut self, _: [f64; 4], _: ShapeStyle) {}
    fn band(&mut self, _: &[(f64, f64)], _: &[(f64, f64)], _: ShapeStyle) {}
    fn polygon(&mut self, pts: &[(f64, f64)], style: ShapeStyle, _: StrokeJoin) {
        self.b2
            .push_convex_poly(pts, color_to_arr(style.fill, style.alpha));
    }
    fn ellipse(&mut self, _: (f64, f64), _: f64, _: f64, _: ShapeStyle) {}
    fn ref_line(&mut self, _: (f64, f64), _: (f64, f64), _: Ink, _: LineStyle) {}

    fn solid_polyline(&mut self, pts: &[(f64, f64)], ink: Ink) {
        self.b2
            .push_solid_polyline(pts, ink.width_pt, color_to_arr(ink.color, ink.alpha));
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn tessellate_streamplot(
    b2: &mut MeshBuilder2D,
    spec: &FigureSpec,
    x: &[f64],
    y: &[f64],
    u: &[f64],
    v: &[f64],
    nrows: usize,
    ncols: usize,
    density: f64,
    color: Option<Color>,
    colormap: Option<&str>,
    linewidth: f64,
    arrow_size: f64,
    alpha: f32,
    vmin: Option<f64>,
    vmax: Option<f64>,
    linewidth_range: Option<(f64, f64)>,
    linewidth_field: Option<&[f64]>,
    norm: &ColorNorm,
    mapper: &DataMapper2D<'_>,
    theme: &Theme,
) -> Result<(), WgpuError> {
    let mut sink = StreamMeshSink { b2, mapper };
    lower_streamplot(
        &StreamPlotMark {
            x,
            y,
            u,
            v,
            nrows,
            ncols,
            density,
            color,
            colormap,
            linewidth,
            arrow_size,
            alpha,
            vmin,
            vmax,
            linewidth_range,
            linewidth_field,
        },
        spec,
        norm,
        theme,
        &mut sink,
    )
    .map_err(|e| WgpuError::Device(e.to_string()))
}
