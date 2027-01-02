use super::super::*;

impl SeriesSpec {
    /// Return the series legend label, if one was specified.
    pub fn label(&self) -> Option<&str> {
        match self {
            Self::Line { label, .. }
            | Self::Scatter { label, .. }
            | Self::Bar { label, .. }
            | Self::Histogram { label, .. }
            | Self::BoxPlot { label, .. }
            | Self::ViolinPlot { label, .. }
            | Self::FillBetween { label, .. }
            | Self::ErrorBar { label, .. }
            | Self::Image { label, .. }
            | Self::GeoRaster { label, .. }
            | Self::QuadMesh { label, .. }
            | Self::GeoMesh { label, .. }
            | Self::Contour { label, .. }
            | Self::Quiver { label, .. }
            | Self::Surface3D { label, .. }
            | Self::Scatter3D { label, .. }
            | Self::Line3D { label, .. }
            | Self::Mesh3D { label, .. }
            | Self::HexBin { label, .. }
            | Self::Stem { label, .. }
            | Self::StreamPlot { label, .. }
            | Self::Barbs { label, .. }
            | Self::TriColor { label, .. }
            | Self::TriContour { label, .. }
            | Self::DisplayList { label, .. } => label.as_deref(),
            Self::Layer(l) => l.label(),
            Self::Pie { .. } => None,
        }
    }

    /// Construct an automatic [`LegendEntry`] representing this series, if labeled.
    pub fn legend_entry(&self) -> Option<LegendEntry> {
        let label = self.label()?.to_string();
        match self {
            Self::Line {
                color,
                linewidth,
                linestyle,
                marker,
                markersize,
                markerfacecolor,
                markeredgecolor,
                markeredgewidth,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: *linestyle,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: *markeredgecolor,
                markerfacecolor: *markerfacecolor,
                markeredgewidth: *markeredgewidth,
                hatch: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Scatter {
                color,
                marker,
                sizes,
                edgecolor,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker { marker: *marker },
                markersize: sizes
                    .first()
                    .copied()
                    .filter(|s| s.is_finite() && *s > 0.0)
                    .map(f64::sqrt),
                edgecolor: *edgecolor,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Bar {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::Histogram {
                color,
                edgecolor,
                hatch,
                ..
            }
            | Self::FillBetween {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: *edgecolor,
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::BoxPlot {
                color,
                edgecolor,
                hatch,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: if hatch.is_none() { None } else { Some(*hatch) },
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::ViolinPlot {
                color, edgecolor, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: Some(*edgecolor),
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::ErrorBar {
                color,
                linewidth,
                marker,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: *marker,
                },
                markersize: if *marker != MarkerShape::None {
                    Some(*markersize)
                } else {
                    None
                },
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Stem {
                line_color,
                linewidth,
                markersize,
                ..
            } => Some(LegendEntry {
                label,
                color: *line_color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
                    linestyle: LineStyle::Solid,
                    marker: MarkerShape::Circle,
                },
                markersize: Some(*markersize),
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::StreamPlot {
                color,
                colormap,
                linewidth,
                ..
            } => {
                let resolved_color = color.unwrap_or_else(|| {
                    colormap
                        .as_deref()
                        .and_then(|name| Colormap::by_name(name).ok())
                        .map(|cm| cm.sample(0.5))
                        .unwrap_or(Color::BLACK)
                });
                Some(LegendEntry {
                    label,
                    color: resolved_color,
                    kind: LegendSwatchKind::Line {
                        linewidth: *linewidth,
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
                })
            }
            Self::Quiver {
                color, linewidth, ..
            }
            | Self::Line3D {
                color, linewidth, ..
            }
            | Self::Barbs {
                color, linewidth, ..
            } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Line {
                    linewidth: *linewidth,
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
            }),
            Self::Scatter3D { color, .. } => Some(LegendEntry {
                label,
                color: *color,
                kind: LegendSwatchKind::Marker {
                    marker: MarkerShape::Circle,
                },
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::Mesh3D { face_color, .. } => Some(LegendEntry {
                label,
                color: *face_color,
                kind: LegendSwatchKind::Patch,
                markersize: None,
                edgecolor: None,
                hatch: None,
                markerfacecolor: None,
                markeredgewidth: None,
                text_color: None,
                entry_id: None,
                source: None,
            }),
            Self::GeoRaster { colormap, .. } => {
                if label.trim().is_empty() {
                    return None;
                }
                let color = Colormap::by_name(colormap)
                    .map(|cm| cm.sample(0.65))
                    .unwrap_or(Color::from_rgba8(0x21, 0x91, 0x8c, 255));
                Some(LegendEntry {
                    label,
                    color,
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                    text_color: None,
                    entry_id: None,
                    source: None,
                })
            }
            Self::DisplayList { legend_color, .. } => {
                if label.trim().is_empty() {
                    return None;
                }
                Some(LegendEntry {
                    label,
                    color: legend_color.unwrap_or(Color::BLACK),
                    kind: LegendSwatchKind::Patch,
                    markersize: None,
                    edgecolor: None,
                    hatch: None,
                    markerfacecolor: None,
                    markeredgewidth: None,
                    text_color: None,
                    entry_id: None,
                    source: None,
                })
            }
            Self::Layer(l) => l.legend_entry(),
            Self::Image { .. }
            | Self::QuadMesh { .. }
            | Self::GeoMesh { .. }
            | Self::Contour { .. }
            | Self::Surface3D { .. }
            | Self::HexBin { .. }
            | Self::Pie { .. }
            | Self::TriColor { .. }
            | Self::TriContour { .. } => None,
        }
    }

    /// Return the inner [`crate::LayerSpec`] when this series is a unified [`SeriesSpec::Layer`].
    #[inline]
    pub fn as_layer(&self) -> Option<&crate::LayerSpec> {
        match self {
            Self::Layer(l) => Some(l.as_ref()),
            _ => None,
        }
    }

    /// Return `true` when this series is a [`SeriesSpec::Pie`].
    #[inline]
    pub fn is_pie(&self) -> bool {
        matches!(self, Self::Pie { .. })
    }

    /// Return `true` when this series is a 2D image or mesh raster backdrop
    /// (`Image`, `GeoRaster`, `QuadMesh`, or `GeoMesh`).
    #[inline]
    pub fn is_raster_backdrop(&self) -> bool {
        matches!(
            self,
            Self::Image { .. }
                | Self::GeoRaster { .. }
                | Self::QuadMesh { .. }
                | Self::GeoMesh { .. }
        )
    }

    /// Return `true` when this series is a filled background raster or contour field.
    #[inline]
    pub fn is_filled_raster_or_contour(&self) -> bool {
        self.is_raster_backdrop() || matches!(self, Self::Contour { filled: true, .. })
    }

    /// Return `true` when this series is a [`SeriesSpec::DisplayList`] with `clip_on == false`.
    #[inline]
    pub fn is_unclipped_display_list(&self) -> bool {
        matches!(self, Self::DisplayList { display_list, .. } if !display_list.clip_on)
    }

    /// Borrow `(display_list, zorder)` when this series is an unclipped [`SeriesSpec::DisplayList`].
    #[inline]
    pub fn as_unclipped_display_list(&self) -> Option<(&crate::display_list::DisplayList, i32)> {
        match self {
            Self::DisplayList {
                display_list,
                zorder,
                ..
            } if !display_list.clip_on => Some((display_list, *zorder)),
            _ => None,
        }
    }

    /// Return `(x, y, color, alpha)` when this series is a 2D [`SeriesSpec::Line`].
    #[inline]
    pub fn as_line_xy_color(&self) -> Option<(&[f64], &[f64], Color, f32)> {
        match self {
            Self::Line {
                x, y, color, alpha, ..
            } => Some((x, y, *color, *alpha)),
            _ => None,
        }
    }

    /// Borrow 2D scatter payload fields when this series is a [`SeriesSpec::Scatter`].
    #[inline]
    pub fn as_scatter_view(&self) -> Option<ScatterView<'_>> {
        match self {
            Self::Scatter {
                x,
                y,
                sizes,
                color,
                c_values,
                colormap,
                vmin,
                vmax,
                alpha,
                ..
            } => Some(ScatterView {
                x,
                y,
                sizes,
                color: *color,
                c_values: c_values.as_deref(),
                colormap: colormap.as_deref(),
                vmin: *vmin,
                vmax: *vmax,
                alpha: *alpha,
            }),
            _ => None,
        }
    }
}

/// Borrowed view of 2D scatter payload fields shared across custom scatter renderers.
#[derive(Debug, Clone, Copy)]
pub struct ScatterView<'a> {
    /// X coordinates (or longitudes on spherical projections).
    pub x: &'a [f64],
    /// Y coordinates (or latitudes on spherical projections).
    pub y: &'a [f64],
    /// Per-point marker areas in `pt^2`.
    pub sizes: &'a [f64],
    /// Fallback solid marker color.
    pub color: Color,
    /// Optional per-point scalar color values.
    pub c_values: Option<&'a [f64]>,
    /// Optional colormap override name.
    pub colormap: Option<&'a str>,
    /// Optional lower color-normalization bound.
    pub vmin: Option<f64>,
    /// Optional upper color-normalization bound.
    pub vmax: Option<f64>,
    /// Series opacity multiplier.
    pub alpha: f32,
}

impl crate::AxesSpec {
    /// Return `true` when the axes has at least one series and all of them are [`SeriesSpec::Pie`].
    #[inline]
    pub fn is_pie_only(&self) -> bool {
        !self.series.is_empty() && self.series.iter().all(SeriesSpec::is_pie)
    }

    /// Return `true` when the axes contains at least one [`SeriesSpec::Layer`].
    #[inline]
    pub fn has_layer_series(&self) -> bool {
        self.series.iter().any(|s| s.as_layer().is_some())
    }

    /// Return `true` when the axes contains a 2D image or mesh raster backdrop series.
    #[inline]
    pub fn has_raster_backdrop(&self) -> bool {
        self.series.iter().any(SeriesSpec::is_raster_backdrop)
    }

    /// Maximum z-order (`<= 1`) among background raster or filled-contour series, if any.
    #[inline]
    pub fn max_bg_raster_zorder(&self) -> Option<i32> {
        self.series
            .iter()
            .filter(|s| {
                s.is_filled_raster_or_contour() && crate::render_math::series_zorder(s) <= 1
            })
            .map(crate::render_math::series_zorder)
            .max()
    }
}
