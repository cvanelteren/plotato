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
}
