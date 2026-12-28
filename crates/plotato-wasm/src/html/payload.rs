use super::interactive::InteractiveHtmlMeta;
use plotato_core::{Camera3D, ScaleKind, Side};
use plotato_layout::Rect;
use plotato_style::Color;
use serde::Serialize;

/// Stack-allocated `#rrggbb` SVG hex color with zero heap allocation on creation or serialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct HexColor([u8; 7]);

impl HexColor {
    #[inline]
    pub(super) fn from_color(c: Color) -> Self {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let [r, g, b, _] = c.to_rgba8();
        Self([
            b'#',
            HEX[(r >> 4) as usize],
            HEX[(r & 0x0f) as usize],
            HEX[(g >> 4) as usize],
            HEX[(g & 0x0f) as usize],
            HEX[(b >> 4) as usize],
            HEX[(b & 0x0f) as usize],
        ])
    }

    #[inline]
    pub(super) const fn white() -> Self {
        Self(*b"#ffffff")
    }

    #[inline]
    pub(super) fn as_str(&self) -> &str {
        std::str::from_utf8(&self.0).unwrap_or("#000000")
    }
}

impl Serialize for HexColor {
    #[inline]
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(self.as_str())
    }
}

pub(super) const MAX_HOVER_POINTS: usize = 2000;
pub(super) const MAX_SURFACE_CELLS: usize = 10_000;
pub(super) const MAX_SCATTER_3D_POINTS: usize = 5000;
pub(super) const MAX_MESH_3D_TRIS: usize = 12_000;
pub(super) const MAX_LINE_3D_POINTS: usize = 10_000;

#[derive(Debug, Serialize)]
pub(super) struct InteractionPayload<'a> {
    pub(super) container_id: &'a str,
    pub(super) figure_width_pt: f64,
    pub(super) figure_height_pt: f64,
    pub(super) figure_facecolor: HexColor,
    pub(super) linked_brush: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub(super) adaptive_theme: bool,
    pub(super) axes: Vec<AxesMeta>,
    pub(super) legends: Vec<LegendMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) interactive: Option<InteractiveHtmlMeta<'a>>,
}

impl InteractionPayload<'_> {
    /// Conservative pre-reservation byte estimate for JSON serialization.
    pub(super) fn estimate_json_bytes(&self) -> usize {
        fn ax_est(a: &AxesMeta) -> usize {
            let mut n = 512usize;
            for s in &a.series_2d {
                n += 96 + s.points.len() * 32;
                if let Some(ref pi) = s.point_indices {
                    n += pi.len() * 7;
                }
            }
            for s in &a.series_3d {
                match &s.data {
                    Series3DKind::Surface {
                        vertices, quads, ..
                    } => {
                        n += vertices.len() * 32 + quads.len() * 44;
                    }
                    Series3DKind::Mesh { vertices, tris } => {
                        n += vertices.len() * 32 + tris.len() * 40;
                    }
                    Series3DKind::Scatter { points, .. } => {
                        n += points.len() * 56;
                    }
                    Series3DKind::Line {
                        points, segments, ..
                    } => {
                        n += points.len() * 32 + segments.len() * 14;
                    }
                }
            }
            for p in &a.panels {
                n += ax_est(p);
            }
            for i in &a.insets {
                n += ax_est(i);
            }
            n
        }
        let mut total = 1024usize;
        for a in &self.axes {
            total += ax_est(a);
        }
        if let Some(ref inter) = self.interactive {
            for tr in &inter.tracks {
                match tr {
                    super::interactive::CompiledHtmlTrack::NumericDelta { stops, .. } => {
                        for st in stops {
                            total += 64;
                            for sd in &st.series {
                                let pts = sd.x.map_or(0, <[_]>::len)
                                    + sd.y.map_or(0, <[_]>::len)
                                    + sd.sizes.map_or(0, <[_]>::len)
                                    + sd.heights.map_or(0, <[_]>::len);
                                total += 96 + pts * 20;
                            }
                        }
                    }
                    super::interactive::CompiledHtmlTrack::SvgLayerSnapshots {
                        snapshots, ..
                    } => {
                        for snap in snapshots {
                            total += snap.len() + 64;
                        }
                    }
                }
            }
        }
        total
    }
}

#[derive(Debug, Serialize)]
pub(super) struct RectMeta {
    pub(super) x: f64,
    pub(super) y: f64,
    pub(super) width: f64,
    pub(super) height: f64,
}

impl From<Rect> for RectMeta {
    fn from(r: Rect) -> Self {
        Self {
            x: r.x,
            y: r.y,
            width: r.width,
            height: r.height,
        }
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum ScaleMeta {
    Linear,
    Log {
        base: f64,
    },
    Symlog {
        linthresh: f64,
        linscale: f64,
        base: f64,
    },
    Categorical {
        labels: Vec<String>,
    },
    #[serde(rename = "datetime")]
    DateTime,
    Logit,
    Power {
        gamma: f64,
        inverse: bool,
    },
    Inverse,
    SineLat,
    MercatorLat {
        thresh: f64,
    },
    Exp {
        a: f64,
        b: f64,
        c: f64,
        inverse: bool,
    },
    Cutoff {
        ts: Vec<f64>,
        pre: f64,
        segs: Vec<f64>,
        post: f64,
        ys: Vec<f64>,
    },
    Asinh {
        linear_width: f64,
    },
    Logicle {
        t: f64,
        w: f64,
        m: f64,
        a: f64,
    },
}

fn build_cutoff_meta(thresholds: &[f64], scales: &[f64]) -> ScaleMeta {
    let mut ts: Vec<f64> = thresholds
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    if ts.is_empty() {
        return ScaleMeta::Cutoff {
            ts: Vec::new(),
            pre: 1.0,
            segs: Vec::new(),
            post: 1.0,
            ys: Vec::new(),
        };
    }
    if !ts.windows(2).all(|w| w[0] <= w[1]) {
        ts.sort_by(|a, b| a.total_cmp(b));
    }
    let m = ts.len();
    let finite_pos = |s: f64| if s.is_finite() && s > 0.0 { s } else { 1.0 };
    let seg_slope = |s: f64| {
        if s.is_infinite() {
            0.0
        } else if s.is_finite() && s > 0.0 {
            s
        } else {
            1.0
        }
    };
    let (pre, segs, post): (f64, Vec<f64>, f64) = if scales.len() == m + 1 {
        (
            finite_pos(scales[0]),
            (0..m.saturating_sub(1))
                .map(|i| seg_slope(scales[i + 1]))
                .collect(),
            finite_pos(scales[m]),
        )
    } else {
        (
            1.0,
            (0..m.saturating_sub(1))
                .map(|i| seg_slope(scales.get(i).copied().unwrap_or(1.0)))
                .collect(),
            finite_pos(scales.get(m.saturating_sub(1)).copied().unwrap_or(1.0)),
        )
    };
    let mut ys = Vec::with_capacity(m);
    ys.push(ts[0]);
    for i in 0..m.saturating_sub(1) {
        let prev = ys[i];
        ys.push(prev + (ts[i + 1] - ts[i]) * segs[i]);
    }
    ScaleMeta::Cutoff {
        ts,
        pre,
        segs,
        post,
        ys,
    }
}

impl From<&ScaleKind> for ScaleMeta {
    fn from(s: &ScaleKind) -> Self {
        match s {
            ScaleKind::Linear => Self::Linear,
            ScaleKind::Log { base } => Self::Log { base: *base },
            ScaleKind::Symlog {
                linthresh,
                linscale,
                base,
            } => Self::Symlog {
                linthresh: *linthresh,
                linscale: *linscale,
                base: *base,
            },
            ScaleKind::Categorical(labels) => Self::Categorical {
                labels: labels.clone(),
            },
            ScaleKind::DateTime => Self::DateTime,
            ScaleKind::Logit => Self::Logit,
            ScaleKind::Power { gamma, inverse } => Self::Power {
                gamma: *gamma,
                inverse: *inverse,
            },
            ScaleKind::Inverse => Self::Inverse,
            ScaleKind::SineLat => Self::SineLat,
            ScaleKind::MercatorLat { thresh } => Self::MercatorLat { thresh: *thresh },
            ScaleKind::Exp { a, b, c, inverse } => Self::Exp {
                a: *a,
                b: *b,
                c: *c,
                inverse: *inverse,
            },
            ScaleKind::Cutoff { thresholds, scales } => build_cutoff_meta(thresholds, scales),
            ScaleKind::Asinh { linear_width } => Self::Asinh {
                linear_width: *linear_width,
            },
            ScaleKind::Logicle { t, w, m, a } => Self::Logicle {
                t: *t,
                w: *w,
                m: *m,
                a: *a,
            },
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct CameraMeta {
    pub(super) elev_deg: f64,
    pub(super) azim_deg: f64,
    pub(super) distance: f64,
    pub(super) fov_deg: f64,
    pub(super) orthographic: bool,
}

impl From<&Camera3D> for CameraMeta {
    fn from(c: &Camera3D) -> Self {
        Self {
            elev_deg: c.elev_deg,
            azim_deg: c.azim_deg,
            distance: c.distance,
            fov_deg: c.fov_deg,
            orthographic: c.orthographic,
        }
    }
}

#[derive(Debug, Serialize)]
pub(super) struct SeriesHoverMeta {
    pub(super) series_idx: usize,
    pub(super) label: Option<String>,
    pub(super) color: HexColor,
    pub(super) points: Vec<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) lonlat: Option<Vec<[f64; 2]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) point_indices: Option<Vec<usize>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) total_points: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) orig_len: Option<usize>,
}

#[derive(Debug, Serialize)]
pub(super) struct TickEntryMeta {
    pub(super) norm: f32,
    pub(super) label: String,
}

#[derive(Debug, Serialize)]
pub(super) struct Ticks3DMeta {
    pub(super) x: Vec<TickEntryMeta>,
    pub(super) y: Vec<TickEntryMeta>,
    pub(super) z: Vec<TickEntryMeta>,
    pub(super) xlabel: Option<String>,
    pub(super) ylabel: Option<String>,
    pub(super) zlabel: Option<String>,
    pub(super) facecolor: HexColor,
    pub(super) edgecolor: HexColor,
    pub(super) grid_color: HexColor,
    pub(super) grid_alpha: f32,
}

#[derive(Debug, Serialize)]
pub(super) struct Quad3DMeta {
    pub(super) i: [u32; 4],
    pub(super) c: HexColor,
}

#[derive(Debug, Serialize)]
pub(super) struct Tri3DMeta {
    pub(super) i: [u32; 3],
    pub(super) c: HexColor,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum Series3DKind {
    Surface {
        vertices: Vec<[f32; 3]>,
        quads: Vec<Quad3DMeta>,
        wireframe: bool,
    },
    Mesh {
        vertices: Vec<[f32; 3]>,
        tris: Vec<Tri3DMeta>,
    },
    Scatter {
        points: Vec<[f32; 3]>,
        radii: Vec<f32>,
        colors: Vec<HexColor>,
    },
    Line {
        points: Vec<[f32; 3]>,
        segments: Vec<[u32; 2]>,
        color: HexColor,
        linewidth: f64,
    },
}

#[inline]
fn is_false(b: &bool) -> bool {
    !*b
}

#[derive(Debug, Clone, Copy, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum ProjectionKindMeta {
    Cartesian,
    Polar,
    Geo,
    Taylor,
    ThreeD,
    Globe3d,
}

#[derive(Debug, Serialize)]
pub(super) struct GeoAxesMeta {
    pub(super) projection_name: String,
    pub(super) center_lon: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) center_lat: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) lonlim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) latlim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) boundinglat: Option<f64>,
    pub(super) dms: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct TaylorAxesMeta {
    pub(super) quadrant: u8,
    pub(super) std_max: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ref_std: Option<f64>,
    pub(super) show_rmsd: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) theta_unit: Option<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct TwinAxisMeta {
    pub(super) axes_id: usize,
    pub(super) bounds: [f64; 2],
    pub(super) scale: ScaleMeta,
    pub(super) invert: bool,
    pub(super) label: Option<String>,
    pub(super) series_2d: Vec<SeriesHoverMeta>,
}

#[derive(Debug, Serialize)]
pub(super) struct SecondaryAxisMeta {
    pub(super) side: Side,
    pub(super) ticks: Vec<(f64, String)>,
    pub(super) label: Option<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct Series3DMeta {
    pub(super) series_idx: usize,
    pub(super) alpha: f32,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) basemap: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) cull_backface: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) hemisphere_cull: bool,
    #[serde(flatten)]
    pub(super) data: Series3DKind,
}

#[derive(Debug, Serialize)]
pub(super) struct TickGeomMeta {
    pub(super) x_tick_y: f64,
    pub(super) y_tick_x: f64,
    pub(super) x_tick_len: f64,
    pub(super) y_tick_len: f64,
    pub(super) x_tick_width: f64,
    pub(super) y_tick_width: f64,
    pub(super) x_tick_dir: &'static str,
    pub(super) y_tick_dir: &'static str,
    pub(super) tick_pad: f64,
    pub(super) tick_rotation_x: f64,
    pub(super) tick_rotation_y: f64,
    pub(super) grid_x: bool,
    pub(super) grid_y: bool,
    pub(super) grid_color: HexColor,
    pub(super) grid_alpha: f32,
    pub(super) grid_linewidth: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) grid_dasharray: Option<String>,
}

#[derive(Debug, Serialize)]
pub(super) struct AxesMeta {
    pub(super) axes_id: usize,
    pub(super) projection: ProjectionKindMeta,
    pub(super) plot_box: RectMeta,
    pub(super) x_bounds: [f64; 2],
    pub(super) y_bounds: [f64; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) z_bounds: Option<[f64; 2]>,
    pub(super) xscale: ScaleMeta,
    pub(super) yscale: ScaleMeta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) x_date_fmt: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) y_date_fmt: Option<String>,
    pub(super) x_tz_offset: i32,
    pub(super) y_tz_offset: i32,
    #[serde(flatten)]
    pub(super) tick_ink: TickInkMeta,
    pub(super) x_tick_font_size: f64,
    pub(super) y_tick_font_size: f64,
    pub(super) x_tick_font_family: String,
    pub(super) x_tick_side: &'static str,
    pub(super) y_tick_side: &'static str,
    pub(super) show_x_ticklabels: bool,
    pub(super) show_y_ticklabels: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) dynamic_ticks: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) tick_geom: Option<TickGeomMeta>,
    pub(super) invert_x: bool,
    pub(super) invert_y: bool,
    pub(super) is_3d: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) is_globe: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) camera: Option<CameraMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) geo: Option<GeoAxesMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) taylor: Option<TaylorAxesMeta>,
    pub(super) series_2d: Vec<SeriesHoverMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ticks_3d: Option<Ticks3DMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) series_3d: Vec<Series3DMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) twin_x: Option<TwinAxisMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) twin_y: Option<TwinAxisMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) panels: Vec<AxesMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) insets: Vec<AxesMeta>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) secondary_axes: Vec<SecondaryAxisMeta>,
}

#[derive(Debug, Serialize)]
pub(super) struct SeriesTargetMeta {
    pub(super) axes_id: usize,
    pub(super) series_idx: usize,
}

#[derive(Debug, Serialize)]
pub(super) struct LegendItemMeta {
    pub(super) item_idx: usize,
    pub(super) label: String,
    pub(super) color: HexColor,
    pub(super) targets: Vec<SeriesTargetMeta>,
}

#[derive(Debug, Serialize)]
pub(super) struct LegendMeta {
    pub(super) legend_idx: usize,
    pub(super) items: Vec<LegendItemMeta>,
}

/// Resolved tick mark / tick label colors (matching the static SVG resolver) plus the
/// per-axis adaptive chrome decisions shared with `plotato_export_svg::chrome`, so ticks
/// regenerated on zoom/pan keep exact explicit colors and never adapt on insets or on the
/// axes face.
#[derive(Debug, Clone, Copy, Serialize)]
pub(super) struct TickInkMeta {
    pub(super) x_tick_color: HexColor,
    pub(super) y_tick_color: HexColor,
    pub(super) x_tick_label_color: HexColor,
    pub(super) y_tick_label_color: HexColor,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) adaptive_x_ticks: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) adaptive_x_labels: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) adaptive_y_ticks: bool,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) adaptive_y_labels: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlPlaybackMeta {
    pub(super) fps: f64,
    pub(super) loop_mode: &'static str,
    pub(super) autoplay: bool,
}

#[derive(Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(super) enum HtmlControlAction {
    SeriesVisibility {
        axes_id: usize,
        series_indices: Vec<usize>,
        #[serde(skip_serializing_if = "is_false")]
        invert: bool,
    },
    CameraPreset {
        axes_id: usize,
        presets: std::collections::BTreeMap<String, CameraMeta>,
    },
    Track {
        track_id: String,
        interpolate: bool,
    },
}

#[derive(Debug, Default, Serialize)]
pub(super) struct HtmlControlMeta {
    pub(super) kind: &'static str,
    pub(super) id: String,
    pub(super) label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) min: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) max: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) step: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) value: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) unit: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) format: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) play: Option<HtmlPlaybackMeta>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) options: Option<Vec<plotato_core::DropdownOption>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) selected: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) plugin_kind: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) config: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) actions: Vec<HtmlControlAction>,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) host_callback: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlBrushMeta {
    pub(super) id: String,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) axes_ids: Vec<usize>,
    pub(super) modes: Vec<&'static str>,
    pub(super) default_mode: &'static str,
    pub(super) linked: bool,
    pub(super) unselected_alpha: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) highlight_color: Option<HexColor>,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) host_callback: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlNumericStop<'a> {
    pub(super) at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) key: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) label: Option<&'a str>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) series: Vec<HtmlSeriesDelta<'a>>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) axes: Vec<HtmlAxesDelta<'a>>,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlSeriesDelta<'a> {
    pub(super) axes_id: usize,
    pub(super) series_idx: usize,
    pub(super) series_kind: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) x: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) y: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) sizes: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) heights: Option<&'a [f64]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) alpha: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) bar_width: Option<f64>,
    #[serde(skip_serializing_if = "is_false")]
    pub(super) bar_horizontal: bool,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlAxesDelta<'a> {
    pub(super) axes_id: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) xlim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) ylim: Option<[f64; 2]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) title: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) camera: Option<CameraMeta>,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlSnapshotAxesState {
    pub(super) axes_id: usize,
    pub(super) x_bounds: [f64; 2],
    pub(super) y_bounds: [f64; 2],
    pub(super) xscale: ScaleMeta,
    pub(super) yscale: ScaleMeta,
}

#[derive(Debug, Serialize)]
pub(super) struct HtmlSnapshotStop {
    pub(super) at: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(super) label: Option<String>,
    pub(super) snapshot_idx: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(super) axes_state: Vec<HtmlSnapshotAxesState>,
}
