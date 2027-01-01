use std::borrow::Cow;

use super::*;

/// Fast borrowed `&str -> usize` category index lookup using linear scan for small level counts
/// (avoiding SipHash overhead on hot row loops) and a `HashMap<&str, usize>` for large sets.
pub(super) enum CategoryLookup<'a> {
    Small(Vec<(&'a str, usize)>),
    Large(HashMap<&'a str, usize>),
}

impl<'a> CategoryLookup<'a> {
    pub(super) fn from_levels(levels: &'a [String]) -> Self {
        if levels.len() <= 12 {
            Self::Small(
                levels
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect(),
            )
        } else {
            Self::Large(
                levels
                    .iter()
                    .enumerate()
                    .map(|(i, s)| (s.as_str(), i))
                    .collect(),
            )
        }
    }

    pub(super) fn from_opt_levels(levels: &'a [Option<String>]) -> Self {
        let count = levels.iter().filter(|l| l.is_some()).count();
        if count <= 12 {
            let mut entries = Vec::with_capacity(count);
            for (i, lvl) in levels.iter().enumerate() {
                if let Some(s) = lvl {
                    entries.push((s.as_str(), i));
                }
            }
            Self::Small(entries)
        } else {
            let mut map = HashMap::with_capacity(count);
            for (i, lvl) in levels.iter().enumerate() {
                if let Some(s) = lvl {
                    map.insert(s.as_str(), i);
                }
            }
            Self::Large(map)
        }
    }

    #[inline]
    pub(super) fn get(&self, key: &str) -> Option<usize> {
        match self {
            Self::Small(entries) => {
                for &(k, idx) in entries {
                    if k == key {
                        return Some(idx);
                    }
                }
                None
            }
            Self::Large(map) => map.get(key).copied(),
        }
    }
}

pub(super) fn attach_unified_guides(
    fig: &mut FigureSpec,
    spec: &GrammarSpec,
    scales: &ResolvedScales,
    default_swatch: Option<LegendSwatchKind>,
    named_layer_entries: Vec<LegendEntry>,
) -> Result<(), GrammarError> {
    let loc = parse_legend_loc(spec.theme.legend_loc.as_deref())?;
    let swatch_kind = default_swatch.unwrap_or(LegendSwatchKind::Marker {
        marker: MarkerShape::Circle,
    });

    match &scales.color_mode {
        ColorMode::Continuous {
            col,
            colormap,
            vmin,
            vmax,
        } => {
            let side = match loc {
                LegendLocation::OuterBottom => Side::Bottom,
                LegendLocation::OuterTop => Side::Top,
                LegendLocation::OuterLeft => Side::Left,
                _ => Side::Right,
            };
            fig.guides.push(GuideSpec::Colorbar {
                target: GuideTarget::Figure,
                side,
                colormap: colormap.clone(),
                vmin: *vmin,
                vmax: *vmax,
                label: Some(spec.labels.color.clone().unwrap_or_else(|| col.clone())),
                ticks: None,
                width_pt: None,
                pad_pt: None,
                extend: ColorbarExtend::Neither,
                inset: None,
                norm: None,
                length_frac: None,
                draw_edges: false,
                reverse: false,
                tick_loc: None,
                locator: None,
                formatter: None,
                align: GuideAlign::Center,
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
                id: Some(1),
            });
            if let Some(ref scol) = scales.shape_col
                && !scales.shape_levels.is_empty()
            {
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.axes_edgecolor,
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                fig.guides.push(make_figure_legend(
                    LegendLocation::OuterBottom,
                    entries,
                    Some(spec.labels.shape.clone().unwrap_or_else(|| scol.clone())),
                    1,
                ));
            }
        }
        ColorMode::Categorical { col, levels, map } => {
            let entries: Vec<LegendEntry> = levels
                .iter()
                .map(|lvl| {
                    let color = map
                        .get(lvl)
                        .copied()
                        .unwrap_or_else(|| fig.theme.cycle.color_at(0));
                    let kind = if scales.shape_col.as_deref() == Some(col.as_str())
                        && let Some(&mk) = scales.shape_map.get(lvl)
                    {
                        LegendSwatchKind::Marker { marker: mk }
                    } else {
                        swatch_kind.clone()
                    };
                    make_legend_entry(lvl.clone(), color, kind)
                })
                .collect();
            if !entries.is_empty() {
                let title = spec.labels.color.clone().unwrap_or_else(|| col.clone());
                fig.guides
                    .push(make_figure_legend(loc, entries, Some(title), 1));
            }
            if let Some(ref scol) = scales.shape_col
                && scol != col
                && !scales.shape_levels.is_empty()
            {
                let shape_loc = if matches!(loc, LegendLocation::OuterBottom) {
                    LegendLocation::OuterRight
                } else {
                    LegendLocation::OuterBottom
                };
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.axes_edgecolor,
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                let title = spec.labels.shape.clone().unwrap_or_else(|| scol.clone());
                fig.guides
                    .push(make_figure_legend(shape_loc, entries, Some(title), 2));
            }
        }
        ColorMode::None => {
            if let Some(ref scol) = scales.shape_col
                && !scales.shape_levels.is_empty()
            {
                let entries: Vec<LegendEntry> = scales
                    .shape_levels
                    .iter()
                    .map(|lvl| {
                        let mk = *scales.shape_map.get(lvl).unwrap_or(&MarkerShape::Circle);
                        make_legend_entry(
                            lvl.clone(),
                            fig.theme.cycle.color_at(0),
                            LegendSwatchKind::Marker { marker: mk },
                        )
                    })
                    .collect();
                let title = spec.labels.shape.clone().unwrap_or_else(|| scol.clone());
                fig.guides
                    .push(make_figure_legend(loc, entries, Some(title), 1));
            } else if !named_layer_entries.is_empty() {
                fig.guides
                    .push(make_figure_legend(loc, named_layer_entries, None, 1));
            }
        }
    }

    Ok(())
}

pub(super) fn make_legend_entry(
    label: String,
    color: Color,
    kind: LegendSwatchKind,
) -> LegendEntry {
    LegendEntry {
        label,
        color,
        kind,
        markersize: None,
        edgecolor: None,
        markerfacecolor: None,
        markeredgewidth: None,
        hatch: None,
        text_color: None,
        entry_id: None,
        source: None,
    }
}

fn make_figure_legend(
    loc: LegendLocation,
    entries: Vec<LegendEntry>,
    title: Option<String>,
    id: u64,
) -> GuideSpec {
    let ncols = if matches!(loc, LegendLocation::OuterTop | LegendLocation::OuterBottom) {
        Some(entries.len().clamp(1, 6))
    } else {
        Some(1)
    };
    GuideSpec::Legend {
        target: GuideTarget::Figure,
        loc,
        entries,
        title,
        ncols,
        frameon: Some(false),
        fontsize: None,
        order: None,
        center: false,
        alphabetize: false,
        reverse: false,
        facecolor: None,
        edgecolor: None,
        frame_alpha: None,
        align: GuideAlign::Center,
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
        id: Some(id),
    }
}

pub(super) struct GroupPartition {
    pub(super) color_level: Option<String>,
    pub(super) shape_level: Option<String>,
    pub(super) rows: Vec<usize>,
}

pub(super) fn partition_color_shape_groups(
    table: &Table,
    row_indices: &[usize],
    color_mode: &ColorMode,
    shape_col: Option<&str>,
    group_col: Option<&str>,
) -> Result<Vec<GroupPartition>, GrammarError> {
    let c_col = match color_mode {
        ColorMode::Categorical { col, .. } => Some(table.require_column(col)?),
        _ => None,
    };
    let s_col = match shape_col {
        Some(name) => Some(table.require_column(name)?),
        None => None,
    };
    let g_col = match group_col {
        Some(name) => Some(table.require_column(name)?),
        None => None,
    };

    if c_col.is_none() && s_col.is_none() && g_col.is_none() {
        return Ok(vec![GroupPartition {
            color_level: None,
            shape_level: None,
            rows: row_indices.to_vec(),
        }]);
    }

    // Fast path: color-only categorical grouping (avoids tuple HashMap hashing, String cloning,
    // and post-partition sorting because buckets are already indexed in global level order).
    if s_col.is_none()
        && g_col.is_none()
        && let (Some(cc), ColorMode::Categorical { levels, .. }) = (c_col, color_mode)
    {
        let lookup = CategoryLookup::from_levels(levels);
        let est_cap = (row_indices.len() / levels.len().max(1)).saturating_add(16);
        let mut buckets: Vec<Vec<usize>> = (0..levels.len())
            .map(|_| Vec::with_capacity(est_cap))
            .collect();
        let mut extra_map: HashMap<String, usize> = HashMap::new();
        let mut extra_parts: Vec<GroupPartition> = Vec::new();
        for &r in row_indices {
            let Some(cat) = cc.get_category_cow(r) else {
                continue;
            };
            if let Some(idx) = lookup.get(cat.as_ref()) {
                buckets[idx].push(r);
            } else if let Some(&eidx) = extra_map.get(cat.as_ref()) {
                extra_parts[eidx].rows.push(r);
            } else {
                let owned = cat.into_owned();
                let eidx = extra_parts.len();
                extra_map.insert(owned.clone(), eidx);
                extra_parts.push(GroupPartition {
                    color_level: Some(owned),
                    shape_level: None,
                    rows: vec![r],
                });
            }
        }
        let mut parts = Vec::with_capacity(levels.len() + extra_parts.len());
        for (lvl, rows) in levels.iter().zip(buckets) {
            if !rows.is_empty() {
                parts.push(GroupPartition {
                    color_level: Some(lvl.clone()),
                    shape_level: None,
                    rows,
                });
            }
        }
        parts.extend(extra_parts);
        return Ok(parts);
    }

    type GroupKey<'a> = (
        Option<Cow<'a, str>>,
        Option<Cow<'a, str>>,
        Option<Cow<'a, str>>,
    );
    let mut map: HashMap<GroupKey<'_>, usize> = HashMap::new();
    let mut parts: Vec<GroupPartition> = Vec::new();

    for &r in row_indices {
        let cl = c_col.and_then(|c| c.get_category_cow(r));
        if c_col.is_some() && cl.is_none() {
            continue;
        }
        let sl = s_col.and_then(|c| c.get_category_cow(r));
        if s_col.is_some() && sl.is_none() {
            continue;
        }
        let gl = g_col.and_then(|c| c.get_category_cow(r));
        let key: GroupKey<'_> = (cl, sl, gl);
        if let Some(&idx) = map.get(&key) {
            parts[idx].rows.push(r);
        } else {
            let idx = parts.len();
            let color_level = key.0.as_deref().map(str::to_owned);
            let shape_level = key.1.as_deref().map(str::to_owned);
            map.insert(key, idx);
            parts.push(GroupPartition {
                color_level,
                shape_level,
                rows: vec![r],
            });
        }
    }

    // Reorder by global categorical color level order when present for consistent layering.
    if let ColorMode::Categorical { levels, .. } = color_mode {
        let rank = CategoryLookup::from_levels(levels);
        parts.sort_by_key(|p| {
            p.color_level
                .as_deref()
                .and_then(|s| rank.get(s))
                .unwrap_or(usize::MAX)
        });
    }

    Ok(parts)
}

pub(super) type ColorGroupRows = (Option<String>, Vec<usize>);
pub(super) fn partition_color_groups(
    table: &Table,
    row_indices: &[usize],
    color_mode: &ColorMode,
) -> Result<Vec<ColorGroupRows>, GrammarError> {
    let ColorMode::Categorical { col, levels, .. } = color_mode else {
        return Ok(vec![(None, row_indices.to_vec())]);
    };
    let c_col = table.require_column(col)?;
    let rank = CategoryLookup::from_levels(levels);
    let est_cap = (row_indices.len() / levels.len().max(1)).saturating_add(16);
    let mut buckets: Vec<Vec<usize>> = (0..levels.len())
        .map(|_| Vec::with_capacity(est_cap))
        .collect();
    for &r in row_indices {
        if let Some(cat) = c_col.get_category_cow(r)
            && let Some(idx) = rank.get(cat.as_ref())
        {
            buckets[idx].push(r);
        }
    }
    let mut out = Vec::with_capacity(levels.len());
    for (lvl, rows) in levels.iter().zip(buckets) {
        if !rows.is_empty() {
            out.push((Some(lvl.clone()), rows));
        }
    }
    Ok(out)
}

pub(super) fn lookup_cat_color(mode: &ColorMode, lvl: &str) -> Option<Color> {
    match mode {
        ColorMode::Categorical { map, .. } => map.get(lvl).copied(),
        _ => None,
    }
}

#[inline]
pub(super) fn read_x_val(col: &Column, row: usize, scales: &ResolvedScales) -> Option<f64> {
    if scales.x_categories.is_some() {
        col.get_category_cow(row)
            .and_then(|c| scales.x_cat_index.get(c.as_ref()).map(|&i| i as f64))
    } else {
        col.get_f64(row)
    }
}

#[inline]
pub(super) fn read_y_val(col: &Column, row: usize, scales: &ResolvedScales) -> Option<f64> {
    if scales.y_categories.is_some() {
        col.get_category_cow(row)
            .and_then(|c| scales.y_cat_index.get(c.as_ref()).map(|&i| i as f64))
    } else {
        col.get_f64(row)
    }
}

#[inline]
pub(super) fn read_size_from_col(
    col: Option<&Column>,
    row: usize,
    default_size: f64,
    scales: &ResolvedScales,
) -> f64 {
    let (Some(col), Some((lo, hi))) = (col, scales.size_bounds) else {
        return default_size;
    };
    let Some(v) = col.get_f64(row) else {
        return default_size;
    };
    let (smin, smax) = scales.size_range;
    let span = hi - lo;
    if span.abs() <= 1e-12 {
        0.5 * (smin + smax)
    } else {
        let t = ((v - lo) / span).clamp(0.0, 1.0);
        smin + t * (smax - smin)
    }
}

pub(super) fn require_aes<'a>(
    val: Option<&'a str>,
    aes: &'static str,
    geom: &'static str,
) -> Result<&'a str, GrammarError> {
    val.ok_or(GrammarError::MissingAesthetic { aes, geom })
}

pub(super) fn parse_opt_color(spec: Option<&str>, theme: &Theme) -> Option<Color> {
    spec.and_then(|s| parse_color_with_cycle(s, &theme.cycle).ok())
}

pub(super) fn parse_opt_linestyle(spec: Option<&str>) -> Option<LineStyle> {
    spec.and_then(LineStyle::from_str_spec)
}

pub(super) fn parse_opt_marker(spec: Option<&str>) -> Option<MarkerShape> {
    spec.and_then(MarkerShape::from_str_spec)
}

pub(super) fn layer_fixed_color(geom: &GeomSpec, idx: usize, theme: &Theme) -> Color {
    let raw = match geom {
        GeomSpec::Point { color, .. }
        | GeomSpec::Line { color, .. }
        | GeomSpec::Bar { color, .. }
        | GeomSpec::Area { color, .. }
        | GeomSpec::Ribbon { color, .. }
        | GeomSpec::Hist { color, .. }
        | GeomSpec::Box { color, .. }
        | GeomSpec::Violin { color, .. }
        | GeomSpec::Smooth { color, .. }
        | GeomSpec::HLine { color, .. }
        | GeomSpec::VLine { color, .. } => color.as_deref(),
    };
    parse_opt_color(raw, theme).unwrap_or_else(|| theme.cycle.color_at(idx))
}

pub(super) fn parse_legend_loc(loc: Option<&str>) -> Result<LegendLocation, GrammarError> {
    let Some(raw) = loc else {
        return Ok(LegendLocation::OuterRight);
    };
    match raw.trim().to_ascii_lowercase().as_str() {
        "r" | "right" | "outer right" | "outer_right" => Ok(LegendLocation::OuterRight),
        "l" | "left" | "outer left" | "outer_left" => Ok(LegendLocation::OuterLeft),
        "t" | "top" | "outer top" | "outer_top" => Ok(LegendLocation::OuterTop),
        "b" | "bottom" | "outer bottom" | "outer_bottom" => Ok(LegendLocation::OuterBottom),
        "ur" | "upper right" | "upper_right" => Ok(LegendLocation::UpperRight),
        "ul" | "upper left" | "upper_left" => Ok(LegendLocation::UpperLeft),
        "ll" | "lower left" | "lower_left" => Ok(LegendLocation::LowerLeft),
        "lr" | "lower right" | "lower_right" => Ok(LegendLocation::LowerRight),
        "uc" | "upper center" | "upper_center" => Ok(LegendLocation::UpperCenter),
        "lc" | "lower center" | "lower_center" => Ok(LegendLocation::LowerCenter),
        "c" | "center" => Ok(LegendLocation::Center),
        other => Err(GrammarError::InvalidSpec(format!(
            "unknown legend_loc {other:?}"
        ))),
    }
}
