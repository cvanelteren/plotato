//! Single-cell RNA dot plots and UpSet set-intersection plots.

use super::*;

// ===========================================================================
// 2. scRNA-seq Dot Plot
// ===========================================================================

/// Configuration for a single-cell RNA-seq marker dot plot ([`apply_scrna_dotplot`]).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScRnaDotPlotConfig {
    /// Colormap name for mean expression (default `"Reds"`).
    pub colormap: String,
    /// Color normalization applied to `mean_expr` (default [`ColorNorm::Linear`]).
    pub color_norm: ColorNorm,
    /// Optional explicit minimum expression value for color scaling.
    pub vmin: Option<f64>,
    /// Optional explicit maximum expression value for color scaling.
    pub vmax: Option<f64>,
    /// Minimum dot area in `pt^2` for `pct_expressed == 0` (default `8.0`).
    pub min_dot_size: f64,
    /// Maximum dot area in `pt^2` for `pct_expressed == 100` (default `220.0`).
    pub max_dot_size: f64,
    /// Omit dots with `pct_expressed < min_pct_threshold` (default `0.0`).
    pub min_pct_threshold: f64,
    /// Optional dot outline stroke color (defaults to a subtle contrasting edge).
    pub edgecolor: Option<Color>,
    /// Outline stroke width in pt (default `0.55`).
    pub edgewidth: f64,
    /// Dot opacity in `[0.0, 1.0]` (default `0.95`).
    pub alpha: f32,
    /// Show clean categorical grid lines through dot centers (default `true`).
    pub show_grid: bool,
    /// Rotation angle in degrees for gene labels along the x-axis (default `45.0`).
    pub gene_label_rotation: f64,
    /// Optional legend label attached to the dot series.
    pub label: Option<String>,
}

impl Default for ScRnaDotPlotConfig {
    fn default() -> Self {
        Self {
            colormap: "Reds".to_string(),
            color_norm: ColorNorm::Linear,
            vmin: None,
            vmax: None,
            min_dot_size: 8.0,
            max_dot_size: 220.0,
            min_pct_threshold: 0.0,
            edgecolor: None,
            edgewidth: 0.55,
            alpha: 0.95,
            show_grid: true,
            gene_label_rotation: 45.0,
            label: None,
        }
    }
}

/// Emit a publication-grade scRNA-seq marker dot plot into `ax`.
///
/// `pct_expressed` (`0.0..=100.0`) and `mean_expr` are row-major flat arrays of shape
/// `(groups.len(), genes.len())`. Group 0 is placed at the top row (`y = n_groups - 1`)
/// for natural table-reading order across all backends.
pub fn apply_scrna_dotplot(
    ax: &mut AxesSpec,
    groups: &[&str],
    genes: &[&str],
    pct_expressed: &[f64],
    mean_expr: &[f64],
    cfg: &ScRnaDotPlotConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    let n_groups = groups.len();
    let n_genes = genes.len();
    let expected = n_groups.checked_mul(n_genes).ok_or_else(|| {
        CoreError::InvalidSpec(format!(
            "scrna_dotplot: matrix dimensions {n_groups}x{n_genes} overflow"
        ))
    })?;
    if pct_expressed.len() != expected || mean_expr.len() != expected {
        return Err(CoreError::DataLengthMismatch(format!(
            "scrna_dotplot: pct_expressed ({}) and mean_expr ({}) must equal n_groups*n_genes ({expected})",
            pct_expressed.len(),
            mean_expr.len()
        )));
    }
    if !cfg.min_dot_size.is_finite()
        || !cfg.max_dot_size.is_finite()
        || cfg.min_dot_size < 0.0
        || cfg.max_dot_size <= 0.0
        || cfg.min_dot_size > cfg.max_dot_size
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: invalid dot size bounds ({}, {})",
            cfg.min_dot_size, cfg.max_dot_size
        )));
    }
    require_nonneg_finite("scrna_dotplot", "min_pct_threshold", cfg.min_pct_threshold)?;
    if let Some(lo) = cfg.vmin
        && !lo.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmin must be finite, got {lo}"
        )));
    }
    if let Some(hi) = cfg.vmax
        && !hi.is_finite()
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmax must be finite, got {hi}"
        )));
    }
    if let (Some(lo), Some(hi)) = (cfg.vmin, cfg.vmax)
        && lo >= hi
    {
        return Err(CoreError::InvalidSpec(format!(
            "scrna_dotplot: vmin ({lo}) must be < vmax ({hi})"
        )));
    }

    if n_groups == 0 || n_genes == 0 {
        return Ok(());
    }

    let (mut xs, mut ys, mut sizes, mut c_vals) = (
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
        Vec::with_capacity(expected),
    );
    let (mut data_min, mut data_max) = (f64::INFINITY, f64::NEG_INFINITY);

    for r in 0..n_groups {
        let y_coord = (n_groups - 1 - r) as f64;
        for c in 0..n_genes {
            let idx = r * n_genes + c;
            let (pct, expr) = (pct_expressed[idx], mean_expr[idx]);
            if !pct.is_finite() || !expr.is_finite() {
                continue;
            }
            let pct_clamped = pct.clamp(0.0, 100.0);
            if pct_clamped < cfg.min_pct_threshold {
                continue;
            }
            xs.push(c as f64);
            ys.push(y_coord);
            sizes.push(
                cfg.min_dot_size + (pct_clamped / 100.0) * (cfg.max_dot_size - cfg.min_dot_size),
            );
            c_vals.push(expr);
            data_min = data_min.min(expr);
            data_max = data_max.max(expr);
        }
    }

    let (vmin, vmax) = if data_min.is_finite() && data_max.is_finite() {
        let lo = cfg.vmin.unwrap_or(data_min);
        let mut hi = cfg.vmax.unwrap_or(data_max);
        if (hi - lo).abs() < 1e-12 {
            hi = lo + 1.0;
        }
        (lo, hi)
    } else {
        (cfg.vmin.unwrap_or(0.0), cfg.vmax.unwrap_or(1.0))
    };

    let fallback_color = Colormap::by_name(&cfg.colormap)
        .map(|cm| cm.sample(0.75))
        .unwrap_or_else(|_| theme.cycle.color_at(0));
    let edgecolor = cfg.edgecolor.or_else(|| {
        Some(if is_dark_theme(theme) {
            Color::from_rgba8(220, 226, 234, 160)
        } else {
            Color::from_rgba8(60, 68, 78, 140)
        })
    });

    ax.config.color_norm = cfg.color_norm.clone();
    if !xs.is_empty() {
        let zorder = ax.series.len() as i32;
        ax.series.push(SeriesSpec::Scatter {
            x: xs,
            y: ys,
            sizes,
            color: fallback_color,
            c_values: Some(c_vals),
            colormap: Some(cfg.colormap.clone()),
            vmin: Some(vmin),
            vmax: Some(vmax),
            marker: MarkerShape::Circle,
            edgecolor,
            edgewidth: cfg.edgewidth.max(0.0),
            alpha: cfg.alpha.clamp(0.0, 1.0),
            label: cfg.label.clone(),
            zorder,
            source_len: None,
            source_indices: None,
        });
    }

    ax.config.xticks = Some((0..n_genes).map(|i| i as f64).collect());
    ax.config.xticklabels = Some(genes.iter().map(|s| (*s).to_string()).collect());
    ax.config.yticks = Some((0..n_groups).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(groups.iter().rev().map(|s| (*s).to_string()).collect());
    ax.config.tick_rotation_x = cfg.gene_label_rotation;
    ax.config.xlim = Some((-0.6, (n_genes as f64 - 1.0) + 0.6));
    ax.config.ylim = Some((-0.6, (n_groups as f64 - 1.0) + 0.6));
    ax.config.grid_x = Some(cfg.show_grid);
    ax.config.grid_y = Some(cfg.show_grid);
    ax.config.xlabel.get_or_insert_with(|| "Gene".to_string());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Cell cluster".to_string());
    ax.config
        .spines
        .get_or_insert(spines(true, true, true, true));

    Ok(())
}

// ===========================================================================
// 3. UpSet Intersection Matrix
// ===========================================================================

/// Ordering strategy for UpSet intersection columns.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum UpSetSortBy {
    /// Descending intersection count (tie-break by ascending degree, then mask).
    #[default]
    Frequency,
    /// Ascending intersection degree (tie-break by descending count, then mask).
    Degree,
    /// Descending intersection degree (tie-break by descending count, then mask).
    DegreeDesc,
}

/// A single exclusive set intersection computed for an UpSet diagram.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpSetIntersection {
    /// Bitmask of participating sets (bit `i` = set `i`).
    pub mask: u64,
    /// Exact number of elements belonging to *strictly* these sets.
    pub count: usize,
    /// Number of active sets (`mask.count_ones() as usize`).
    pub degree: usize,
    /// Ascending indices of active sets.
    pub member_sets: Vec<usize>,
}

/// Precomputed exact set-intersection statistics shared across all three UpSet panels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UpSetData {
    pub set_names: Vec<String>,
    pub set_sizes: Vec<usize>,
    pub intersections: Vec<UpSetIntersection>,
}

/// Configuration for UpSet computation and synchronized 3-panel rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UpSetConfig {
    /// Column sort ordering (default [`UpSetSortBy::Frequency`]).
    pub sort_by: UpSetSortBy,
    /// Minimum intersection count to retain (default `1`).
    pub min_count: usize,
    /// Minimum intersection degree to retain (default `1`, excluding the empty mask `0`).
    pub min_degree: usize,
    /// Optional cap on the number of rendered intersection columns (default `None`).
    pub max_intersections: Option<usize>,
    /// Fill color for top intersection count bars.
    pub bar_color: Option<Color>,
    /// Fill color for left horizontal set-size bars.
    pub set_size_color: Option<Color>,
    /// Color for active matrix dots and vertical connector segments.
    pub active_dot_color: Option<Color>,
    /// Color for inactive matrix dots.
    pub inactive_dot_color: Option<Color>,
    /// Color for alternating horizontal row shading stripes in the matrix panel.
    pub stripe_color: Option<Color>,
    /// Opacity for alternating row shading stripes (default `0.08`).
    pub stripe_alpha: f32,
    /// Dot marker area in `pt^2` (default `52.0`).
    pub dot_size: f64,
    /// Linewidth in pt for vertical multi-set connectors (default `2.0`).
    pub connector_linewidth: f64,
    /// Width of intersection and set-size bars in category units (default `0.62`).
    pub bar_width: f64,
    /// Annotate numeric counts on top bars and set-size bars (default `true`).
    pub show_counts: bool,
    /// Font size in pt for count labels (default `7.5`).
    pub count_fontsize: f64,
    /// Invert X-axis on the left set-size bar panel so bars extend leftward (default `true`).
    pub invert_set_size_x: bool,
    /// Display set names as y-tick labels on the matrix panel (default `true`).
    pub show_set_labels_on_matrix: bool,
    /// Display set names as y-tick labels on the left set-size bar panel (default `false`).
    pub show_set_labels_on_bars: bool,
}

impl Default for UpSetConfig {
    fn default() -> Self {
        Self {
            sort_by: UpSetSortBy::Frequency,
            min_count: 1,
            min_degree: 1,
            max_intersections: None,
            bar_color: None,
            set_size_color: None,
            active_dot_color: None,
            inactive_dot_color: None,
            stripe_color: None,
            stripe_alpha: 0.08,
            dot_size: 52.0,
            connector_linewidth: 2.0,
            bar_width: 0.62,
            show_counts: true,
            count_fontsize: 7.5,
            invert_set_size_x: true,
            show_set_labels_on_matrix: true,
            show_set_labels_on_bars: false,
        }
    }
}

/// Compute exact exclusive UpSet intersection counts from per-element membership bitmasks.
///
/// Bit `i` of each entry in `masks` indicates membership in `set_names[i]`. Bits `>= set_names.len()`
/// are ignored safely. Supports up to 64 sets.
pub fn compute_upset_intersections(
    set_names: &[&str],
    masks: &[u64],
    cfg: &UpSetConfig,
) -> Result<UpSetData, CoreError> {
    let n_sets = set_names.len();
    if n_sets > 64 {
        return Err(CoreError::InvalidSpec(format!(
            "upset: at most 64 sets are supported for u64 bitmasks, got {n_sets}"
        )));
    }
    let names: Vec<String> = set_names.iter().map(|s| (*s).to_string()).collect();
    if n_sets == 0 {
        return Ok(UpSetData {
            set_names: names,
            set_sizes: Vec::new(),
            intersections: Vec::new(),
        });
    }

    let valid_mask: u64 = if n_sets == 64 {
        u64::MAX
    } else {
        (1u64 << n_sets) - 1
    };

    let mut set_sizes = vec![0usize; n_sets];
    let mut counts: BTreeMap<u64, usize> = BTreeMap::new();

    for &raw_mask in masks {
        let m = raw_mask & valid_mask;
        *counts.entry(m).or_insert(0) += 1;
        let mut bits = m;
        while bits != 0 {
            let idx = bits.trailing_zeros() as usize;
            set_sizes[idx] += 1;
            bits &= bits - 1;
        }
    }

    let mut intersections: Vec<UpSetIntersection> = counts
        .into_iter()
        .filter_map(|(mask, count)| {
            let degree = mask.count_ones() as usize;
            if count < cfg.min_count || degree < cfg.min_degree {
                return None;
            }
            let mut member_sets = Vec::with_capacity(degree);
            let mut bits = mask;
            while bits != 0 {
                let idx = bits.trailing_zeros() as usize;
                member_sets.push(idx);
                bits &= bits - 1;
            }
            Some(UpSetIntersection {
                mask,
                count,
                degree,
                member_sets,
            })
        })
        .collect();

    intersections.sort_by(|a, b| match cfg.sort_by {
        UpSetSortBy::Frequency => b
            .count
            .cmp(&a.count)
            .then_with(|| a.degree.cmp(&b.degree))
            .then_with(|| a.mask.cmp(&b.mask)),
        UpSetSortBy::Degree => a
            .degree
            .cmp(&b.degree)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.mask.cmp(&b.mask)),
        UpSetSortBy::DegreeDesc => b
            .degree
            .cmp(&a.degree)
            .then_with(|| b.count.cmp(&a.count))
            .then_with(|| a.mask.cmp(&b.mask)),
    });

    if let Some(limit) = cfg.max_intersections {
        intersections.truncate(limit);
    }

    Ok(UpSetData {
        set_names: names,
        set_sizes,
        intersections,
    })
}

/// Convenience helper that builds membership bitmasks from slices of set elements
/// (deduplicating repeated items within any single set) and computes exact UpSet counts.
pub fn compute_upset_from_sets<T: Eq + Hash>(
    set_names: &[&str],
    sets: &[&[T]],
    cfg: &UpSetConfig,
) -> Result<UpSetData, CoreError> {
    if set_names.len() != sets.len() {
        return Err(CoreError::DataLengthMismatch(format!(
            "upset: set_names length ({}) != sets length ({})",
            set_names.len(),
            sets.len()
        )));
    }
    validate_upset_n_sets(sets.len())?;
    let mut item_masks: HashMap<&T, u64> = HashMap::new();
    for (s_idx, members) in sets.iter().enumerate() {
        let bit = 1u64 << s_idx;
        for item in *members {
            *item_masks.entry(item).or_insert(0) |= bit;
        }
    }
    let masks: Vec<u64> = item_masks.into_values().collect();
    compute_upset_intersections(set_names, &masks, cfg)
}

#[inline]
fn upset_row_y(row_idx: usize, n_rows: usize) -> f64 {
    (n_rows - 1 - row_idx) as f64
}

#[inline]
fn cat_axis_lim(n: usize) -> (f64, f64) {
    (-0.6, (n.max(1) as f64 - 1.0) + 0.6)
}

fn validate_upset_n_sets(n_rows: usize) -> Result<(), CoreError> {
    if n_rows > 64 {
        return Err(CoreError::InvalidSpec(format!(
            "upset: at most 64 sets are supported for u64 bitmasks, got {n_rows}"
        )));
    }
    Ok(())
}

fn set_upset_yticks(ax: &mut AxesSpec, data: &UpSetData, show_labels: bool) {
    let n_rows = data.set_names.len();
    ax.config.yticks = Some((0..n_rows).map(|i| i as f64).collect());
    ax.config.yticklabels = Some(if show_labels {
        data.set_names.iter().rev().cloned().collect()
    } else {
        Vec::new()
    });
}

/// Panel 1 (top): emit vertical intersection-size bars synchronized to the UpSet matrix x-axis.
pub fn apply_upset_bars(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "bar_width", cfg.bar_width)?;
    let n_rows = data.set_names.len();
    validate_upset_n_sets(n_rows)?;
    let n_cols = data.intersections.len();
    if n_cols == 0 && n_rows == 0 {
        return Ok(());
    }

    let bar_color = cfg
        .bar_color
        .unwrap_or_else(|| pick_rgb(is_dark_theme(theme), [0xd8, 0xe1, 0xeb], [0x2d, 0x37, 0x48]));

    let max_count = if n_cols > 0 {
        let positions: Vec<f64> = (0..n_cols).map(|i| i as f64).collect();
        let heights: Vec<f64> = data
            .intersections
            .iter()
            .map(|it| it.count as f64)
            .collect();
        let max_count = heights.iter().copied().fold(0.0_f64, f64::max).max(1.0);
        let zorder = ax.series.len() as i32;
        push_bar(
            ax,
            positions.clone(),
            heights,
            cfg.bar_width,
            false,
            bar_color,
            0.95,
            zorder,
        );

        if cfg.show_counts {
            let fs = finite_pos_or(cfg.count_fontsize, 7.5);
            let dy = max_count * 0.03;
            for (&x, it) in positions.iter().zip(&data.intersections) {
                push_text(
                    ax,
                    it.count.to_string(),
                    (x, (it.count as f64) + dy),
                    theme.label_color,
                    fs,
                    TextAlign::Center,
                    TextVAlign::Bottom,
                );
            }
        }
        max_count
    } else {
        1.0
    };

    ax.config.xlim = Some(cat_axis_lim(n_cols));
    ax.config.ylim = Some((0.0, max_count * 1.18));
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    ax.config
        .ylabel
        .get_or_insert_with(|| "Intersection size".to_string());
    ax.config.grid_x = Some(false);
    ax.config.grid_y.get_or_insert(true);
    ax.config
        .spines
        .get_or_insert(spines(true, false, false, true));
    Ok(())
}

/// Panel 2 (bottom-right): emit the dot-and-connector UpSet membership matrix with
/// alternating horizontal row shading synchronized to both bar panels.
pub fn apply_upset_matrix(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "dot_size", cfg.dot_size)?;
    require_nonneg_finite("upset", "connector_linewidth", cfg.connector_linewidth)?;
    require_alpha("upset", "stripe_alpha", cfg.stripe_alpha)?;
    let n_rows = data.set_names.len();
    validate_upset_n_sets(n_rows)?;
    let n_cols = data.intersections.len();
    if n_rows == 0 {
        return Ok(());
    }

    let dark = is_dark_theme(theme);
    let active_color = cfg
        .active_dot_color
        .unwrap_or_else(|| pick_rgb(dark, [0xe2, 0xe8, 0xf0], [0x1f, 0x29, 0x37]));
    let inactive_color = cfg
        .inactive_dot_color
        .unwrap_or_else(|| pick_rgb(dark, [0x47, 0x55, 0x69], [0xd1, 0xd5, 0xdb]));
    let stripe_color = cfg
        .stripe_color
        .unwrap_or_else(|| pick_rgb(dark, [0x94, 0xa3, 0xb8], [0x64, 0x74, 0x8b]));
    let z0 = ax.series.len() as i32;

    for r in (0..n_rows).step_by(2) {
        let y = upset_row_y(r, n_rows);
        ax.patches.push(PatchSpec::HSpan {
            ymin: y - 0.5,
            ymax: y + 0.5,
            xmin_frac: 0.0,
            xmax_frac: 1.0,
            color: stripe_color,
            alpha: cfg.stripe_alpha.clamp(0.0, 1.0),
            edgecolor: None,
            label: None,
            hatch: HatchPattern::None,
            linewidth: None,
            zorder: Some(z0 - 1),
        });
    }

    let cap = n_rows * n_cols;
    let (mut inactive_x, mut inactive_y) = (Vec::with_capacity(cap), Vec::with_capacity(cap));
    let (mut active_x, mut active_y) = (Vec::with_capacity(cap), Vec::with_capacity(cap));

    for (col_idx, inter) in data.intersections.iter().enumerate() {
        let x = col_idx as f64;
        let (mut y_min, mut y_max, mut active_count) = (f64::INFINITY, f64::NEG_INFINITY, 0usize);
        for r in 0..n_rows {
            let y = upset_row_y(r, n_rows);
            if ((inter.mask >> r) & 1) == 1 {
                active_x.push(x);
                active_y.push(y);
                y_min = y_min.min(y);
                y_max = y_max.max(y);
                active_count += 1;
            } else {
                inactive_x.push(x);
                inactive_y.push(y);
            }
        }
        if active_count >= 2 {
            push_solid_line(
                ax,
                vec![x, x],
                vec![y_min, y_max],
                active_color,
                cfg.connector_linewidth,
                1.0,
                z0 + 1,
            );
        }
    }

    if !inactive_x.is_empty() {
        push_scatter(
            ax,
            inactive_x,
            inactive_y,
            cfg.dot_size,
            inactive_color,
            0.85,
            z0,
        );
    }
    if !active_x.is_empty() {
        push_scatter(
            ax,
            active_x,
            active_y,
            cfg.dot_size,
            active_color,
            1.0,
            z0 + 2,
        );
    }

    ax.config.xlim = Some(cat_axis_lim(n_cols));
    ax.config.ylim = Some(cat_axis_lim(n_rows));
    ax.config.xticks = Some(Vec::new());
    ax.config.xticklabels = Some(Vec::new());
    set_upset_yticks(ax, data, cfg.show_set_labels_on_matrix);
    ax.config.grid_x = Some(false);
    ax.config.grid_y = Some(false);
    ax.config.spines = Some(spines(false, false, false, false));
    Ok(())
}

/// Panel 3 (bottom-left): emit horizontal set-size bars synchronized to the UpSet matrix y-axis.
pub fn apply_upset_set_sizes(
    ax: &mut AxesSpec,
    data: &UpSetData,
    cfg: &UpSetConfig,
    theme: &Theme,
) -> Result<(), CoreError> {
    require_finite_pos("upset", "bar_width", cfg.bar_width)?;
    let n_rows = data.set_names.len();
    if data.set_sizes.len() != n_rows {
        return Err(CoreError::DataLengthMismatch(format!(
            "upset: set_sizes length ({}) != set_names length ({n_rows})",
            data.set_sizes.len()
        )));
    }
    validate_upset_n_sets(n_rows)?;
    if n_rows == 0 {
        return Ok(());
    }

    let bar_color = cfg
        .set_size_color
        .or(cfg.bar_color)
        .unwrap_or_else(|| pick_rgb(is_dark_theme(theme), [0x64, 0xb5, 0xf6], [0x47, 0x55, 0x69]));

    let positions: Vec<f64> = (0..n_rows).map(|r| upset_row_y(r, n_rows)).collect();
    let lengths: Vec<f64> = data.set_sizes.iter().map(|&s| s as f64).collect();
    let max_size = lengths.iter().copied().fold(0.0_f64, f64::max).max(1.0);
    let zorder = ax.series.len() as i32;
    push_bar(
        ax,
        positions.clone(),
        lengths,
        cfg.bar_width,
        true,
        bar_color,
        0.92,
        zorder,
    );

    if cfg.show_counts {
        let fs = finite_pos_or(cfg.count_fontsize, 7.5);
        let dx = max_size * 0.04;
        let align = if cfg.invert_set_size_x {
            TextAlign::Right
        } else {
            TextAlign::Left
        };
        for (&y, &sz) in positions.iter().zip(&data.set_sizes) {
            push_text(
                ax,
                sz.to_string(),
                ((sz as f64) + dx, y),
                theme.label_color,
                fs,
                align,
                TextVAlign::Center,
            );
        }
    }

    ax.config.ylim = Some(cat_axis_lim(n_rows));
    ax.config.xlim = Some((0.0, max_size * 1.22));
    ax.config.invert_x = cfg.invert_set_size_x;
    set_upset_yticks(ax, data, cfg.show_set_labels_on_bars);
    ax.config
        .xlabel
        .get_or_insert_with(|| "Set size".to_string());
    ax.config.grid_x.get_or_insert(true);
    ax.config.grid_y = Some(false);
    ax.config.spines.get_or_insert(spines(
        !cfg.invert_set_size_x,
        cfg.invert_set_size_x,
        false,
        true,
    ));
    Ok(())
}
