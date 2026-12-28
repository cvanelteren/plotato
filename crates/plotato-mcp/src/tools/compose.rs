use std::path::Path;

use plotato::Figure;
use plotato_core::{
    AbcConfig, AbcLocation, ComposeNode, ComposeOptions, FigureSpec, ShareMode, Side, compose_grid,
    compose_specs,
};
use serde_json::{Map, Value, json};

use super::render::{OutputFormat, parse_figure_spec_value, render_and_package_figure};
use super::{
    ToolError, ToolOutput, json_type_name, reject_unknown_keys, require_bool_default, require_dpi,
    require_optional_f64, require_optional_str,
};
use crate::cache::FigureCache;

// ---------------------------------------------------------------------------
// Tool 3: plotato_compose
// ---------------------------------------------------------------------------

pub(super) fn parse_side(s: &str, field: &str) -> Result<Side, ToolError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "top" => Ok(Side::Top),
        "bottom" => Ok(Side::Bottom),
        "left" => Ok(Side::Left),
        "right" => Ok(Side::Right),
        other => Err(ToolError::validation(format!(
            "Invalid {field} {other:?}; expected 'top', 'bottom', 'left', or 'right'"
        ))),
    }
}

pub(super) fn parse_share_mode(s: &str, field: &str) -> Result<ShareMode, ToolError> {
    match s.trim().to_ascii_lowercase().as_str() {
        "none" => Ok(ShareMode::None),
        "auto" => Ok(ShareMode::Auto),
        "all" => Ok(ShareMode::All),
        "row" | "rows" => Ok(ShareMode::Row),
        "col" | "cols" | "column" | "columns" => Ok(ShareMode::Col),
        other => Err(ToolError::validation(format!(
            "Invalid {field} {other:?}; expected 'none', 'auto', 'all', 'row', or 'col'"
        ))),
    }
}

pub(super) fn parse_abc_location(s: &str) -> Result<AbcLocation, ToolError> {
    match s
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "upper_left_outer" | "ul_outer" => Ok(AbcLocation::UpperLeftOuter),
        "center_outer" => Ok(AbcLocation::CenterOuter),
        "upper_right_outer" | "ur_outer" => Ok(AbcLocation::UpperRightOuter),
        "outer_left" => Ok(AbcLocation::OuterLeft),
        "outer_right" => Ok(AbcLocation::OuterRight),
        "upper_left_inner" | "upper_left" | "ul" => Ok(AbcLocation::UpperLeftInner),
        "upper_center_inner" | "upper_center" | "uc" => Ok(AbcLocation::UpperCenterInner),
        "upper_right_inner" | "upper_right" | "ur" => Ok(AbcLocation::UpperRightInner),
        "lower_left_inner" | "lower_left" | "ll" => Ok(AbcLocation::LowerLeftInner),
        "lower_center_inner" | "lower_center" | "lc" => Ok(AbcLocation::LowerCenterInner),
        "lower_right_inner" | "lower_right" | "lr" => Ok(AbcLocation::LowerRightInner),
        other => Err(ToolError::validation(format!("Invalid abc.loc {other:?}"))),
    }
}

pub(super) fn parse_abc(val: Option<&Value>) -> Result<Option<AbcConfig>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            if s.trim().is_empty() {
                return Err(ToolError::validation("abc style string must be non-empty."));
            }
            Ok(Some(AbcConfig {
                style: s.clone(),
                ..AbcConfig::default()
            }))
        }
        Some(Value::Object(obj)) => {
            reject_unknown_keys(obj, &["style", "loc"], "plotato_compose.abc")?;
            let style = obj
                .get("style")
                .and_then(Value::as_str)
                .ok_or_else(|| ToolError::validation("abc.style must be a non-empty string."))?;
            if style.trim().is_empty() {
                return Err(ToolError::validation("abc.style must be non-empty."));
            }
            let loc = match obj.get("loc") {
                None | Some(Value::Null) => AbcLocation::UpperLeftOuter,
                Some(Value::String(s)) => parse_abc_location(s)?,
                Some(other) => {
                    return Err(ToolError::validation(format!(
                        "abc.loc must be a string, got {}",
                        json_type_name(other)
                    )));
                }
            };
            Ok(Some(AbcConfig {
                style: style.to_string(),
                loc,
            }))
        }
        Some(other) => Err(ToolError::validation(format!(
            "abc must be a string, object, or null, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn parse_positive_ratio_vec(
    val: Option<&Value>,
    key: &str,
) -> Result<Option<Vec<f64>>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(ToolError::validation(format!("{key} must not be empty.")));
            }
            let mut out = Vec::with_capacity(arr.len());
            for (idx, item) in arr.iter().enumerate() {
                let n = item.as_f64().ok_or_else(|| {
                    ToolError::validation(format!("{key}[{idx}] must be a positive number"))
                })?;
                if !n.is_finite() || n <= 0.0 {
                    return Err(ToolError::validation(format!(
                        "{key}[{idx}] must be finite and > 0, got {n}"
                    )));
                }
                out.push(n);
            }
            Ok(Some(out))
        }
        Some(other) => Err(ToolError::validation(format!(
            "{key} must be an array of positive numbers or null, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn parse_size_in(val: Option<&Value>) -> Result<Option<(f64, f64)>, ToolError> {
    match val {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(arr)) if arr.len() == 2 => {
            let w = arr[0].as_f64().ok_or_else(|| {
                ToolError::validation("size_in[0] must be a finite positive number")
            })?;
            let h = arr[1].as_f64().ok_or_else(|| {
                ToolError::validation("size_in[1] must be a finite positive number")
            })?;
            if !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 || w > 1000.0 || h > 1000.0
            {
                return Err(ToolError::validation(format!(
                    "size_in must be two finite values in (0, 1000], got [{w}, {h}]"
                )));
            }
            Ok(Some((w, h)))
        }
        Some(other) => Err(ToolError::validation(format!(
            "size_in must be a 2-element array [width_in, height_in] or null, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn is_tree_node_object(obj: &Map<String, Value>) -> bool {
    obj.contains_key("hstack")
        || obj.contains_key("vstack")
        || obj.contains_key("figure_id")
        || obj.contains_key("spec")
        || obj.contains_key("empty")
}

pub(super) fn parse_compose_leaf_spec(
    val: &Value,
    cache: &FigureCache,
    used_ids: &mut Vec<String>,
) -> Result<Option<FigureSpec>, ToolError> {
    match val {
        Value::Null => Ok(None),
        Value::String(fid) => {
            let cached = cache
                .peek(fid)
                .ok_or_else(|| {
                    ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                })?
                .clone();
            used_ids.push(fid.clone());
            Ok(Some(cached))
        }
        Value::Object(obj) => {
            if obj.contains_key("empty") {
                reject_unknown_keys(obj, &["empty"], "plotato_compose.node")?;
                let flag = obj.get("empty").and_then(Value::as_bool).ok_or_else(|| {
                    ToolError::validation("compose node `empty` must be boolean true")
                })?;
                if !flag {
                    return Err(ToolError::validation("compose node `empty` must be true"));
                }
                return Ok(None);
            }
            if obj.contains_key("figure_id") {
                reject_unknown_keys(obj, &["figure_id"], "plotato_compose.node")?;
                let fid = obj
                    .get("figure_id")
                    .and_then(Value::as_str)
                    .ok_or_else(|| {
                        ToolError::validation("compose node `figure_id` must be a string")
                    })?;
                let cached = cache
                    .peek(fid)
                    .ok_or_else(|| {
                        ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                    })?
                    .clone();
                used_ids.push(fid.to_string());
                return Ok(Some(cached));
            }
            if let Some(inner) = obj.get("spec") {
                reject_unknown_keys(obj, &["spec"], "plotato_compose.node")?;
                return Ok(Some(parse_figure_spec_value(inner)?));
            }
            Ok(Some(parse_figure_spec_value(val)?))
        }
        other => Err(ToolError::validation(format!(
            "Compose figure entry must be a figure_id string, FigureSpec object, or null spacer, got {}",
            json_type_name(other)
        ))),
    }
}

pub(super) fn parse_compose_node(
    val: &Value,
    cache: &FigureCache,
    used_ids: &mut Vec<String>,
    depth: usize,
) -> Result<ComposeNode, ToolError> {
    if depth > 32 {
        return Err(ToolError::validation(
            "Compose tree nesting exceeds maximum depth of 32.",
        ));
    }
    match val {
        Value::Null => Ok(ComposeNode::Empty),
        Value::String(fid) => {
            let cached = cache
                .peek(fid)
                .ok_or_else(|| {
                    ToolError::not_found(format!("Unknown or evicted figure_id: {fid:?}"))
                })?
                .clone();
            used_ids.push(fid.clone());
            Ok(ComposeNode::figure(cached))
        }
        Value::Array(items) => {
            if items.is_empty() {
                return Err(ToolError::validation("Compose list must not be empty."));
            }
            let mut children = Vec::with_capacity(items.len());
            for item in items {
                children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
            }
            Ok(ComposeNode::hstack(children))
        }
        Value::Object(obj) => {
            if obj.contains_key("hstack") && obj.contains_key("vstack") {
                return Err(ToolError::validation(
                    "Compose tree node cannot specify both `hstack` and `vstack`.",
                ));
            }
            if let Some(arr_val) = obj.get("hstack") {
                reject_unknown_keys(obj, &["hstack", "ratios"], "plotato_compose.hstack")?;
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| ToolError::validation("hstack must be an array"))?;
                if arr.is_empty() {
                    return Err(ToolError::validation("hstack must not be empty."));
                }
                let mut children = Vec::with_capacity(arr.len());
                for item in arr {
                    children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
                }
                let ratios = parse_positive_ratio_vec(obj.get("ratios"), "ratios")?;
                return Ok(ComposeNode::HStack { children, ratios });
            }
            if let Some(arr_val) = obj.get("vstack") {
                reject_unknown_keys(obj, &["vstack", "ratios"], "plotato_compose.vstack")?;
                let arr = arr_val
                    .as_array()
                    .ok_or_else(|| ToolError::validation("vstack must be an array"))?;
                if arr.is_empty() {
                    return Err(ToolError::validation("vstack must not be empty."));
                }
                let mut children = Vec::with_capacity(arr.len());
                for item in arr {
                    children.push(parse_compose_node(item, cache, used_ids, depth + 1)?);
                }
                let ratios = parse_positive_ratio_vec(obj.get("ratios"), "ratios")?;
                return Ok(ComposeNode::VStack { children, ratios });
            }
            match parse_compose_leaf_spec(val, cache, used_ids)? {
                Some(spec) => Ok(ComposeNode::figure(spec)),
                None => Ok(ComposeNode::Empty),
            }
        }
        other => Err(ToolError::validation(format!(
            "Invalid compose node type: {}",
            json_type_name(other)
        ))),
    }
}

/// Build a composed [`FigureSpec`] from a compose argument map without rendering or mutating `cache`.
pub(super) fn build_composed_spec(
    args: &Map<String, Value>,
    cache: &FigureCache,
) -> Result<(FigureSpec, Vec<String>), ToolError> {
    let figures_val = args
        .get("figures")
        .ok_or_else(|| ToolError::validation("`figures` is required for composition."))?;

    let direction = match args.get("direction") {
        None => "horizontal",
        Some(Value::String(s)) => s.as_str(),
        Some(other) => {
            return Err(ToolError::validation(format!(
                "direction must be 'horizontal' or 'vertical', got {}",
                json_type_name(other)
            )));
        }
    };
    let vertical_1d = match direction.trim().to_ascii_lowercase().as_str() {
        "horizontal" | "h" => false,
        "vertical" | "v" => true,
        other => {
            return Err(ToolError::validation(format!(
                "Invalid direction {other:?}; expected 'horizontal' or 'vertical'"
            )));
        }
    };

    let abc = parse_abc(args.get("abc"))?;
    let suptitle = require_optional_str(args, "suptitle")?.map(ToOwned::to_owned);
    let collect_legends = match require_optional_str(args, "collect_legends")? {
        Some(s) => Some(parse_side(s, "collect_legends")?),
        None => None,
    };
    let wspace_pt = require_optional_f64(args, "wspace_pt")?;
    if let Some(w) = wspace_pt
        && w < 0.0
    {
        return Err(ToolError::validation(format!(
            "wspace_pt must be >= 0, got {w}"
        )));
    }
    let hspace_pt = require_optional_f64(args, "hspace_pt")?;
    if let Some(h) = hspace_pt
        && h < 0.0
    {
        return Err(ToolError::validation(format!(
            "hspace_pt must be >= 0, got {h}"
        )));
    }
    let width_ratios = parse_positive_ratio_vec(args.get("width_ratios"), "width_ratios")?;
    let height_ratios = parse_positive_ratio_vec(args.get("height_ratios"), "height_ratios")?;
    let size_in = parse_size_in(args.get("size_in"))?;
    let share_x = match require_optional_str(args, "share_x")? {
        Some(s) => Some(parse_share_mode(s, "share_x")?),
        None => None,
    };
    let share_y = match require_optional_str(args, "share_y")? {
        Some(s) => Some(parse_share_mode(s, "share_y")?),
        None => None,
    };

    let opts = ComposeOptions {
        abc,
        suptitle,
        collect_legends,
        wspace_pt,
        hspace_pt,
        size_in,
        theme: None,
        align_labels: None,
        align_row_titles: None,
        share_x,
        share_y,
    };

    let mut used_ids: Vec<String> = Vec::new();
    let composed_spec: FigureSpec = match figures_val {
        Value::Array(outer) => {
            if outer.is_empty() {
                return Err(ToolError::validation("`figures` array must not be empty."));
            }
            let all_rows = outer.iter().all(Value::is_array);
            let any_rows = outer.iter().any(Value::is_array);
            if all_rows {
                let has_nested_tree = outer.iter().any(|row| {
                    row.as_array().is_some_and(|cells| {
                        cells.iter().any(|c| {
                            c.is_array()
                                || c.as_object().is_some_and(|m| {
                                    m.contains_key("hstack") || m.contains_key("vstack")
                                })
                        })
                    })
                });
                if has_nested_tree {
                    let mut row_nodes = Vec::with_capacity(outer.len());
                    for row_val in outer {
                        let Some(cells) = row_val.as_array() else {
                            return Err(ToolError::validation("Grid row must be an array."));
                        };
                        if cells.is_empty() {
                            return Err(ToolError::validation("Grid row must not be empty."));
                        }
                        let mut children = Vec::with_capacity(cells.len());
                        for cell in cells {
                            children.push(parse_compose_node(cell, cache, &mut used_ids, 1)?);
                        }
                        row_nodes.push(ComposeNode::HStack {
                            children,
                            ratios: width_ratios.clone(),
                        });
                    }
                    let root = ComposeNode::VStack {
                        children: row_nodes,
                        ratios: height_ratios,
                    };
                    compose_specs(&root, &opts)
                        .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
                } else {
                    let mut owned_rows: Vec<Vec<Option<FigureSpec>>> =
                        Vec::with_capacity(outer.len());
                    for row_val in outer {
                        let Some(cells) = row_val.as_array() else {
                            return Err(ToolError::validation("Grid row must be an array."));
                        };
                        let mut row_specs = Vec::with_capacity(cells.len());
                        for cell in cells {
                            row_specs.push(parse_compose_leaf_spec(cell, cache, &mut used_ids)?);
                        }
                        owned_rows.push(row_specs);
                    }
                    let ref_rows: Vec<Vec<Option<&FigureSpec>>> = owned_rows
                        .iter()
                        .map(|r| r.iter().map(|opt| opt.as_ref()).collect())
                        .collect();
                    compose_grid(
                        &ref_rows,
                        width_ratios.as_deref(),
                        height_ratios.as_deref(),
                        &opts,
                    )
                    .map_err(|e| ToolError::validation(format!("Grid composition failed: {e}")))?
                }
            } else if any_rows {
                return Err(ToolError::validation(
                    "Mixed 1D and 2D entries in `figures` array; use a uniform 2D array or explicit {hstack/vstack} tree.",
                ));
            } else {
                if !vertical_1d && height_ratios.is_some() {
                    return Err(ToolError::validation(
                        "height_ratios is not applicable to a 1D horizontal stack; use width_ratios or direction='vertical'.",
                    ));
                }
                if vertical_1d && width_ratios.is_some() {
                    return Err(ToolError::validation(
                        "width_ratios is not applicable to a 1D vertical stack; use height_ratios or direction='horizontal'.",
                    ));
                }
                let mut children = Vec::with_capacity(outer.len());
                for item in outer {
                    children.push(parse_compose_node(item, cache, &mut used_ids, 1)?);
                }
                let root = if vertical_1d {
                    ComposeNode::VStack {
                        children,
                        ratios: height_ratios,
                    }
                } else {
                    ComposeNode::HStack {
                        children,
                        ratios: width_ratios,
                    }
                };
                compose_specs(&root, &opts)
                    .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
            }
        }
        Value::Object(obj) if is_tree_node_object(obj) => {
            let mut root = parse_compose_node(figures_val, cache, &mut used_ids, 0)?;
            match &mut root {
                ComposeNode::HStack { children, ratios } => {
                    if height_ratios.is_some() {
                        return Err(ToolError::validation(
                            "height_ratios is not applicable to a root hstack tree; use ratios on nested vstack nodes or pass a 2D grid.",
                        ));
                    }
                    if let Some(wr) = width_ratios {
                        if ratios.is_some() {
                            return Err(ToolError::validation(
                                "Specify either node-local `ratios` or top-level `width_ratios` on a root hstack, not both.",
                            ));
                        }
                        if wr.len() != children.len() {
                            return Err(ToolError::validation(format!(
                                "width_ratios length ({}) must match root hstack child count ({}).",
                                wr.len(),
                                children.len()
                            )));
                        }
                        *ratios = Some(wr);
                    }
                }
                ComposeNode::VStack { children, ratios } => {
                    if width_ratios.is_some() {
                        return Err(ToolError::validation(
                            "width_ratios is not applicable to a root vstack tree; use ratios on nested hstack nodes or pass a 2D grid.",
                        ));
                    }
                    if let Some(hr) = height_ratios {
                        if ratios.is_some() {
                            return Err(ToolError::validation(
                                "Specify either node-local `ratios` or top-level `height_ratios` on a root vstack, not both.",
                            ));
                        }
                        if hr.len() != children.len() {
                            return Err(ToolError::validation(format!(
                                "height_ratios length ({}) must match root vstack child count ({}).",
                                hr.len(),
                                children.len()
                            )));
                        }
                        *ratios = Some(hr);
                    }
                }
                ComposeNode::Figure(_) | ComposeNode::Empty => {
                    if width_ratios.is_some() || height_ratios.is_some() {
                        return Err(ToolError::validation(
                            "width_ratios/height_ratios require an hstack, vstack, or array of figures.",
                        ));
                    }
                }
            }
            compose_specs(&root, &opts)
                .map_err(|e| ToolError::validation(format!("Composition failed: {e}")))?
        }
        other => {
            return Err(ToolError::validation(format!(
                "`figures` must be a 1D/2D array or compose tree object ({{hstack|vstack: ...}}), got {}",
                json_type_name(other)
            )));
        }
    };

    composed_spec
        .validate()
        .map_err(|e| ToolError::runtime(format!("Composed figure failed validation: {e}")))?;
    Ok((composed_spec, used_ids))
}

pub(super) fn handle_compose(
    args: &Map<String, Value>,
    cache: &mut FigureCache,
    allow_output_dir: Option<&Path>,
) -> Result<ToolOutput, ToolError> {
    reject_unknown_keys(
        args,
        &[
            "figures",
            "direction",
            "abc",
            "suptitle",
            "collect_legends",
            "wspace_pt",
            "hspace_pt",
            "width_ratios",
            "height_ratios",
            "size_in",
            "share_x",
            "share_y",
            "format",
            "dpi",
            "transparent",
            "output_path",
            "return_content",
        ],
        "plotato_compose",
    )?;

    let format = OutputFormat::parse(args)?;
    let dpi = require_dpi(args)?;
    let transparent = require_bool_default(args, "transparent", false)?;
    let output_path = require_optional_str(args, "output_path")?;
    let return_content = require_bool_default(args, "return_content", true)?;

    let (composed_spec, used_ids) = build_composed_spec(args, cache)?;

    let axes_count = composed_spec.axes.len();
    let grid_nrows = composed_spec.grid.nrows;
    let grid_ncols = composed_spec.grid.ncols;
    let provisional_id = cache.peek_next_id();

    let mut extra = Map::new();
    extra.insert("axes_count".to_string(), json!(axes_count));
    extra.insert(
        "grid".to_string(),
        json!({"nrows": grid_nrows, "ncols": grid_ncols}),
    );

    let fig = Figure::from_spec(composed_spec);
    let output = render_and_package_figure(
        &fig,
        provisional_id.clone(),
        format,
        dpi,
        transparent,
        output_path,
        return_content,
        allow_output_dir,
        Some(extra),
    )?;

    // Defer source LRU promotions and plate insertion until rendering AND output_path write succeed.
    for fid in &used_ids {
        cache.touch(fid);
    }
    let actual_id = cache.insert_figure(fig);
    debug_assert_eq!(actual_id, provisional_id);

    Ok(output)
}
