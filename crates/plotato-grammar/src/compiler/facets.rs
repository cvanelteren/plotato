use super::*;

pub(super) fn resolve_facets(
    table: &Table,
    facet: &FacetSpec,
) -> Result<FacetLayout, GrammarError> {
    match facet {
        FacetSpec::None => Ok(FacetLayout {
            nrows: 1,
            ncols: 1,
            share_x: ShareMode::Auto,
            share_y: ShareMode::Auto,
            top_labels: Vec::new(),
            right_labels: Vec::new(),
            panels: vec![FacetPanel {
                row: 0,
                col: 0,
                title: None,
                rows: (0..table.nrows()).collect(),
            }],
        }),
        FacetSpec::Grid {
            rows,
            cols,
            share_x,
            share_y,
            row_order,
            col_order,
            margin_titles,
        } => {
            if rows.is_none() && cols.is_none() {
                return resolve_facets(table, &FacetSpec::None);
            }
            let row_levels: Vec<Option<String>> = if let Some(rcol) = rows {
                let col = table.require_column(rcol)?;
                let lvls = resolve_ordered_levels(col, row_order.as_deref());
                if lvls.is_empty() {
                    vec![Some("(empty)".to_string())]
                } else {
                    lvls.into_iter().map(Some).collect()
                }
            } else {
                vec![None]
            };
            let col_levels: Vec<Option<String>> = if let Some(ccol) = cols {
                let col = table.require_column(ccol)?;
                let lvls = resolve_ordered_levels(col, col_order.as_deref());
                if lvls.is_empty() {
                    vec![Some("(empty)".to_string())]
                } else {
                    lvls.into_iter().map(Some).collect()
                }
            } else {
                vec![None]
            };

            let nrows = row_levels.len().max(1);
            let ncols = col_levels.len().max(1);

            let mut row_idx_map: HashMap<String, usize> = HashMap::new();
            for (i, lvl) in row_levels.iter().enumerate() {
                if let Some(s) = lvl {
                    row_idx_map.insert(s.clone(), i);
                }
            }
            let mut col_idx_map: HashMap<String, usize> = HashMap::new();
            for (j, lvl) in col_levels.iter().enumerate() {
                if let Some(s) = lvl {
                    col_idx_map.insert(s.clone(), j);
                }
            }

            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); nrows * ncols];
            let r_col = rows.as_deref().and_then(|name| table.column(name));
            let c_col = cols.as_deref().and_then(|name| table.column(name));

            for idx in 0..table.nrows() {
                let ri = match r_col {
                    Some(col) => {
                        let Some(cat) = col.get_category(idx) else {
                            continue;
                        };
                        let Some(&i) = row_idx_map.get(&cat) else {
                            continue;
                        };
                        i
                    }
                    None => 0,
                };
                let ci = match c_col {
                    Some(col) => {
                        let Some(cat) = col.get_category(idx) else {
                            continue;
                        };
                        let Some(&j) = col_idx_map.get(&cat) else {
                            continue;
                        };
                        j
                    }
                    None => 0,
                };
                buckets[ri * ncols + ci].push(idx);
            }

            let use_margin = *margin_titles || (rows.is_some() && cols.is_some());
            let top_labels = if use_margin && cols.is_some() {
                let cname = cols.as_deref().unwrap_or("");
                col_levels
                    .iter()
                    .map(|lvl| format!("{cname} = {}", lvl.as_deref().unwrap_or("")))
                    .collect()
            } else {
                Vec::new()
            };
            let right_labels = if use_margin && rows.is_some() {
                let rname = rows.as_deref().unwrap_or("");
                row_levels
                    .iter()
                    .map(|lvl| format!("{rname} = {}", lvl.as_deref().unwrap_or("")))
                    .collect()
            } else {
                Vec::new()
            };

            let mut panels = Vec::with_capacity(nrows * ncols);
            for r in 0..nrows {
                for c in 0..ncols {
                    let title = if use_margin {
                        None
                    } else {
                        match (&rows, &cols, &row_levels[r], &col_levels[c]) {
                            (Some(rn), None, Some(rv), _) => Some(format!("{rn} = {rv}")),
                            (None, Some(cn), _, Some(cv)) => Some(format!("{cn} = {cv}")),
                            (Some(rn), Some(cn), Some(rv), Some(cv)) => {
                                Some(format!("{rn} = {rv} | {cn} = {cv}"))
                            }
                            _ => None,
                        }
                    };
                    panels.push(FacetPanel {
                        row: r,
                        col: c,
                        title,
                        rows: std::mem::take(&mut buckets[r * ncols + c]),
                    });
                }
            }

            Ok(FacetLayout {
                nrows,
                ncols,
                share_x: if *share_x {
                    ShareMode::All
                } else {
                    ShareMode::None
                },
                share_y: if *share_y {
                    ShareMode::All
                } else {
                    ShareMode::None
                },
                top_labels,
                right_labels,
                panels,
            })
        }
        FacetSpec::Wrap {
            by,
            ncol,
            scales,
            order,
        } => {
            let col = table.require_column(by)?;
            let mut levels = resolve_ordered_levels(col, order.as_deref());
            if levels.is_empty() {
                levels.push("(empty)".to_string());
            }
            let n_panels = levels.len();
            let ncols = match ncol {
                Some(n) if *n > 0 => (*n).min(n_panels),
                _ => {
                    if n_panels <= 3 {
                        n_panels
                    } else {
                        (n_panels as f64).sqrt().ceil() as usize
                    }
                }
            }
            .max(1);
            let nrows = n_panels.div_ceil(ncols).max(1);

            let lvl_map: HashMap<String, usize> = levels
                .iter()
                .enumerate()
                .map(|(i, s)| (s.clone(), i))
                .collect();
            let mut buckets: Vec<Vec<usize>> = vec![Vec::new(); n_panels];
            for idx in 0..table.nrows() {
                if let Some(cat) = col.get_category(idx)
                    && let Some(&p) = lvl_map.get(&cat)
                {
                    buckets[p].push(idx);
                }
            }

            let mut panels = Vec::with_capacity(n_panels);
            for (p, lvl) in levels.iter().enumerate() {
                panels.push(FacetPanel {
                    row: p / ncols,
                    col: p % ncols,
                    title: Some(format!("{by} = {lvl}")),
                    rows: std::mem::take(&mut buckets[p]),
                });
            }

            let (share_x, share_y) = match scales {
                FacetScales::Fixed => (ShareMode::All, ShareMode::All),
                FacetScales::Free => (ShareMode::None, ShareMode::None),
                FacetScales::FreeX => (ShareMode::None, ShareMode::All),
                FacetScales::FreeY => (ShareMode::All, ShareMode::None),
            };

            Ok(FacetLayout {
                nrows,
                ncols,
                share_x,
                share_y,
                top_labels: Vec::new(),
                right_labels: Vec::new(),
                panels,
            })
        }
    }
}
