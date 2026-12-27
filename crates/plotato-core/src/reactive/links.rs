//! Axis-link and 3D camera-link peer graph resolution across subplots.

use std::collections::BTreeMap;

use crate::spec::{AxesProjection, AxesSpec, FigureSpec, ShareMode};

/// Resolve linked 2D pan/zoom peers `(peer_axes_id, link_x, link_y)` for `axes_id`.
///
/// Merges explicit `InteractiveSpec::axis_links` groups with implicit `GridSpec::share_x` /
/// `share_y` (and `AxesSpec::share_group_{x,y}`) relationships when
/// `layout.link_shared_grid_axes` is enabled (the default).
pub fn resolve_axis_link_peers(spec: &FigureSpec, axes_id: usize) -> Vec<(usize, bool, bool)> {
    let mut peers: BTreeMap<usize, (bool, bool)> = BTreeMap::new();

    if let Some(ref inter) = spec.interactive {
        for link in &inter.axis_links {
            if link.axes_ids.contains(&axes_id) {
                for &peer_id in &link.axes_ids {
                    if peer_id == axes_id {
                        continue;
                    }
                    let entry = peers.entry(peer_id).or_insert((false, false));
                    entry.0 |= link.link_x;
                    entry.1 |= link.link_y;
                }
            }
        }
    }

    let link_grid = spec
        .interactive
        .as_ref()
        .is_none_or(|i| i.layout.link_shared_grid_axes);

    if link_grid
        && let Some(src) = spec.axes.iter().find(|a| a.id == axes_id)
        && is_2d_linkable(&src.projection)
    {
        for other in &spec.axes {
            if other.id == axes_id || !is_2d_linkable(&other.projection) {
                continue;
            }
            let share_x = shares_axis_x(src, other, spec.grid.share_x);
            let share_y = shares_axis_y(src, other, spec.grid.share_y);
            if share_x || share_y {
                let entry = peers.entry(other.id).or_insert((false, false));
                entry.0 |= share_x;
                entry.1 |= share_y;
            }
        }
    }

    peers
        .into_iter()
        .filter(|(_, (lx, ly))| *lx || *ly)
        .map(|(id, (lx, ly))| (id, lx, ly))
        .collect()
}

/// Resolve linked 3D / Globe3D camera peers `(peer_axes_id, sync_distance, sync_fov)` for `axes_id`.
pub fn resolve_camera_link_peers(spec: &FigureSpec, axes_id: usize) -> Vec<(usize, bool, bool)> {
    let mut peers: BTreeMap<usize, (bool, bool)> = BTreeMap::new();

    if let Some(ref inter) = spec.interactive {
        for link in &inter.camera_links {
            if link.axes_ids.contains(&axes_id) {
                for &peer_id in &link.axes_ids {
                    if peer_id == axes_id {
                        continue;
                    }
                    let entry = peers.entry(peer_id).or_insert((false, false));
                    entry.0 |= link.sync_distance;
                    entry.1 |= link.sync_fov;
                }
            }
        }
    }

    peers
        .into_iter()
        .map(|(id, (sd, sf))| (id, sd, sf))
        .collect()
}

fn is_2d_linkable(proj: &AxesProjection) -> bool {
    matches!(
        proj,
        AxesProjection::Cartesian2D | AxesProjection::Geo { .. } | AxesProjection::Wcs(_)
    )
}

fn shares_axis_x(a: &AxesSpec, b: &AxesSpec, mode: ShareMode) -> bool {
    if let (Some(ga), Some(gb)) = (a.share_group_x, b.share_group_x) {
        return ga == gb;
    }
    match mode {
        ShareMode::None => false,
        ShareMode::All => true,
        ShareMode::Auto | ShareMode::Col => {
            a.cell.col == b.cell.col && a.cell.colspan == b.cell.colspan
        }
        ShareMode::Row => a.cell.row == b.cell.row && a.cell.rowspan == b.cell.rowspan,
    }
}

fn shares_axis_y(a: &AxesSpec, b: &AxesSpec, mode: ShareMode) -> bool {
    if let (Some(ga), Some(gb)) = (a.share_group_y, b.share_group_y) {
        return ga == gb;
    }
    match mode {
        ShareMode::None => false,
        ShareMode::All => true,
        ShareMode::Auto | ShareMode::Row => {
            a.cell.row == b.cell.row && a.cell.rowspan == b.cell.rowspan
        }
        ShareMode::Col => a.cell.col == b.cell.col && a.cell.colspan == b.cell.colspan,
    }
}
