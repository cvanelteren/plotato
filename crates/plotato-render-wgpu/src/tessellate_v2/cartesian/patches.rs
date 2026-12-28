//! Cartesian 2D reference and shape patch tessellation.

use plotato_core::PatchSpec;
use plotato_core::marks::try_lower_patch;
use plotato_style::HatchPattern;

use crate::tessellate::{DataMapper2D, MeshSink, SceneBuilder};

pub(crate) fn tessellate_span_reference_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| {
            matches!(
                p,
                PatchSpec::HSpan { zorder: None, .. } | PatchSpec::VSpan { zorder: None, .. }
            )
        })
        .cloned()
        .collect();
    if !refs.is_empty() {
        tessellate_patches_2d(sb, &refs, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_reference_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let refs: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && p.is_reference())
        .cloned()
        .collect();
    if !refs.is_empty() {
        tessellate_patches_2d(sb, &refs, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_shape_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let shapes: Vec<PatchSpec> = patches
        .iter()
        .filter(|p| p.zorder().is_none() && !p.is_reference())
        .cloned()
        .collect();
    if !shapes.is_empty() {
        tessellate_patches_2d(sb, &shapes, mapper, default_hatch);
    }
}

pub(crate) fn tessellate_patches_2d(
    sb: &mut SceneBuilder<'_>,
    patches: &[PatchSpec],
    mapper: &DataMapper2D<'_>,
    default_hatch: HatchPattern,
) {
    let theme = sb.theme;
    let mut sink = MeshSink::new(sb, mapper);
    for patch in patches {
        try_lower_patch(patch, default_hatch, theme, &mut sink);
    }
}
