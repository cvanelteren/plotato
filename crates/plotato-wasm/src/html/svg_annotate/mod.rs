mod axes;
mod groups;
mod scope;

#[cfg(test)]
pub(super) use groups::find_clip_open_in;
pub(super) use scope::annotate_and_scope_svg;
#[cfg(test)]
pub(super) use scope::write_scoped_svg_fragment;
