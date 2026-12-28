//! Pure-Rust FITS World Coordinate System (WCS) celestial projections (14 Paper II projections),
//! SIP polynomial distortions, ICRS/Galactic/Ecliptic frame transforms, curved celestial graticules,
//! frame overlays, sexagesimal formatting, and radio beam / angular scalebar geometry.

mod format;
mod grid;
mod project;
mod spec;
#[cfg(test)]
mod tests;

pub use format::{
    WcsGridOverlay, WcsSpineTick, format_angular_length, format_dec_sexagesimal, format_deg_coord,
    format_ra_sexagesimal,
};
pub use grid::{compute_wcs_grid, compute_wcs_overlay_grid};
pub use spec::{
    CelestialFrame, WcsBeamSpec, WcsOverlaySpec, WcsProjection, WcsScalebarSpec, WcsSip, WcsSpec,
    WcsTickFormat, transform_celestial_frame,
};
