//! Fast, zero-copy TrueType/OpenType glyph advance & kerning metrics and shared font database
//! discovery via `fontdb` + `ttf-parser`.
//!
//! - Uses direct fast paths (`FAST_FONT_GROUPS`) for default sans-serif families so cold startup
//!   stays `< 1 ms` without scanning `/usr/share/fonts`.
//! - Respects runtime-registered custom fonts (`registered_font_paths` / `registered_font_bytes`,
//!   invalidated via `font_registry_generation()`) ahead of system fonts.
//! - Resolves comma-separated CSS/rc font stacks strictly in requested token order across
//!   `user_db -> fast_db -> lazy system_font_db()`.
//! - Precomputes an ASCII `[f64; 128]` advance table once per loaded face (~10 µs) and caches
//!   non-ASCII Unicode/Greek/Math/CJK glyph advances with automatic fallback font lookup.

mod ascii_shape;
mod candidates;
pub mod db;
mod metrics;
#[cfg(test)]
mod tests;

pub use ascii_shape::AsciiShapingTable;
pub use db::{
    FALLBACK_CJK_CANDIDATES, FALLBACK_MATH_CANDIDATES, FALLBACK_SANS_CANDIDATES, FAST_FONT_GROUPS,
    FAST_MATH_FONT_PATHS, MONO_CANDIDATES, SANS_CANDIDATES, SERIF_CANDIDATES, fast_system_font_db,
    is_cjk_family_name, is_default_sans_stack, is_default_sans_token,
    load_best_font_with_user_priority, load_best_normal_font_with, load_best_sans_with,
    load_fallback_cjk_with, load_fallback_math_with, load_fallback_sans_italic_with,
    load_fallback_sans_with, load_family_spec_ordered_with, load_mono_face_with,
    load_single_token_with, load_styled_face_with, query_family_with, registered_font_db,
    system_font_db,
};
pub use metrics::{
    CachedFontMetrics, measure_embedded_heros_width, measure_plain_run_width_real,
    resolve_font_metrics,
};
