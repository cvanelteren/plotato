//! Precomputed ASCII glyph-ID, advance, and GPOS/kern pair-adjustment table for
//! bit-exact zero-HarfBuzz ASCII shaping on fonts without complex GSUB/GPOS transforms.
//!
//! Built once per loaded OpenType/TrueType face using `ttf-parser`. Any ASCII codepoint
//! covered by a default-enabled `GSUB` lookup (such as `liga` ligatures `fi`/`fl`) or by a
//! non-simple `GPOS` positioning rule is flagged in `unsafe_ascii_mask` so callers fall back
//! to full `rustybuzz` shaping for strings containing those bytes, preserving **100% bit-exact**
//! glyph IDs and advances across all strings.

use std::collections::HashMap;
use ttf_parser::Tag;
use ttf_parser::gpos::{PairAdjustment, PositioningSubtable, ValueRecord};
use ttf_parser::gsub::SubstitutionSubtable;
use ttf_parser::opentype_layout::{LayoutTable, LookupIndex};

const DFLT_TAG: Tag = Tag::from_bytes(b"DFLT");
const LATN_TAG: Tag = Tag::from_bytes(b"latn");

/// Default-enabled horizontal LTR GSUB features in HarfBuzz / `rustybuzz`.
const DEFAULT_GSUB_FEATURES: &[Tag] = &[
    Tag::from_bytes(b"abvs"),
    Tag::from_bytes(b"blws"),
    Tag::from_bytes(b"calt"),
    Tag::from_bytes(b"ccmp"),
    Tag::from_bytes(b"clig"),
    Tag::from_bytes(b"liga"),
    Tag::from_bytes(b"locl"),
    Tag::from_bytes(b"ltra"),
    Tag::from_bytes(b"ltrm"),
    Tag::from_bytes(b"pres"),
    Tag::from_bytes(b"psts"),
    Tag::from_bytes(b"rand"),
    Tag::from_bytes(b"rclt"),
    Tag::from_bytes(b"rlig"),
    Tag::from_bytes(b"rvrn"),
    Tag::from_bytes(b"stch"),
];

/// Default-enabled horizontal LTR GPOS features in HarfBuzz / `rustybuzz`.
const DEFAULT_GPOS_FEATURES: &[Tag] = &[
    Tag::from_bytes(b"abvm"),
    Tag::from_bytes(b"blwm"),
    Tag::from_bytes(b"curs"),
    Tag::from_bytes(b"dist"),
    Tag::from_bytes(b"kern"),
    Tag::from_bytes(b"mark"),
    Tag::from_bytes(b"mkmk"),
];

/// Precomputed ASCII shaping table for one OpenType/TrueType face.
pub struct AsciiShapingTable {
    units_per_em: f32,
    /// Glyph ID for ASCII bytes `0..128` (`0` means missing / `.notdef`).
    ascii_gids: [u16; 128],
    /// Unkerned horizontal advance in font design units for ASCII bytes `0..128`.
    ascii_advances: [u16; 128],
    /// Bit `b` is set if byte `b` cannot safely bypass full HarfBuzz shaping
    /// (non-printable ASCII, missing glyph, default GSUB coverage, or complex GPOS).
    unsafe_ascii_mask: u128,
    /// Exact horizontal pair-kerning delta in design units keyed by `((b0 as u16) << 7) | (b1 as u16)`.
    pair_kern_units: HashMap<u16, i16>,
}

impl AsciiShapingTable {
    /// Inspect `data` at `face_index` once and build an exact ASCII shaping table.
    pub fn from_bytes(data: &[u8], face_index: u32) -> Option<Self> {
        let face = ttf_parser::Face::parse(data, face_index).ok()?;
        let upem = face.units_per_em();
        if upem == 0 {
            return None;
        }
        // Variable fonts may have axis-dependent deltas; defer to full shaping.
        if face.is_variable() {
            return None;
        }
        // Apple AAT (`morx`/`mort`/`kerx`/`trak`/`ankr`) and Graphite (`Silf`) tables run
        // non-OpenType substitution/kerning pipelines in `rustybuzz` (common on macOS system
        // fonts such as Helvetica/SF); defer cleanly to full shaping when any are present.
        let raw = face.raw_face();
        for tag in [b"morx", b"mort", b"kerx", b"trak", b"ankr", b"Silf"] {
            if raw.table(Tag::from_bytes(tag)).is_some() {
                return None;
            }
        }

        let mut ascii_gids = [0_u16; 128];
        let mut ascii_advances = [0_u16; 128];
        // Mark all control chars (0..0x20) and DEL (0x7F) unsafe by default.
        let mut unsafe_ascii_mask: u128 = 0xFFFF_FFFF_u128 | (1_u128 << 127);

        for code in 0x20_u8..0x7F_u8 {
            if let Some(gid) = face.glyph_index(code as char)
                && gid.0 != 0
                && let Some(adv) = face.glyph_hor_advance(gid)
            {
                ascii_gids[code as usize] = gid.0;
                ascii_advances[code as usize] = adv;
            } else {
                unsafe_ascii_mask |= 1_u128 << code;
            }
        }

        // 1. Mark any ASCII glyph covered by a default-enabled GSUB lookup as unsafe.
        if let Some(gsub) = face.tables().gsub {
            let active_lookups = collect_active_lookups(&gsub, DEFAULT_GSUB_FEATURES);
            for lookup_idx in active_lookups {
                if let Some(lookup) = gsub.lookups.get(lookup_idx) {
                    for sub in lookup.subtables.into_iter::<SubstitutionSubtable<'_>>() {
                        let cov = sub.coverage();
                        for code in 0x20_u8..0x7F_u8 {
                            let gid = ascii_gids[code as usize];
                            if gid != 0 && cov.contains(ttf_parser::GlyphId(gid)) {
                                unsafe_ascii_mask |= 1_u128 << code;
                            }
                        }
                    }
                }
            }
        }

        // 2. Extract exact GPOS pair kerning (or mark complex GPOS glyphs unsafe).
        let mut pair_kern_units: HashMap<u16, i16> = HashMap::new();
        let mut has_gpos_kern = false;

        if let Some(gpos) = face.tables().gpos {
            let kern_tag = Tag::from_bytes(b"kern");
            has_gpos_kern = has_active_feature(&gpos, kern_tag);
            let active_lookups = collect_active_lookups(&gpos, DEFAULT_GPOS_FEATURES);
            for lookup_idx in active_lookups {
                let Some(lookup) = gpos.lookups.get(lookup_idx) else {
                    continue;
                };
                // Track pairs already matched by an earlier subtable in the same lookup
                // (OpenType applies at most one subtable per lookup per glyph position).
                let mut matched_in_lookup: HashMap<u16, ()> = HashMap::new();
                for sub in lookup.subtables.into_iter::<PositioningSubtable<'_>>() {
                    match sub {
                        PositioningSubtable::Pair(pair) => {
                            extract_gpos_pair_subtable(
                                pair,
                                &ascii_gids,
                                &mut unsafe_ascii_mask,
                                &mut matched_in_lookup,
                                &mut pair_kern_units,
                            );
                        }
                        other => {
                            let cov = other.coverage();
                            for code in 0x20_u8..0x7F_u8 {
                                let gid = ascii_gids[code as usize];
                                if gid != 0 && cov.contains(ttf_parser::GlyphId(gid)) {
                                    unsafe_ascii_mask |= 1_u128 << code;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. If GPOS has no `kern` feature, HarfBuzz applies legacy `kern` horizontal subtables.
        if !has_gpos_kern && let Some(kern) = face.tables().kern {
            for sub in kern.subtables {
                if sub.has_cross_stream || sub.variable {
                    // Conservatively defer to full shaping for exotic kern tables.
                    return None;
                }
                if !sub.horizontal {
                    continue;
                }
                for b0 in 0x20_u8..0x7F_u8 {
                    let g0 = ascii_gids[b0 as usize];
                    if g0 == 0 {
                        continue;
                    }
                    let lg = ttf_parser::GlyphId(g0);
                    for b1 in 0x20_u8..0x7F_u8 {
                        let g1 = ascii_gids[b1 as usize];
                        if g1 == 0 {
                            continue;
                        }
                        if let Some(delta) = sub.glyphs_kerning(lg, ttf_parser::GlyphId(g1))
                            && delta != 0
                        {
                            let key = (u16::from(b0) << 7) | u16::from(b1);
                            let entry = pair_kern_units.entry(key).or_insert(0);
                            *entry = entry.saturating_add(delta);
                        }
                    }
                }
            }
        }

        Some(Self {
            units_per_em: upem as f32,
            ascii_gids,
            ascii_advances,
            unsafe_ascii_mask,
            pair_kern_units,
        })
    }

    /// Shape `text` into `(glyph_id, normalized_x_advance, byte_index)` tuples if every byte is
    /// provably safe for the zero-HarfBuzz ASCII fast path.
    ///
    /// Returns `true` and fills `out` when fast-shaped; returns `false` (leaving `out` cleared)
    /// when full HarfBuzz/`rustybuzz` shaping is required.
    #[inline]
    pub fn shape_ascii(&self, text: &str, out: &mut Vec<(u16, f32, usize)>) -> bool {
        out.clear();
        let bytes = text.as_bytes();
        if bytes.is_empty() {
            return true;
        }
        let mask = self.unsafe_ascii_mask;
        for &b in bytes {
            if b >= 128 || (mask & (1_u128 << b)) != 0 {
                return false;
            }
        }

        let upem = self.units_per_em;
        let has_pairs = !self.pair_kern_units.is_empty();
        out.reserve(bytes.len());

        for i in 0..bytes.len() {
            let b = bytes[i];
            let gid = self.ascii_gids[b as usize];
            let mut adv = i32::from(self.ascii_advances[b as usize]);
            if has_pairs && i + 1 < bytes.len() {
                let key = (u16::from(b) << 7) | u16::from(bytes[i + 1]);
                if let Some(&kern) = self.pair_kern_units.get(&key) {
                    adv += i32::from(kern);
                }
            }
            out.push((gid, (adv as f32) / upem, i));
        }
        true
    }
}

#[inline]
fn is_simple_x_advance_only(v1: &ValueRecord<'_>, v2: &ValueRecord<'_>) -> bool {
    v1.x_placement == 0
        && v1.y_placement == 0
        && v1.y_advance == 0
        && v1.x_placement_device.is_none()
        && v1.y_placement_device.is_none()
        && v1.x_advance_device.is_none()
        && v1.y_advance_device.is_none()
        && v2.x_placement == 0
        && v2.y_placement == 0
        && v2.x_advance == 0
        && v2.y_advance == 0
        && v2.x_placement_device.is_none()
        && v2.y_placement_device.is_none()
        && v2.x_advance_device.is_none()
        && v2.y_advance_device.is_none()
}

fn extract_gpos_pair_subtable(
    pair: PairAdjustment<'_>,
    ascii_gids: &[u16; 128],
    unsafe_ascii_mask: &mut u128,
    matched_in_lookup: &mut HashMap<u16, ()>,
    pair_kern_units: &mut HashMap<u16, i16>,
) {
    match pair {
        PairAdjustment::Format1 { coverage, sets } => {
            for b0 in 0x20_u8..0x7F_u8 {
                let g0 = ascii_gids[b0 as usize];
                if g0 == 0 {
                    continue;
                }
                let Some(cov_idx) = coverage.get(ttf_parser::GlyphId(g0)) else {
                    continue;
                };
                let Some(pair_set) = sets.get(cov_idx) else {
                    continue;
                };
                for b1 in 0x20_u8..0x7F_u8 {
                    let g1 = ascii_gids[b1 as usize];
                    if g1 == 0 {
                        continue;
                    }
                    let Some((v1, v2)) = pair_set.get(ttf_parser::GlyphId(g1)) else {
                        continue;
                    };
                    let key = (u16::from(b0) << 7) | u16::from(b1);
                    if matched_in_lookup.contains_key(&key) {
                        continue;
                    }
                    matched_in_lookup.insert(key, ());
                    if !is_simple_x_advance_only(&v1, &v2) {
                        *unsafe_ascii_mask |= (1_u128 << b0) | (1_u128 << b1);
                    } else if v1.x_advance != 0 {
                        let entry = pair_kern_units.entry(key).or_insert(0);
                        *entry = entry.saturating_add(v1.x_advance);
                    }
                }
            }
        }
        PairAdjustment::Format2 {
            coverage,
            classes: (class1, class2),
            matrix,
        } => {
            for b0 in 0x20_u8..0x7F_u8 {
                let g0 = ascii_gids[b0 as usize];
                if g0 == 0 || !coverage.contains(ttf_parser::GlyphId(g0)) {
                    continue;
                }
                let c1 = class1.get(ttf_parser::GlyphId(g0));
                for b1 in 0x20_u8..0x7F_u8 {
                    let g1 = ascii_gids[b1 as usize];
                    if g1 == 0 {
                        continue;
                    }
                    let c2 = class2.get(ttf_parser::GlyphId(g1));
                    let Some((v1, v2)) = matrix.get((c1, c2)) else {
                        continue;
                    };
                    let key = (u16::from(b0) << 7) | u16::from(b1);
                    if matched_in_lookup.contains_key(&key) {
                        continue;
                    }
                    matched_in_lookup.insert(key, ());
                    if !is_simple_x_advance_only(&v1, &v2) {
                        *unsafe_ascii_mask |= (1_u128 << b0) | (1_u128 << b1);
                    } else if v1.x_advance != 0 {
                        let entry = pair_kern_units.entry(key).or_insert(0);
                        *entry = entry.saturating_add(v1.x_advance);
                    }
                }
            }
        }
    }
}

fn has_active_feature(table: &LayoutTable<'_>, target: Tag) -> bool {
    for script_tag in [LATN_TAG, DFLT_TAG] {
        let Some(script) = table.scripts.find(script_tag) else {
            continue;
        };
        let Some(lang) = script.default_language else {
            continue;
        };
        if let Some(req) = lang.required_feature
            && let Some(feat) = table.features.get(req)
            && feat.tag == target
        {
            return true;
        }
        for feat_idx in lang.feature_indices {
            if let Some(feat) = table.features.get(feat_idx)
                && feat.tag == target
            {
                return true;
            }
        }
    }
    false
}

/// Collect sorted unique lookup indices activated by `default_features` under `latn`/`DFLT`.
fn collect_active_lookups(table: &LayoutTable<'_>, default_features: &[Tag]) -> Vec<LookupIndex> {
    let mut lookups = Vec::new();
    // HarfBuzz picks `latn` for Latin ASCII text and `DFLT` for Common (digits/punct).
    // Checking the union of both default language systems ensures soundness for mixed strings.
    for script_tag in [LATN_TAG, DFLT_TAG] {
        let Some(script) = table.scripts.find(script_tag) else {
            continue;
        };
        let Some(lang) = script.default_language else {
            continue;
        };
        if let Some(req) = lang.required_feature
            && let Some(feat) = table.features.get(req)
        {
            lookups.extend(feat.lookup_indices);
        }
        for feat_idx in lang.feature_indices {
            if let Some(feat) = table.features.get(feat_idx)
                && default_features.contains(&feat.tag)
            {
                lookups.extend(feat.lookup_indices);
            }
        }
    }
    lookups.sort_unstable();
    lookups.dedup();
    lookups
}
