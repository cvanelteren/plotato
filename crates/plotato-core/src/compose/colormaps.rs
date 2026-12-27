use super::*;

/// Parse trailing `_r`/`_R`/`_s`/`_S` modifiers using the exact parity rules of
/// [`FigureSpec::resolve_colormap`]. Returns `(base, rev, shift)` where `rev || shift`
/// is `true` iff at least one modifier remains active after toggling.
fn parse_cmap_modifiers(name: &str) -> (&str, bool, bool) {
    let mut base = name.trim();
    let mut rev = false;
    let mut shift = false;
    loop {
        if let Some(b) = base.strip_suffix("_r").or_else(|| base.strip_suffix("_R")) {
            rev = !rev;
            base = b;
        } else if let Some(b) = base.strip_suffix("_s").or_else(|| base.strip_suffix("_S")) {
            shift = !shift;
            base = b;
        } else {
            break;
        }
    }
    (base, rev, shift)
}

/// Exact-case lookup first, then case-insensitive fallback, matching
/// [`FigureSpec::resolve_colormap`].
fn lookup_custom_key<'a>(map: &'a HashMap<String, Vec<[u8; 4]>>, key: &str) -> Option<&'a String> {
    if let Some((k, _)) = map.get_key_value(key) {
        return Some(k);
    }
    map.keys().find(|k| k.eq_ignore_ascii_case(key))
}

fn collect_series_cmaps(series: &[SeriesSpec], out: &mut HashSet<String>) {
    for ser in series {
        let name_opt = match ser {
            SeriesSpec::Scatter {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Scatter3D {
                colormap: Some(cm), ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Barbs {
                colormap: Some(cm), ..
            } => Some(cm.as_str()),
            SeriesSpec::Image { colormap: cm, .. }
            | SeriesSpec::GeoRaster { colormap: cm, .. }
            | SeriesSpec::QuadMesh { colormap: cm, .. }
            | SeriesSpec::GeoMesh { colormap: cm, .. }
            | SeriesSpec::Contour { colormap: cm, .. }
            | SeriesSpec::Surface3D { colormap: cm, .. }
            | SeriesSpec::HexBin { colormap: cm, .. }
            | SeriesSpec::TriColor { colormap: cm, .. }
            | SeriesSpec::TriContour { colormap: cm, .. } => Some(cm.as_str()),
            SeriesSpec::Layer(l) => l.colormap_name(),
            _ => None,
        };
        if let Some(cm) = name_opt {
            let trimmed = cm.trim();
            if !trimmed.is_empty() {
                out.insert(trimmed.to_string());
            }
        }
    }
}

fn collect_axes_cmaps_recursive(ax: &AxesSpec, out: &mut HashSet<String>) {
    collect_series_cmaps(&ax.series, out);
    if let Some(tx) = &ax.twin_x {
        collect_axes_cmaps_recursive(tx, out);
    }
    if let Some(ty) = &ax.twin_y {
        collect_axes_cmaps_recursive(ty, out);
    }
    for twin in &ax.extra_twins {
        collect_axes_cmaps_recursive(twin, out);
    }
    for panel in &ax.panels {
        collect_axes_cmaps_recursive(&panel.axes, out);
    }
    for inset in &ax.insets {
        collect_axes_cmaps_recursive(&inset.axes, out);
    }
}

fn has_cmap_modifier_suffix(name: &str) -> bool {
    let trimmed = name.trim();
    parse_cmap_modifiers(trimmed).0.len() < trimmed.len()
}

/// Per-child resolved colormap binding summary matching [`FigureSpec::resolve_colormap`]
/// precedence: exact-case custom key first, then case-insensitive custom key, then
/// stripped `_r`/`_s` base custom key (ONLY when `rev || shift` remains active after toggling),
/// otherwise built-in colormap.
pub(super) struct ChildCmapUsage {
    /// For each custom key (in exact child registry casing), the sorted list of suffixes
    /// (`""`, `"_r"`, `"_s"`, `"_r_s"`, ...) used to reference it in this child.
    suffixes_by_key: HashMap<String, Vec<String>>,
}

pub(super) fn analyze_child_cmap_usage(child: &FigureSpec) -> (ChildCmapUsage, HashSet<String>) {
    let mut raw_refs = HashSet::new();
    for ax in &child.axes {
        collect_axes_cmaps_recursive(ax, &mut raw_refs);
    }
    for guide in &child.guides {
        if let GuideSpec::Colorbar { colormap, .. } = guide {
            let trimmed = colormap.trim();
            if !trimmed.is_empty() {
                raw_refs.insert(trimmed.to_string());
            }
        }
    }

    let mut suffixes_by_key: HashMap<String, Vec<String>> = HashMap::new();
    for k in child.custom_colormaps.keys() {
        suffixes_by_key.insert(k.clone(), Vec::new());
    }

    let mut builtin_reserved = HashSet::new();

    for raw in raw_refs {
        let trimmed = raw.trim();
        let exact_lower = trimmed.to_ascii_lowercase();
        // 1. Exact-case match first, then CI match in child's custom_colormaps (no suffix stripping).
        if let Some(exact_key) = lookup_custom_key(&child.custom_colormaps, trimmed) {
            let entry = suffixes_by_key.entry(exact_key.clone()).or_default();
            if !entry.iter().any(|s| s.is_empty()) {
                entry.push(String::new());
            }
            continue;
        }
        // 2. Strip trailing `_r`/`_R`/`_s`/`_S` modifiers using exact toggle parity:
        //    `spec.rs` ONLY resolves against custom base when `rev || shift` remains true.
        let (base, rev, shift) = parse_cmap_modifiers(trimmed);
        let suffix = &trimmed[base.len()..];
        let base_lower = base.to_ascii_lowercase();
        if (rev || shift)
            && let Some(base_key) = lookup_custom_key(&child.custom_colormaps, base)
        {
            let suf_lower = suffix.to_ascii_lowercase();
            let entry = suffixes_by_key.entry(base_key.clone()).or_default();
            if !entry.iter().any(|s| s == &suf_lower) {
                entry.push(suf_lower);
            }
            continue;
        }
        // 3. Built-in reference: reserve exact name globally, and also reserve `base_lower`
        //    when an active modifier (`rev || shift`) could otherwise match a custom base.
        builtin_reserved.insert(exact_lower);
        if (rev || shift) && !base_lower.is_empty() {
            builtin_reserved.insert(base_lower);
        }
    }

    for list in suffixes_by_key.values_mut() {
        list.sort();
    }

    (ChildCmapUsage { suffixes_by_key }, builtin_reserved)
}

pub(super) fn collect_builtin_reserved_keys(leaves: &[&FigureSpec]) -> HashSet<String> {
    let mut reserved = HashSet::new();
    for leaf in leaves {
        let (_, child_builtins) = analyze_child_cmap_usage(leaf);
        reserved.extend(child_builtins);
    }
    reserved
}

/// Rewrite a single colormap reference in a child figure using `child_custom` and
/// `key_map` (exact child key -> plate key) while strictly preserving
/// [`FigureSpec::resolve_colormap`] exact-case precedence and modifier toggle parity.
pub(super) fn rewrite_colormap_name(
    name: &mut String,
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    let trimmed = name.trim();
    if let Some(child_key) = lookup_custom_key(child_custom, trimmed) {
        if let Some(plate_key) = key_map.get(child_key)
            && plate_key != trimmed
        {
            *name = plate_key.clone();
        }
        return;
    }
    let (base, rev, shift) = parse_cmap_modifiers(trimmed);
    if (rev || shift)
        && let Some(child_key) = lookup_custom_key(child_custom, base)
    {
        let suffix = &trimmed[base.len()..];
        if let Some(plate_key) = key_map.get(child_key) {
            let rewritten = format!("{plate_key}{suffix}");
            if rewritten != trimmed {
                *name = rewritten;
            }
        }
    }
}

fn rewrite_series_colormaps(
    series: &mut [SeriesSpec],
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    for ser in series {
        match ser {
            SeriesSpec::Scatter {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Scatter3D {
                colormap: Some(cm), ..
            }
            | SeriesSpec::StreamPlot {
                colormap: Some(cm), ..
            }
            | SeriesSpec::Barbs {
                colormap: Some(cm), ..
            } => rewrite_colormap_name(cm, child_custom, key_map),
            SeriesSpec::Image { colormap: cm, .. }
            | SeriesSpec::GeoRaster { colormap: cm, .. }
            | SeriesSpec::QuadMesh { colormap: cm, .. }
            | SeriesSpec::GeoMesh { colormap: cm, .. }
            | SeriesSpec::Contour { colormap: cm, .. }
            | SeriesSpec::Surface3D { colormap: cm, .. }
            | SeriesSpec::HexBin { colormap: cm, .. }
            | SeriesSpec::TriColor { colormap: cm, .. }
            | SeriesSpec::TriContour { colormap: cm, .. } => {
                rewrite_colormap_name(cm, child_custom, key_map)
            }
            _ => {}
        }
    }
}

pub(super) fn rewrite_axes_colormaps_recursive(
    ax: &mut AxesSpec,
    child_custom: &HashMap<String, Vec<[u8; 4]>>,
    key_map: &HashMap<String, String>,
) {
    if child_custom.is_empty() || key_map.is_empty() {
        return;
    }
    rewrite_series_colormaps(&mut ax.series, child_custom, key_map);
    if let Some(tx) = &mut ax.twin_x {
        rewrite_axes_colormaps_recursive(tx, child_custom, key_map);
    }
    if let Some(ty) = &mut ax.twin_y {
        rewrite_axes_colormaps_recursive(ty, child_custom, key_map);
    }
    for twin in &mut ax.extra_twins {
        rewrite_axes_colormaps_recursive(twin, child_custom, key_map);
    }
    for panel in &mut ax.panels {
        rewrite_axes_colormaps_recursive(&mut panel.axes, child_custom, key_map);
    }
    for inset in &mut ax.insets {
        rewrite_axes_colormaps_recursive(&mut inset.axes, child_custom, key_map);
    }
}

impl ComposeState {
    fn has_plate_key_ci(&self, name: &str) -> bool {
        self.custom_colormaps
            .keys()
            .any(|k| k.eq_ignore_ascii_case(name))
    }

    /// Return `true` iff every non-empty suffix `s` in `used_suffixes` resolves cleanly
    /// via `FigureSpec::resolve_colormap(candidate + s)` to `(candidate, s)` with zero
    /// collision against existing literal plate keys.
    fn suffixes_safe_for_plate_key(&self, candidate: &str, used_suffixes: &[String]) -> bool {
        let has_nonempty_suffix = used_suffixes.iter().any(|s| !s.is_empty());
        if !has_nonempty_suffix {
            return true;
        }
        if has_cmap_modifier_suffix(candidate) {
            return false;
        }
        for s in used_suffixes {
            if s.is_empty() {
                continue;
            }
            let derived = format!("{candidate}{s}");
            if self.has_plate_key_ci(&derived) {
                return false;
            }
        }
        true
    }

    fn reserve_modified_refs(&mut self, plate_key: &str, used_suffixes: &[String]) {
        for s in used_suffixes {
            if !s.is_empty() {
                self.forbid_literal_keys_lower
                    .insert(format!("{plate_key}{s}").to_ascii_lowercase());
            }
        }
    }

    pub(super) fn merge_child_colormaps(
        &mut self,
        child: &FigureSpec,
        usage: &ChildCmapUsage,
    ) -> HashMap<String, String> {
        let mut renames = HashMap::new();
        if child.custom_colormaps.is_empty() {
            return renames;
        }
        // Process keys that have modified references (`_r`/`_s`/`_r_s`) BEFORE purely literal
        // keys within the same child so a child's modified `brand_r` reserves `"brand_r"`
        // before any literal key check, and sort deterministically within each bucket.
        let mut keys: Vec<&String> = child.custom_colormaps.keys().collect();
        keys.sort_by(|a, b| {
            let a_mod = usage
                .suffixes_by_key
                .get(*a)
                .is_some_and(|v| v.iter().any(|s| !s.is_empty()));
            let b_mod = usage
                .suffixes_by_key
                .get(*b)
                .is_some_and(|v| v.iter().any(|s| !s.is_empty()));
            b_mod.cmp(&a_mod).then_with(|| a.cmp(b))
        });

        for key in keys {
            let lut = &child.custom_colormaps[key];
            let used_suffixes: &[String] = usage
                .suffixes_by_key
                .get(key)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let key_lower = key.to_ascii_lowercase();

            // 1. Reuse an already-registered safe plate key with an identical LUT ONLY IF
            //    every suffix used by `(child, key)` resolves cleanly back to `(reused, s)`
            //    without being hijacked by an existing literal `reused + s` key or broken
            //    by suffix stripping on `reused`.
            let mut identical_matches: Vec<&String> = self
                .custom_colormaps
                .iter()
                .filter(|(ek, ev)| {
                    *ev == lut
                        && !self
                            .forbid_literal_keys_lower
                            .contains(&ek.to_ascii_lowercase())
                        && self.suffixes_safe_for_plate_key(ek, used_suffixes)
                })
                .map(|(ek, _)| ek)
                .collect();
            identical_matches.sort();
            if let Some(reused) = identical_matches
                .iter()
                .find(|ek| ek.as_str() == key.as_str())
                .or_else(|| {
                    identical_matches
                        .iter()
                        .find(|ek| ek.eq_ignore_ascii_case(key))
                })
                .or_else(|| identical_matches.first())
            {
                let reused_name = (*reused).clone();
                renames.insert(key.clone(), reused_name.clone());
                self.reserve_modified_refs(&reused_name, used_suffixes);
                continue;
            }

            // 2. Keep `key` verbatim if it is not forbidden as a literal key, not already
            //    registered on the plate, and all of its used modified references are safe.
            if !self.forbid_literal_keys_lower.contains(&key_lower)
                && !self.has_plate_key_ci(key)
                && self.suffixes_safe_for_plate_key(key, used_suffixes)
            {
                self.custom_colormaps.insert(key.clone(), lut.clone());
                self.reserve_modified_refs(key, used_suffixes);
                renames.insert(key.clone(), key.clone());
                continue;
            }

            // 3. Allocate a unique collision-free name `{key}__p{child_idx}` (with fallback suffix).
            let mut candidate = format!("{key}__p{}", self.child_idx);
            let mut suffix = 1usize;
            while self.has_plate_key_ci(&candidate)
                || self
                    .forbid_literal_keys_lower
                    .contains(&candidate.to_ascii_lowercase())
                || !self.suffixes_safe_for_plate_key(&candidate, used_suffixes)
            {
                candidate = format!("{key}__p{}_{suffix}", self.child_idx);
                suffix += 1;
            }
            self.custom_colormaps.insert(candidate.clone(), lut.clone());
            self.reserve_modified_refs(&candidate, used_suffixes);
            renames.insert(key.clone(), candidate);
        }
        renames
    }
}
