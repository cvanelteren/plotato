//! Thread-safe runtime custom font registration shared across Plotato rendering backends.
//!
//! Backends (`plotato-render-wgpu` CPU/WGPU text and `plotato-export-pdf`) observe
//! [`font_registry_generation`] to keep a zero-overhead fast path when no custom fonts have been
//! registered (`generation == 0`) and automatically invalidate cached font databases whenever
//! fonts are added or cleared at runtime.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use crate::StyleError;

#[derive(Default)]
struct FontRegistry {
    paths: Vec<PathBuf>,
    bytes: Vec<(String, Arc<Vec<u8>>)>,
    generation: u64,
}

static FONT_GENERATION: AtomicU64 = AtomicU64::new(0);
static FONT_REGISTRY: OnceLock<RwLock<FontRegistry>> = OnceLock::new();

fn registry() -> &'static RwLock<FontRegistry> {
    FONT_REGISTRY.get_or_init(|| RwLock::new(FontRegistry::default()))
}

#[inline]
fn font_error(message: impl Into<String>) -> StyleError {
    // Mapped onto an existing StyleError variant so `color.rs` stays untouched in Wave 5A.
    StyleError::InvalidColor(message.into())
}

/// Returns `true` if `path` has a supported OpenType/TrueType extension (`.ttf`, `.otf`, `.ttc`).
fn has_supported_font_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| {
            ext.eq_ignore_ascii_case("ttf")
                || ext.eq_ignore_ascii_case("otf")
                || ext.eq_ignore_ascii_case("ttc")
        })
}

/// Returns `true` if `header` begins with a recognized SFNT or TrueType Collection magic tag.
fn has_valid_font_magic(header: &[u8]) -> bool {
    if header.len() < 4 {
        return false;
    }
    matches!(
        &header[..4],
        [0x00, 0x01, 0x00, 0x00] | b"OTTO" | b"true" | b"typ1" | b"ttcf"
    )
}

fn validate_font_file(path: &Path) -> Result<PathBuf, StyleError> {
    let meta = fs::metadata(path).map_err(|err| {
        font_error(format!(
            "font file '{}' is not accessible: {err}",
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(font_error(format!(
            "font path '{}' is not a regular file",
            path.display()
        )));
    }
    if meta.len() == 0 {
        return Err(font_error(format!(
            "font file '{}' is empty",
            path.display()
        )));
    }

    if !has_supported_font_extension(path) {
        let mut header = [0u8; 4];
        let mut file = File::open(path).map_err(|err| {
            font_error(format!(
                "failed to read font file '{}': {err}",
                path.display()
            ))
        })?;
        let n = file.read(&mut header).map_err(|err| {
            font_error(format!(
                "failed to read header of font file '{}': {err}",
                path.display()
            ))
        })?;
        if n < 4 || !has_valid_font_magic(&header) {
            return Err(font_error(format!(
                "unsupported font file '{}' (expected .ttf, .otf, .ttc, or valid SFNT/TTC bytes)",
                path.display()
            )));
        }
    }

    fs::canonicalize(path).map_err(|err| {
        font_error(format!(
            "failed to canonicalize font file '{}': {err}",
            path.display()
        ))
    })
}

fn collect_font_files_recursive(
    dir: &Path,
    visited_dirs: &mut HashSet<PathBuf>,
    out: &mut Vec<PathBuf>,
) -> Result<(), StyleError> {
    let canonical_dir = fs::canonicalize(dir).map_err(|err| {
        font_error(format!(
            "failed to canonicalize font directory '{}': {err}",
            dir.display()
        ))
    })?;
    if !visited_dirs.insert(canonical_dir) {
        return Ok(());
    }

    let entries = fs::read_dir(dir).map_err(|err| {
        font_error(format!(
            "failed to read font directory '{}': {err}",
            dir.display()
        ))
    })?;

    let mut child_paths = Vec::new();
    for entry in entries {
        let Ok(entry) = entry else {
            continue;
        };
        child_paths.push(entry.path());
    }
    child_paths.sort();

    for path in child_paths {
        let Ok(meta) = fs::metadata(&path) else {
            continue;
        };
        if meta.is_dir() {
            let _ = collect_font_files_recursive(&path, visited_dirs, out);
        } else if meta.is_file()
            && meta.len() > 0
            && has_supported_font_extension(&path)
            && let Ok(canonical) = fs::canonicalize(&path)
        {
            out.push(canonical);
        }
    }
    Ok(())
}

/// Register a single font file (`.ttf`, `.otf`, `.ttc`, or valid SFNT/TTC font bytes).
///
/// Deduplicates by canonical filesystem path. Returns `Ok(1)` if newly registered, `Ok(0)` if
/// already registered, or `Err(StyleError)` if the file is missing, empty, or unsupported.
pub fn register_font_file(path: impl AsRef<Path>) -> Result<usize, StyleError> {
    let canonical = validate_font_file(path.as_ref())?;
    let mut reg = registry().write().unwrap_or_else(|e| e.into_inner());
    if reg.paths.iter().any(|existing| existing == &canonical) {
        return Ok(0);
    }
    reg.paths.push(canonical);
    reg.generation = reg.generation.saturating_add(1);
    FONT_GENERATION.store(reg.generation, Ordering::Release);
    Ok(1)
}

/// Recursively scan `dir` and register all `.ttf`, `.otf`, and `.ttc` font files found.
///
/// Deduplicates by canonical path and bumps the registry generation once if at least one new
/// font file is added. Returns the number of newly registered font files.
pub fn register_font_dir(dir: impl AsRef<Path>) -> Result<usize, StyleError> {
    let dir = dir.as_ref();
    let meta = fs::metadata(dir).map_err(|err| {
        font_error(format!(
            "font directory '{}' is not accessible: {err}",
            dir.display()
        ))
    })?;
    if !meta.is_dir() {
        return Err(font_error(format!(
            "font path '{}' is not a directory",
            dir.display()
        )));
    }

    let mut visited_dirs = HashSet::new();
    let mut candidates = Vec::new();
    collect_font_files_recursive(dir, &mut visited_dirs, &mut candidates)?;

    if candidates.is_empty() {
        return Ok(0);
    }

    let mut reg = registry().write().unwrap_or_else(|e| e.into_inner());
    let mut existing: HashSet<PathBuf> = reg.paths.iter().cloned().collect();
    let mut added = 0usize;
    for path in candidates {
        if existing.insert(path.clone()) {
            reg.paths.push(path);
            added += 1;
        }
    }

    if added > 0 {
        reg.generation = reg.generation.saturating_add(1);
        FONT_GENERATION.store(reg.generation, Ordering::Release);
    }
    Ok(added)
}

/// Register in-memory font bytes under an optional display/family `name`.
///
/// Empty byte slices are ignored and return `0`. If a non-empty `name` is already registered with
/// identical bytes, returns `0` without bumping the generation; if updated with new bytes or newly
/// inserted, bumps the generation and returns `1`.
pub fn register_font_bytes(name: impl Into<String>, bytes: Vec<u8>) -> usize {
    if bytes.is_empty() {
        return 0;
    }
    let name = name.into();
    let mut reg = registry().write().unwrap_or_else(|e| e.into_inner());

    if !name.is_empty() {
        if let Some((_, existing_bytes)) = reg
            .bytes
            .iter_mut()
            .find(|(existing_name, _)| existing_name == &name)
        {
            if existing_bytes.as_slice() == bytes.as_slice() {
                return 0;
            }
            *existing_bytes = Arc::new(bytes);
            reg.generation = reg.generation.saturating_add(1);
            FONT_GENERATION.store(reg.generation, Ordering::Release);
            return 1;
        }
    } else if reg.bytes.iter().any(|(existing_name, existing_bytes)| {
        existing_name.is_empty() && existing_bytes.as_slice() == bytes.as_slice()
    }) {
        return 0;
    }

    reg.bytes.push((name, Arc::new(bytes)));
    reg.generation = reg.generation.saturating_add(1);
    FONT_GENERATION.store(reg.generation, Ordering::Release);
    1
}

/// Return a snapshot of all registered custom font file paths in registration order.
pub fn registered_font_paths() -> Vec<PathBuf> {
    let reg = registry().read().unwrap_or_else(|e| e.into_inner());
    reg.paths.clone()
}

/// Return a snapshot of all registered in-memory font byte buffers in registration order.
pub fn registered_font_bytes() -> Vec<(String, Arc<Vec<u8>>)> {
    let reg = registry().read().unwrap_or_else(|e| e.into_inner());
    reg.bytes.clone()
}

/// Return the monotonic registry generation counter.
///
/// Returns `0` until at least one custom font has been registered, enabling a lock-free fast path
/// in rendering backends when no custom fonts are active.
#[inline]
pub fn font_registry_generation() -> u64 {
    FONT_GENERATION.load(Ordering::Acquire)
}

/// Clear all registered custom font paths and in-memory font byte buffers.
///
/// If any entries were present, monotonically increments [`font_registry_generation`] so backend
/// font caches invalidate stale entries immediately.
pub fn clear_registered_fonts() {
    let mut reg = registry().write().unwrap_or_else(|e| e.into_inner());
    if reg.paths.is_empty() && reg.bytes.is_empty() {
        return;
    }
    reg.paths.clear();
    reg.bytes.clear();
    reg.generation = reg.generation.saturating_add(1);
    FONT_GENERATION.store(reg.generation, Ordering::Release);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    static TEST_LOCK: Mutex<()> = Mutex::new(());
    static TEMP_COUNTER: AtomicUsize = AtomicUsize::new(0);

    struct RegistryResetGuard;

    impl Drop for RegistryResetGuard {
        fn drop(&mut self) {
            clear_registered_fonts();
        }
    }

    fn make_temp_dir(label: &str) -> PathBuf {
        let id = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "plotato_style_fonts_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn find_system_ttf() -> Option<PathBuf> {
        let candidates = [
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/noto/NotoSans-Regular.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            r"C:\Windows\Fonts\arial.ttf",
        ];
        candidates
            .iter()
            .map(PathBuf::from)
            .find(|path| path.is_file())
    }

    #[test]
    fn register_font_bytes_dedup_update_and_clear() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_registered_fonts();
        let _guard = RegistryResetGuard;

        let gen0 = font_registry_generation();
        assert_eq!(register_font_bytes("EmptyFont", Vec::new()), 0);
        assert_eq!(font_registry_generation(), gen0);
        assert!(registered_font_bytes().is_empty());

        let sfnt_a = vec![0x00, 0x01, 0x00, 0x00, 0xAA, 0xBB];
        assert_eq!(register_font_bytes("CustomA", sfnt_a.clone()), 1);
        let gen1 = font_registry_generation();
        assert!(gen1 > gen0);

        // Identical bytes under same name deduplicate without bumping generation.
        assert_eq!(register_font_bytes("CustomA", sfnt_a.clone()), 0);
        assert_eq!(font_registry_generation(), gen1);
        assert_eq!(registered_font_bytes().len(), 1);

        // Updating bytes under same name replaces entry and bumps generation.
        let sfnt_a2 = vec![b'O', b'T', b'T', b'O', 0xCC, 0xDD];
        assert_eq!(register_font_bytes("CustomA", sfnt_a2.clone()), 1);
        let gen2 = font_registry_generation();
        assert!(gen2 > gen1);
        let entries = registered_font_bytes();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].0, "CustomA");
        assert_eq!(entries[0].1.as_slice(), sfnt_a2.as_slice());

        clear_registered_fonts();
        let gen3 = font_registry_generation();
        assert!(gen3 > gen2);
        assert!(registered_font_bytes().is_empty());

        // Clearing an already-empty registry is a no-op.
        clear_registered_fonts();
        assert_eq!(font_registry_generation(), gen3);
    }

    #[test]
    fn register_font_file_validation_and_deduplication() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_registered_fonts();
        let _guard = RegistryResetGuard;

        let dir = make_temp_dir("file_validation");

        // Missing file -> error
        assert!(register_font_file(dir.join("missing.ttf")).is_err());

        // Directory passed to register_font_file -> error
        assert!(register_font_file(&dir).is_err());

        // Empty .ttf file -> error
        let empty_ttf = dir.join("empty.ttf");
        fs::write(&empty_ttf, b"").unwrap();
        assert!(register_font_file(&empty_ttf).is_err());

        // Non-font .txt file -> error
        let bad_txt = dir.join("notes.txt");
        fs::write(&bad_txt, b"plain text not a font").unwrap();
        assert!(register_font_file(&bad_txt).is_err());

        // Valid SFNT magic without standard extension -> accepted
        let raw_sfnt = dir.join("custom.fontbin");
        fs::write(&raw_sfnt, [0x00, 0x01, 0x00, 0x00, 0x00, 0x01]).unwrap();
        let gen_before = font_registry_generation();
        assert_eq!(register_font_file(&raw_sfnt).unwrap(), 1);
        assert!(font_registry_generation() > gen_before);
        // Duplicate path -> Ok(0)
        let gen_after_first = font_registry_generation();
        assert_eq!(register_font_file(&raw_sfnt).unwrap(), 0);
        assert_eq!(font_registry_generation(), gen_after_first);

        // Real system TTF font if available on this host
        if let Some(sys_ttf) = find_system_ttf() {
            assert_eq!(register_font_file(&sys_ttf).unwrap(), 1);
            assert_eq!(register_font_file(&sys_ttf).unwrap(), 0);
            let canonical = fs::canonicalize(&sys_ttf).unwrap();
            assert!(registered_font_paths().contains(&canonical));
        }

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn register_font_dir_scans_recursively_and_deduplicates() {
        let _lock = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear_registered_fonts();
        let _guard = RegistryResetGuard;

        let dir = make_temp_dir("dir_scan");
        let sub = dir.join("nested");
        fs::create_dir_all(&sub).unwrap();

        // Missing dir -> error
        assert!(register_font_dir(dir.join("does_not_exist")).is_err());

        let f1 = dir.join("alpha.ttf");
        let f2 = sub.join("beta.OTF");
        let f3 = sub.join("gamma.ttc");
        let ignored = dir.join("readme.txt");
        let empty = dir.join("empty.ttf");

        if let Some(sys_ttf) = find_system_ttf() {
            let real_bytes = fs::read(&sys_ttf).unwrap();
            fs::write(&f1, &real_bytes).unwrap();
        } else {
            fs::write(&f1, [0x00, 0x01, 0x00, 0x00, 0x10, 0x20]).unwrap();
        }
        fs::write(&f2, b"OTTOdummy").unwrap();
        fs::write(&f3, b"ttcfdummy").unwrap();
        fs::write(&ignored, b"ignore me").unwrap();
        fs::write(&empty, b"").unwrap();

        // Passing a file to register_font_dir -> error
        assert!(register_font_dir(&f1).is_err());

        let gen0 = font_registry_generation();
        let added = register_font_dir(&dir).unwrap();
        assert_eq!(added, 3);
        let gen1 = font_registry_generation();
        assert_eq!(gen1, gen0 + 1);
        assert_eq!(registered_font_paths().len(), 3);

        // Scanning again adds 0 and does not bump generation.
        assert_eq!(register_font_dir(&dir).unwrap(), 0);
        assert_eq!(font_registry_generation(), gen1);

        let _ = fs::remove_dir_all(&dir);
    }
}
