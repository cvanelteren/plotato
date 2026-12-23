use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Validate `raw_output_path` against the optional `allow_output_dir` sandbox and write `bytes`
/// atomically via a same-directory temporary file + rename.
///
/// Security guarantees:
/// - When `allow_output_dir` is `None`, all disk writes are rejected.
/// - Rejects empty/whitespace paths, embedded NUL bytes, trailing path separators, and `..`
///   traversal escaping `allow_output_dir`.
/// - Rejects `output_path == allow_output_dir` and any existing directory target.
/// - Rejects symlinks anywhere along the subpath inside `allow_output_dir` as well as a
///   symlink at the target path itself.
pub fn write_sandboxed_file(
    raw_output_path: &str,
    bytes: &[u8],
    allow_output_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let allowed_root = allow_output_dir.ok_or_else(|| {
        "File writes via output_path are disabled; start plotato-mcp with --allow-output-dir <DIR> to enable file writes.".to_string()
    })?;

    if raw_output_path.trim().is_empty() {
        return Err("output_path must be a non-empty file path.".to_string());
    }
    if raw_output_path.contains('\0') {
        return Err("output_path must not contain NUL bytes.".to_string());
    }
    if raw_output_path.ends_with('/') || raw_output_path.ends_with('\\') {
        return Err(format!(
            "output_path {raw_output_path:?} refers to a directory."
        ));
    }

    // Ensure the configured root exists and is a real directory, then canonicalize it.
    let root_meta = fs::metadata(allowed_root).map_err(|e| {
        format!(
            "Configured --allow-output-dir {} is unavailable: {e}",
            allowed_root.display()
        )
    })?;
    if !root_meta.is_dir() {
        return Err(format!(
            "Configured --allow-output-dir {} is not a directory.",
            allowed_root.display()
        ));
    }
    let canonical_root = fs::canonicalize(allowed_root).map_err(|e| {
        format!(
            "Failed to canonicalize --allow-output-dir {}: {e}",
            allowed_root.display()
        )
    })?;

    let req_path = Path::new(raw_output_path);
    let rel_components = resolve_relative_components(&canonical_root, req_path)?;
    if rel_components.is_empty() {
        return Err(format!(
            "output_path {raw_output_path:?} cannot be the allowed output directory itself."
        ));
    }

    // Walk every intermediate directory component under canonical_root, rejecting symlinks
    // and creating missing subdirectories strictly inside canonical_root.
    let mut cur = canonical_root.clone();
    let (dir_parts, file_name) = rel_components.split_at(rel_components.len() - 1);
    let file_name = &file_name[0];

    for part in dir_parts {
        cur.push(part);
        match fs::symlink_metadata(&cur) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!(
                        "output_path {raw_output_path:?} traverses a symlink ({}); symlink escapes are blocked.",
                        cur.display()
                    ));
                }
                if !meta.is_dir() {
                    return Err(format!(
                        "Parent component {} of output_path is not a directory.",
                        cur.display()
                    ));
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                fs::create_dir(&cur).map_err(|e| {
                    format!(
                        "Failed to create output subdirectory {}: {e}",
                        cur.display()
                    )
                })?;
            }
            Err(err) => {
                return Err(format!(
                    "Failed to inspect parent directory {}: {err}",
                    cur.display()
                ));
            }
        }
    }

    // Re-canonicalize parent directory and confirm it remains inside canonical_root.
    let canonical_parent = fs::canonicalize(&cur).map_err(|e| {
        format!(
            "Failed to canonicalize output parent directory {}: {e}",
            cur.display()
        )
    })?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err(format!(
            "output_path {raw_output_path:?} escapes allowed output directory {}.",
            canonical_root.display()
        ));
    }

    let final_path = canonical_parent.join(file_name);
    if final_path == canonical_root {
        return Err(format!(
            "output_path {raw_output_path:?} cannot be the allowed output directory itself."
        ));
    }

    // Reject an existing symlink or directory at the destination.
    match fs::symlink_metadata(&final_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "output_path {raw_output_path:?} points to a symlink; overwriting symlinks is blocked."
                ));
            }
            if meta.is_dir() {
                return Err(format!(
                    "output_path {raw_output_path:?} refers to an existing directory."
                ));
            }
        }
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
        Err(err) => {
            return Err(format!(
                "Failed to inspect output_path {}: {err}",
                final_path.display()
            ));
        }
    }

    // Atomic write via unique sibling temp file + rename.
    // Never delete a pre-existing file if `create_new` fails with AlreadyExists; retry with
    // a fresh monotonic suffix and only clean up a temp file that THIS call created.
    let pid = std::process::id();
    let mut created_tmp: Option<(PathBuf, fs::File)> = None;
    for _ in 0..64 {
        let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let candidate = canonical_parent.join(format!(".plotato_mcp_tmp_{pid}_{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                created_tmp = Some((candidate, file));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(err) => {
                return Err(format!("Failed to create temporary output file: {err}"));
            }
        }
    }

    let (tmp_path, mut file) = created_tmp.ok_or_else(|| {
        "Failed to allocate a unique temporary output file after 64 attempts.".to_string()
    })?;

    let write_res = (|| -> Result<(), String> {
        file.write_all(bytes)
            .map_err(|e| format!("Failed to write output bytes: {e}"))?;
        file.flush()
            .map_err(|e| format!("Failed to flush output file: {e}"))?;
        Ok(())
    })();
    drop(file);

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(rename_err) = fs::rename(&tmp_path, &final_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!(
            "Failed to finalize atomic write to {}: {rename_err}",
            final_path.display()
        ));
    }

    Ok(final_path)
}

/// Resolve `req_path` (relative or absolute) into normalized normal path components strictly
/// beneath `canonical_root`, rejecting any `..` escape above `canonical_root` and any absolute
/// path outside `canonical_root`.
fn resolve_relative_components(
    canonical_root: &Path,
    req_path: &Path,
) -> Result<Vec<std::ffi::OsString>, String> {
    let mut stack: Vec<std::ffi::OsString> = Vec::new();

    if req_path.is_absolute() {
        // Check if the requested path lexically starts with canonical_root OR if its deepest
        // existing prefix canonicalizes inside canonical_root (handling e.g. /tmp -> /private/tmp
        // on macOS when the caller passes an absolute path constructed via uncanonicalized root).
        let remainder: PathBuf = if let Ok(stripped) = req_path.strip_prefix(canonical_root) {
            stripped.to_path_buf()
        } else {
            // Walk up to find the longest existing ancestor and canonicalize it.
            let mut ancestor = req_path.to_path_buf();
            let mut tail: Vec<std::ffi::OsString> = Vec::new();
            loop {
                if ancestor.exists() {
                    break;
                }
                if let Some(name) = ancestor.file_name() {
                    tail.push(name.to_os_string());
                } else {
                    return Err(format!(
                        "output_path {} escapes allowed output directory {}.",
                        req_path.display(),
                        canonical_root.display()
                    ));
                }
                if !ancestor.pop() {
                    break;
                }
            }
            // Reject symlink traversal even on the existing portion inside root:
            let canon_anc = fs::canonicalize(&ancestor).map_err(|_| {
                format!(
                    "output_path {} escapes allowed output directory {}.",
                    req_path.display(),
                    canonical_root.display()
                )
            })?;
            let Ok(anc_rel) = canon_anc.strip_prefix(canonical_root) else {
                return Err(format!(
                    "output_path {} escapes allowed output directory {}.",
                    req_path.display(),
                    canonical_root.display()
                ));
            };
            let mut combined = anc_rel.to_path_buf();
            for part in tail.into_iter().rev() {
                combined.push(part);
            }
            // Also verify no intermediate component of the original path after root was a symlink:
            if let Ok(raw_rel) = req_path.strip_prefix(canonical_root) {
                raw_rel.to_path_buf()
            } else {
                combined
            }
        };

        // Now verify no `..` escapes canonical_root.
        for comp in remainder.components() {
            match comp {
                Component::Normal(s) => stack.push(s.to_os_string()),
                Component::CurDir => {}
                Component::ParentDir => {
                    if stack.pop().is_none() {
                        return Err(format!(
                            "output_path {} escapes allowed output directory {}.",
                            req_path.display(),
                            canonical_root.display()
                        ));
                    }
                }
                Component::RootDir | Component::Prefix(_) => {
                    return Err(format!(
                        "output_path {} contains an invalid path component.",
                        req_path.display()
                    ));
                }
            }
        }
        // Final safeguard for absolute paths containing symlinks to outside dirs inside existing prefix:
        // If req_path itself is under canonical_root lexically via raw symlink, check every existing prefix
        // starting from canonical_root after constructing the normalized path.
        // (The caller in write_sandboxed_file ALSO walks every component in `stack` checking symlink_metadata!)
        // Wait: what if `req_path` was `/tmp/root/symlink_to_outside/file.png` where `symlink_to_outside`
        // existed? `req_path.strip_prefix(canonical_root)` succeeded in the `if` branch above, so
        // `stack` contains `["symlink_to_outside", "file.png"]` and the caller's symlink_metadata walk
        // catches and rejects `symlink_to_outside`!
        // And what if `req_path` was `/uncanon_root/symlink_to_outside/file.png`? In the `else` branch,
        // `canon_anc` resolves to `/outside`, which fails `canon_anc.strip_prefix(canonical_root)`!
        return Ok(stack);
    }

    for comp in req_path.components() {
        match comp {
            Component::Normal(s) => stack.push(s.to_os_string()),
            Component::CurDir => {}
            Component::ParentDir => {
                if stack.pop().is_none() {
                    return Err(format!(
                        "output_path {} escapes allowed output directory {}.",
                        req_path.display(),
                        canonical_root.display()
                    ));
                }
            }
            Component::RootDir | Component::Prefix(_) => {
                return Err(format!(
                    "output_path {} contains an invalid path component.",
                    req_path.display()
                ));
            }
        }
    }

    Ok(stack)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "plotato_mcp_sandbox_{tag}_{}_{}",
            std::process::id(),
            TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn disabled_by_default() {
        let err = write_sandboxed_file("out.png", b"data", None).unwrap_err();
        assert!(err.contains("--allow-output-dir"));
    }

    #[test]
    fn allows_relative_and_nested_writes_and_blocks_escapes() {
        let root = make_temp_dir("basic");
        let saved = write_sandboxed_file("sub/fig.png", b"hello", Some(&root)).unwrap();
        assert_eq!(fs::read(&saved).unwrap(), b"hello");

        // Block parent traversal
        assert!(write_sandboxed_file("../escape.png", b"x", Some(&root)).is_err());
        assert!(write_sandboxed_file("sub/../../escape.png", b"x", Some(&root)).is_err());

        // Block output_path == allow_output_dir
        assert!(write_sandboxed_file(".", b"x", Some(&root)).is_err());
        assert!(write_sandboxed_file(&root.to_string_lossy(), b"x", Some(&root)).is_err());
        assert!(write_sandboxed_file("sub/", b"x", Some(&root)).is_err());
        assert!(write_sandboxed_file("sub", b"x", Some(&root)).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[cfg(unix)]
    #[test]
    fn blocks_symlink_dir_and_file_escapes() {
        use std::os::unix::fs::symlink;

        let root = make_temp_dir("sym_root");
        let outside = make_temp_dir("sym_outside");

        // Symlinked directory pointing outside
        let link_dir = root.join("escape_dir");
        symlink(&outside, &link_dir).unwrap();
        assert!(write_sandboxed_file("escape_dir/pwn.png", b"bad", Some(&root)).is_err());
        assert!(
            write_sandboxed_file(
                &link_dir.join("pwn.png").to_string_lossy(),
                b"bad",
                Some(&root)
            )
            .is_err()
        );

        // Symlinked file pointing outside
        let outside_file = outside.join("victim.png");
        fs::write(&outside_file, b"keep").unwrap();
        let link_file = root.join("victim_link.png");
        symlink(&outside_file, &link_file).unwrap();
        assert!(write_sandboxed_file("victim_link.png", b"bad", Some(&root)).is_err());
        assert_eq!(fs::read(&outside_file).unwrap(), b"keep");

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&outside);
    }

    #[test]
    fn preserves_preexisting_sibling_temp_file_on_collision() {
        let root = make_temp_dir("tmp_collision");
        let pid = std::process::id();
        let next_seq = TMP_COUNTER.load(Ordering::Relaxed);
        let sentinel = root.join(format!(".plotato_mcp_tmp_{pid}_{next_seq}"));
        fs::write(&sentinel, b"do-not-delete").unwrap();

        let saved = write_sandboxed_file("plot.json", b"{}", Some(&root)).unwrap();
        assert_eq!(fs::read(&saved).unwrap(), b"{}");
        assert!(
            sentinel.exists(),
            "pre-existing sibling temp file was deleted!"
        );
        assert_eq!(fs::read(&sentinel).unwrap(), b"do-not-delete");

        let _ = fs::remove_dir_all(&root);
    }
}
