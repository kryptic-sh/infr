//! Shared workspace-source walk and hashing for the reference cache's build-time code fingerprint.
//!
//! Included by both `crates/infr-llama/build.rs` (which combines this with compiler/env/cfg
//! metadata) and `tolerance::oracle::tests` (which exercises the exact same walk against real and
//! synthetic trees so a walk regression cannot silently skip a directory).

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// Length-prefixed field written into `h`, so no two different `(tag, bytes)` streams collide.
pub fn write_field(h: &mut Sha256, tag: &str, bytes: &[u8]) {
    for part in [tag.as_bytes(), bytes] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
}

/// Sources that cannot change a reference value and so stay out of the fingerprint, each a file
/// or a directory (with everything under it) as a `<crate>/src/...` path with `/` separators,
/// beside the reason it is safe.
///
/// The rule is that the fingerprint covers what computes the reference, and when in doubt a source
/// stays in: a stale cached reference is the danger the cache is built against. Everything a
/// reference run is asked is in its entry's verbatim key (prompt ids, config, weights, emulation
/// table), so only code that turns a key into logits belongs in the hash; code that only judges
/// finished runs does not. The `oracle` tests hold every entry to the tree, to `infr-llama`'s
/// `tolerance` module, and to the few places that name it.
pub const EXCLUDED: &[(&str, &str)] = &[
    (
        "infr-llama/src/tolerance/known_defects.rs",
        "the known-defect matching classifies a finished run's failures; the reference path \
         never reads it",
    ),
    (
        "infr-llama/src/tolerance/known_defects",
        "the KNOWN_DEFECTS table, its checks and their tests sit under the matching; the \
         reference path never reads them",
    ),
    (
        "infr-llama/src/tolerance/order_floor.rs",
        "the shadow gate's per-row kl_max floor is a function of runs already computed; the \
         emulated orders it compares are chosen and computed elsewhere",
    ),
    (
        "infr-llama/src/tolerance/table/table_rows.rs",
        "the tolerance table's limit rows (TABLE and DEEP_TABLE) only judge finished runs; the \
         reference path never reads them",
    ),
    (
        "infr-llama/src/tolerance/offsets/budgets.rs",
        "the data-type offset budgets (BUDGETS) only judge offset reports; the reference path \
         never reads them",
    ),
    (
        "infr-llama/src/tolerance/shadow.rs",
        "the shadow gate evaluates finished runs; ShadowClass::report_takes_order_floor only \
         decides which emulated SumOrders to request, each keyed by its own table fingerprint",
    ),
    (
        "infr-llama/src/tolerance/shadow",
        "shadow bounds, classes and verdicts only classify and judge finished runs; none of them \
         can change a cached CPU reference value",
    ),
    (
        "infr-llama/src/tolerance/metrics.rs",
        "pure distance and top-1 scoring functions over finished logit rows; the reference path \
         never reads them",
    ),
    (
        "infr-llama/src/tolerance/metrics",
        "MoE routing comparison over finished selections; the reference path never reads it",
    ),
];

/// Whether `rel` (a `<crate>/src/...` path) is one of [`EXCLUDED`] or under one.
pub fn is_excluded(rel: &str) -> bool {
    EXCLUDED
        .iter()
        .any(|(path, _)| rel == *path || rel.strip_prefix(path).is_some_and(|r| r.starts_with('/')))
}

/// Hash the workspace manifest and lockfile under `root`, plus `Cargo.toml`, optional `build.rs`,
/// and every file or directory symlink under `src/` that [`EXCLUDED`] does not name, for each
/// crate in `reference_crates` under `crates`. `on_path` is called for each existing watched path,
/// including each crate directory so adding or removing an optional `build.rs` triggers a rerun
/// without emitting a missing `cargo:rerun-if-changed=` path (which Cargo treats as unconditionally
/// dirty). Returns `None` if a required file or source tree is missing or empty.
pub fn hash_workspace_sources(
    h: &mut Sha256,
    root: &Path,
    crates: &Path,
    reference_crates: &[&str],
    mut on_path: impl FnMut(&Path),
) -> Option<()> {
    for name in ["Cargo.toml", "Cargo.lock"] {
        let path = root.join(name);
        let bytes = std::fs::read(&path).ok()?;
        on_path(&path);
        write_field(h, name, &bytes);
    }
    for krate in reference_crates {
        let dir = crates.join(krate);
        if !dir.is_dir() {
            return None;
        }
        on_path(&dir);
        for name in ["Cargo.toml", "build.rs"] {
            let path = dir.join(name);
            if let Ok(bytes) = std::fs::read(&path) {
                on_path(&path);
                write_field(h, &format!("{krate}/{name}"), &bytes);
            } else if name == "Cargo.toml" {
                return None;
            }
        }
        let src = dir.join("src");
        let mut files = Vec::new();
        walk(&src, &mut files).ok()?;
        on_path(&src);
        if files.is_empty() {
            return None;
        }
        files.sort();
        for (file, linked_dir) in files {
            let rel = file.strip_prefix(&dir).ok()?;
            // `/` on every platform, so one tree hashes the same wherever it is checked out.
            let rel: Vec<_> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy())
                .collect();
            let rel = format!("{krate}/{}", rel.join("/"));
            if is_excluded(&rel) {
                continue;
            }
            match linked_dir {
                Some(target) => write_field(h, &format!("{rel} -> dir"), target.as_bytes()),
                None => write_field(h, &rel, &std::fs::read(&file).ok()?),
            }
        }
    }
    Some(())
}

/// Every file under `dir`, recursively, each with `None`; and every symlink to a directory with
/// the text of its target, which is not followed: a link loop would never end, and a tree that
/// links a directory in is hashed by where the link points, not by what is there today. A
/// symlink to a file is read as the file.
fn walk(dir: &Path, out: &mut Vec<(PathBuf, Option<String>)>) -> std::io::Result<()> {
    for e in std::fs::read_dir(dir)? {
        let path = e?.path();
        let is_link = std::fs::symlink_metadata(&path)?.file_type().is_symlink();
        if is_link && path.is_dir() {
            let target = std::fs::read_link(&path)?;
            out.push((path, Some(target.to_string_lossy().into_owned())));
        } else if path.is_dir() {
            walk(&path, out)?;
        } else {
            out.push((path, None));
        }
    }
    Ok(())
}
