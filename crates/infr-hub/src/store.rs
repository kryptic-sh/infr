//! infr's on-disk model store — the **standard HuggingFace Hub cache** (`~/.cache/huggingface/hub`),
//! shared with llama.cpp, `huggingface_hub`, and `transformers`. So `infr run hf:org/repo:Q4_K_M` and
//! `llama-cli -hf org/repo:Q4_K_M` hit the same files — one download, no duplication:
//!
//! ```text
//! <hub>/models--<org>--<repo>/
//!   refs/main                       -> <commit>
//!   blobs/<sha256>                     the file bytes (content-addressed; bare hex, no prefix)
//!   snapshots/<commit>/<file.gguf>  -> ../../blobs/<sha256>   (symlink with the real filename)
//!   snapshots/<commit>/<dir>/<file.gguf> -> ../../../blobs/<sha256>
//! ```
//!
//! A file's `rfilename` may name a SUBDIRECTORY (unsloth ships its Dynamic quants as
//! `UD-Q4_K_XL/<model>.gguf`), so the snapshot mirrors the repo's tree and the link target carries
//! one `..` per level — exactly what `huggingface_hub` writes, which is what keeps the cache shared.

use crate::model_ref::ModelRef;
use infr_core::error::{Error, Result};
use std::{
    fs,
    path::{Path, PathBuf},
};

/// The `-NNNNN-of-MMMMM.gguf` expansion lives in [`infr_core::gguf_split`], not here: the GGUF
/// loader follows the same convention to find a model's other shards at open, and two parsers are
/// two conventions that can disagree about which files a model is. Re-exported so that the download
/// side names it through the store.
pub use infr_core::gguf_split::shard_set;

/// Default quant when an `hf:` ref gives only `org/repo` (matches llama.cpp's `-hf`).
pub const DEFAULT_QUANT: &str = "Q4_K_M";

/// The HuggingFace Hub cache.
pub struct Store {
    pub hub: PathBuf,
}

/// The OS-native cache an older infr may have written, or `None` to stay on `standard`.
///
/// Split out of `Store::legacy_hub_dir` so the decision is testable from literals: it takes the
/// OS-native base rather than reading it, and does no logging.
fn legacy_redirect(
    standard: &Path,
    named_by_env: bool,
    os_cache_home: Option<PathBuf>,
) -> Option<PathBuf> {
    if named_by_env || standard.exists() {
        return None;
    }
    os_cache_home
        .map(|b| b.join("huggingface").join("hub"))
        .filter(|p| p != standard && p.is_dir())
}

impl Store {
    /// Locate the Hugging Face hub cache, agreeing with `huggingface_hub` on every platform:
    /// `$HF_HUB_CACHE`, else `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else
    /// `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub`.
    ///
    /// **Agreeing matters more than being conventional.** The layout is not infr's to choose: the
    /// `models--org--repo/snapshots/<commit>/<file>` tree is `huggingface_hub`'s, llama.cpp reads
    /// the same one, and a user who ran `hf download` must not have to fetch the same model again.
    /// So this deliberately does NOT use each platform's native cache directory — `huggingface_hub`
    /// reads `$XDG_CACHE_HOME` and falls back to `~/.cache` on Windows and macOS too, with no
    /// `%LOCALAPPDATA%` or `~/Library/Caches` arm (verified against
    /// `huggingface_hub/constants.py`).
    ///
    /// A cache an older infr left in the OS-native location is still honoured when the standard
    /// one does not exist yet — see `Self::legacy_hub_dir`.
    pub fn discover() -> Result<Self> {
        let hf_hub_cache = std::env::var_os("HF_HUB_CACHE");
        let legacy_var = std::env::var_os("HUGGINGFACE_HUB_CACHE");
        let hf_home = std::env::var_os("HF_HOME");
        // A variable that NAMES a cache is the user's answer, and the migration below must not
        // second-guess it — pointing `HF_HOME` at an empty directory means "use this one", not
        // "go and find my old one".
        let named_by_env = [&hf_hub_cache, &legacy_var, &hf_home]
            .iter()
            .any(|v| v.as_ref().is_some_and(|s| !s.is_empty()));
        let hub = infr_plat::paths::hf_hub_cache_from(
            hf_hub_cache,
            legacy_var,
            hf_home,
            infr_plat::paths::cache_home(),
        )
        .ok_or_else(|| Error::Other("cannot determine cache directory".into()))?;
        Ok(Self {
            hub: Self::legacy_hub_dir(hub, named_by_env),
        })
    }

    /// Redirect to a cache an OLDER infr wrote to the OS-native directory, but only while the
    /// standard location does not exist.
    ///
    /// An older infr fell back to `dirs::cache_dir()` — the same path on Linux, but
    /// `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows. Using the standard location
    /// without looking would leave those models on disk, unseen, and re-download them. The redirect
    /// is one-way and conditional, so a fresh install and anyone already on the standard path are
    /// unaffected, and it disappears by itself once the standard directory exists.
    fn legacy_hub_dir(standard: PathBuf, named_by_env: bool) -> PathBuf {
        let Some(legacy) =
            legacy_redirect(&standard, named_by_env, infr_plat::paths::os_cache_home())
        else {
            return standard;
        };
        tracing::warn!(
            "using the Hugging Face cache at {} left by an older infr; the standard location is \
             {}. Move it there (or set HF_HOME) — this fallback stops applying as soon as the \
             standard directory exists.",
            legacy.display(),
            standard.display(),
        );
        legacy
    }

    /// `<hub>/models--<org>--<repo>` — the HF Hub repo dir (HF replaces `/` with `--`).
    ///
    /// `repo` is validated first and refused unless it is a Hugging Face repo id (`name` or
    /// `org/name`, of ASCII letters, digits, `-`, `_` and `.`): it names a directory inside the
    /// cache, and only `/` is rewritten, so any other separator in it — `\` on Windows — would
    /// otherwise carry `..` straight out of the cache.
    pub fn repo_dir(&self, repo: &str) -> Result<PathBuf> {
        let repo = check_repo_id(repo)?;
        Ok(self
            .hub
            .join(format!("models--{}", repo.replace('/', "--"))))
    }

    /// Resolve a cached GGUF for `repo` selecting `sel` (a quant like `Q4_K_M`, or an explicit
    /// `*.gguf` filename; `None` → `DEFAULT_QUANT`). Uses `pick_gguf` with fallback disabled so
    /// a bare `org/repo` ref matches only `DEFAULT_QUANT` (`Q4_K_M`, exact or loose/sharded) and
    /// never silently runs some other cached quant instead of fetching the default quant. Snapshots
    /// are tried in `refs/main` (`Self::ordered_snapshots`) order first. A sharded GGUF only counts
    /// as cached when the WHOLE shard set is present (a lone shard 1 fails at load), and its blobs
    /// must not be dangling (garbage-collected).
    ///
    /// A snapshot with no model GGUF (`mmproj` projector GGUFs are ignored) that holds a whole
    /// Hugging Face model directory (config, tokenizer and every weight file) resolves to the
    /// snapshot directory itself, when no selector was given: that is what the download path pulls
    /// from a repo without a model GGUF.
    pub fn resolve_repo(&self, repo: &str, sel: Option<&str>) -> Option<PathBuf> {
        for snap in self.ordered_snapshots(repo) {
            let names = snapshot_ggufs(&snap);
            let Some(chosen) = pick_gguf(&names, sel, false) else {
                let has_model_gguf = names.iter().any(|n| !is_mmproj(n));
                if !has_model_gguf && sel.is_none() && crate::hf_dir::cached(&snap) {
                    return Some(snap);
                }
                continue;
            };
            // Every shard of the chosen file must be present (and non-dangling) to be usable; hand
            // back the canonical first shard (what a GGUF loader opens), matching the download path.
            let set = shard_set(&chosen);
            if set.iter().all(|f| snap.join(f).exists()) {
                let first = set.first().expect("`shard_set` returns no empty set");
                return Some(snap.join(first));
            }
        }
        None
    }

    /// The cached file named exactly `file` in any snapshot of `repo`, `refs/main`'s first — no
    /// quant matching or loose substring lookup, unlike [`Self::resolve_repo`]. For callers that
    /// need one specific file or nothing, such as a model-gated test whose golden belongs to that
    /// file.
    #[cfg(any(test, feature = "test-support"))]
    pub(crate) fn snapshot_file(&self, repo: &str, file: &str) -> Option<PathBuf> {
        self.ordered_snapshots(repo)
            .into_iter()
            .map(|snap| snap.join(file))
            .find(|p| p.exists())
    }

    /// Snapshot dirs for `repo`, the one named by `refs/main` FIRST (when present), then the rest.
    /// HF leaves stale snapshots in place across commits, so preferring `refs/main` avoids returning
    /// an arbitrary older snapshot for the current model.
    fn ordered_snapshots(&self, repo: &str) -> Vec<PathBuf> {
        // An invalid repo id has no snapshots: nothing outside the cache is ever listed for it.
        let Ok(dir) = self.repo_dir(repo) else {
            return Vec::new();
        };
        let snaps = dir.join("snapshots");
        // A ref that is not a commit sha is ignored, as a missing one is: the snapshots are still
        // listed, so a damaged cache loses only the ordering hint, and the ref is never joined
        // onto `snapshots/` as a path.
        let main = fs::read_to_string(dir.join("refs").join("main"))
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| is_commit_sha(s));
        let mut out = Vec::new();
        if let Some(commit) = &main {
            let p = snaps.join(commit);
            if p.is_dir() {
                out.push(p);
            }
        }
        for e in fs::read_dir(&snaps).into_iter().flatten().flatten() {
            let p = e.path();
            if !p.is_dir() {
                continue;
            }
            let is_main = main
                .as_deref()
                .zip(p.file_name().and_then(|n| n.to_str()))
                .is_some_and(|(c, n)| c == n);
            if !is_main {
                out.push(p);
            }
        }
        out
    }

    /// If the referenced model already exists locally, return its GGUF path (or snapshot directory
    /// for a cached Hugging Face model directory).
    pub fn resolve(&self, r: &ModelRef) -> Result<Option<PathBuf>> {
        Ok(match r {
            ModelRef::Path(p) => p.exists().then(|| p.clone()),
            ModelRef::Repo { repo, sel } => self.resolve_repo(repo, sel.as_deref()),
        })
    }
}

/// A git commit id as `huggingface_hub` accepts one: exactly 40 lowercase hex digits. Spelled out
/// rather than `is_ascii_hexdigit`, which also takes uppercase. The name of a `snapshots/<commit>/`
/// directory, whether it came from the Hub API or from `refs/main` on disk.
pub fn is_commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Accept `repo` only as a Hugging Face repo id: `name` or `org/name`, each part non-empty, not `.`
/// or `..`, and made of ASCII letters and digits, `-`, `_` and `.` — the characters the Hub
/// allows in a repo id. No part holds `--` or starts or ends with `-`: a cache directory's name
/// writes `/` as `--` ([`Store::repo_dir`]), so two ids could otherwise share one directory, and
/// the name could not be read back into its id.
///
/// The same rule on every OS, so a `\`, a drive prefix (`C:`), or a rooted path is refused on Linux
/// too: an id is not a path, and judging it with the host's path parser is how `org\..\..\x`
/// passes on one platform and escapes the cache on another.
pub fn check_repo_id(repo: &str) -> Result<&str> {
    let parts: Vec<&str> = repo.split('/').collect();
    let ok = (1..=2).contains(&parts.len())
        && parts.iter().all(|p| {
            !p.is_empty()
                && *p != "."
                && *p != ".."
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        });
    if !ok {
        return Err(Error::Other(format!(
            "invalid Hugging Face repo id {repo:?}: expected `org/name` made of ASCII letters, \
             digits, '-', '_' and '.'"
        )));
    }
    if parts
        .iter()
        .any(|p| p.contains("--") || p.starts_with('-') || p.ends_with('-'))
    {
        return Err(Error::Other(format!(
            "invalid Hugging Face repo id {repo:?}: an owner or name may not contain '--', nor \
             start or end with '-'"
        )));
    }
    Ok(repo)
}

/// How many directory levels below a snapshot root are descended when listing its GGUFs.
///
/// A snapshot mirrors the repo's own tree, and real GGUF repos put weights either at the root or one
/// directory down (unsloth's `UD-Q4_K_XL/`, `BF16/`, `Q4_K_M/` Dynamic-quant dirs; `original/` on
/// some conversions). Three levels covers those with room to spare while keeping the walk cheap and
/// bounded — this runs on the `infr run` fast path, once per snapshot, and must not turn into a full
/// traversal of whatever an arbitrary repo happens to ship.
const MAX_SNAPSHOT_DEPTH: usize = 3;

/// Every `.gguf` in `snap`, named RELATIVE to the snapshot root (`UD-Q4_K_XL/model.gguf`).
///
/// Snapshot-relative — not bare basenames — because these names are fed to [`pick_gguf`], which
/// must return exactly what the download path's `pick_gguf` selected from the HF API's
/// `rfilename`s, and they are re-joined onto `snap` to test for existence. The listing is
/// recursive: one that was not would leave a subdirectory GGUF invisible to the cache check, and
/// `infr run` would download it again on every invocation.
fn snapshot_ggufs(snap: &Path) -> Vec<String> {
    let mut out = Vec::new();
    collect_ggufs(snap, "", 0, &mut out);
    out
}

fn collect_ggufs(dir: &Path, prefix: &str, depth: usize, out: &mut Vec<String>) {
    for e in fs::read_dir(dir).into_iter().flatten().flatten() {
        // `DirEntry::file_type` does NOT follow symlinks, which is what we want twice over: a
        // snapshot's GGUF entries are symlinks into `blobs/` (still files to us, and a dangling one
        // is caught later by the `exists()` shard check), and only a REAL directory is descended, so
        // a symlinked directory cannot send this walk round a cycle.
        let Ok(ft) = e.file_type() else { continue };
        let name = e.file_name().to_string_lossy().into_owned();
        let rel = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if ft.is_dir() {
            if depth < MAX_SNAPSHOT_DEPTH {
                collect_ggufs(&e.path(), &rel, depth + 1, out);
            }
            continue;
        }
        if rel.to_lowercase().ends_with(".gguf") {
            out.push(rel);
        }
    }
}

/// The final path component of an `rfilename` (`UD-Q4_K_XL/m.gguf` → `m.gguf`); the whole string
/// when it names no directory.
fn base_name(s: &str) -> &str {
    s.rsplit('/').next().unwrap_or(s)
}

/// How well a cached `.gguf` filename matches a selector.
enum Match {
    /// An explicit filename matched exactly, or the quant is the file's suffix (`…-Q4_K_M.gguf`).
    Exact,
    /// The quant appears somewhere in the name (weaker; e.g. an oddly-named or split file).
    Loose,
    No,
}

/// Pick the best `.gguf` from `names` for selector `sel` (quant or filename; `None` → default
/// quant). Shared by the download path ([`crate::listing`], with `allow_fallback = true`) and the
/// cache-hit path ([`Store::resolve_repo`], with `allow_fallback = false`).
///
/// Exact match wins; else a loose (substring) match; else — only for the *default* quant (no
/// explicit selector) when `allow_fallback` is `true` — a fallback file (llama.cpp's "fall back to
/// the first file", for remote repos that ship no `DEFAULT_QUANT`). The cache path passes
/// `allow_fallback = false` so a bare `org/repo` ref never silently runs another cached quant
/// instead of fetching the default quant. A quant selector and the fallback NEVER pick an `mmproj`
/// sidecar (a vision projector, not the LM weights); only an explicit `*.gguf` filename can name
/// one. The fallback prefers a real quant over an `F16`/`F32`/`BF16` master when both are present.
/// The names are sorted first, so the pick does not depend on the listing order.
pub fn pick_gguf(names: &[String], sel: Option<&str>, allow_fallback: bool) -> Option<String> {
    let want = sel.unwrap_or(DEFAULT_QUANT);
    // An explicit filename names its file, an `mmproj` projector included; a quant never selects one.
    let explicit_file = want.to_lowercase().ends_with(".gguf");
    // Sorted, so the choice does not depend on `read_dir`'s or the HF API's listing order.
    let mut names: Vec<&String> = names.iter().collect();
    names.sort();
    let mut loose: Option<&String> = None;
    let mut fallback_quant: Option<&String> = None; // a non-mmproj, non-float-master gguf
    let mut fallback_any: Option<&String> = None; // any non-mmproj gguf (incl. F16 masters)
    for n in names {
        if !n.to_lowercase().ends_with(".gguf") {
            continue;
        }
        if !explicit_file && is_mmproj(n) {
            continue;
        }
        match gguf_match(n, want) {
            Match::Exact => return Some(n.clone()),
            Match::Loose => loose = loose.or(Some(n)),
            Match::No => {}
        }
        if allow_fallback && sel.is_none() {
            fallback_any = fallback_any.or(Some(n));
            if !is_float_master(n) {
                fallback_quant = fallback_quant.or(Some(n));
            }
        }
    }
    if let Some(l) = loose {
        return Some(l.clone());
    }
    if allow_fallback && sel.is_none() {
        return fallback_quant.or(fallback_any).cloned();
    }
    None
}

/// The log line for a bare `repo` (no selector) whose download pick `chosen` is not the default
/// quant: the remote repo has no `DEFAULT_QUANT`, so the download fallback chose `chosen` and the
/// user is told which file. `None` when a selector was given or the default quant itself was
/// picked. Callers log it only where the file is actually used, once per run.
pub fn fallback_notice(repo: &str, sel: Option<&str>, chosen: &str) -> Option<String> {
    if sel.is_some() || !matches!(gguf_match(chosen, DEFAULT_QUANT), Match::No) {
        return None;
    }
    Some(format!(
        "no {DEFAULT_QUANT} in {repo}; using {chosen} (name a quant, `{repo}:<quant>`, to choose)"
    ))
}

/// True for an `mmproj` sidecar (multimodal projector: `mmproj-model-f16.gguf`,
/// `name.mmproj-Q8_0.gguf`, `model-mmproj-f16.gguf`) — never the language-model weights, so it must
/// not be served as the model. The base name carries an `mmproj` token (same boundaries as a quant,
/// see [`gguf_match`]) or starts with `mmproj`.
pub fn is_mmproj(name: &str) -> bool {
    let base = base_name(name);
    base.to_lowercase().starts_with("mmproj") || !matches!(gguf_match(base, "mmproj"), Match::No)
}

/// True when the file is a full-precision master (`F16`/`F32`/`BF16` on a token boundary) rather than
/// a real quant — deprioritised in the default fallback (a quant is what `infr run` wants).
fn is_float_master(name: &str) -> bool {
    matches!(gguf_match(name, "f16"), Match::Exact | Match::Loose)
        || matches!(gguf_match(name, "f32"), Match::Exact | Match::Loose)
        || matches!(gguf_match(name, "bf16"), Match::Exact | Match::Loose)
}

/// Match a cached `.gguf` filename against a selector (an explicit `*.gguf` name, or a quant).
///
/// The quant must sit on **token boundaries** in the filename, else neighbouring formats collide:
/// `…-PQ2_0.gguf` / `…-TQ2_0.gguf` / `…-Q2_0_g64.gguf` are all DIFFERENT weight layouts from `Q2_0`
/// and must never satisfy a `Q2_0` selector. A token starts after `-`/`_`/`.` (or the name start) and
/// ends before `-`/`.` (or the stem end) — `_` does not end it, since quant names embed it (`Q4_K_M`).
///
/// An explicit `*.gguf` selector matches either the full `rfilename` OR its final path component,
/// so `org/repo:Qwen3-30B-UD-Q4_K_XL.gguf` still selects the API's
/// `UD-Q4_K_XL/Qwen3-30B-UD-Q4_K_XL.gguf` — a user reading the repo's file list types the name they
/// see, not the directory it lives in.
fn gguf_match(fname: &str, sel: &str) -> Match {
    if sel.to_lowercase().ends_with(".gguf") {
        return if fname.eq_ignore_ascii_case(sel)
            || base_name(fname).eq_ignore_ascii_case(base_name(sel))
        {
            Match::Exact
        } else {
            Match::No
        };
    }
    let (f, q) = (fname.to_lowercase(), sel.to_lowercase());
    let Some(stem) = f.strip_suffix(".gguf") else {
        return Match::No;
    };
    let starts_token = |i: usize| i == 0 || matches!(stem.as_bytes()[i - 1], b'-' | b'_' | b'.');
    let ends_token = |i: usize| i == stem.len() || matches!(stem.as_bytes()[i], b'-' | b'.');

    let mut loose = false;
    for (i, _) in stem.match_indices(q.as_str()) {
        let end = i + q.len();
        if !starts_token(i) || !ends_token(end) {
            continue;
        }
        if end == stem.len() {
            return Match::Exact; // the quant IS the trailing token: `…-Q4_K_M.gguf`
        }
        loose = true; // a delimited hit elsewhere: split shards, `…-Q4_K_M-00001-of-00003.gguf`
    }
    if loose { Match::Loose } else { Match::No }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "store/store_tests.rs"]
mod tests;
