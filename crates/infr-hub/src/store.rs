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
/// two conventions that can disagree about which files a model is. Re-exported at its old path so
/// the download side (`pull.rs`) names it where it uses it.
pub(crate) use infr_core::gguf_split::shard_set;

/// Default quant when an `hf:` ref gives only `org/repo` (matches llama.cpp's `-hf`).
pub(crate) const DEFAULT_QUANT: &str = "Q4_K_M";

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
    /// the same one, and a user who ran `hf download` must not have to fetch the same 30 GB again.
    /// So this deliberately does NOT use each platform's native cache directory —
    /// `huggingface_hub` reads `$XDG_CACHE_HOME` and falls back to `~/.cache` on Windows and macOS
    /// too, with no `%LOCALAPPDATA%` or `~/Library/Caches` arm (verified against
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
        Ok(Store {
            hub: Self::legacy_hub_dir(hub, named_by_env),
        })
    }

    /// Redirect to a cache an OLDER infr wrote to the OS-native directory, but only while the
    /// standard location does not exist.
    ///
    /// Before this agreed with `huggingface_hub`, the fallback was `dirs::cache_dir()` — the same
    /// path on Linux, but `~/Library/Caches` on macOS and `%LOCALAPPDATA%` on Windows. Switching
    /// without looking would leave those models on disk, unseen, and re-download them. The
    /// redirect is one-way and conditional, so a fresh install and anyone already on the standard
    /// path are unaffected, and it disappears by itself once the standard directory exists.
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
                return Some(snap.join(&set[0]));
            }
        }
        None
    }

    /// The cached file named exactly `file` in any snapshot of `repo`, `refs/main`'s first — no
    /// quant matching or loose substring lookup, unlike [`Self::resolve_repo`]. For callers that
    /// need one specific file or nothing, such as a model-gated test whose golden belongs to that
    /// file.
    pub fn snapshot_file(&self, repo: &str, file: &str) -> Option<PathBuf> {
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
pub(crate) fn is_commit_sha(s: &str) -> bool {
    s.len() == 40 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// Accept `repo` only as a Hugging Face repo id: `name` or `org/name`, each part non-empty, not `.`
/// or `..`, and made of ASCII letters and digits, `-`, `_` and `.` — the characters the Hub
/// allows in a repo id.
///
/// The same rule on every OS, so a `\`, a drive prefix (`C:`), or a rooted path is refused on Linux
/// too: an id is not a path, and judging it with the host's path parser is how `org\..\..\x`
/// passes on one platform and escapes the cache on another.
pub(crate) fn check_repo_id(repo: &str) -> Result<&str> {
    let parts: Vec<&str> = repo.split('/').collect();
    let ok = (1..=2).contains(&parts.len())
        && parts.iter().all(|p| {
            !p.is_empty()
                && *p != "."
                && *p != ".."
                && p.chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.'))
        });
    if ok {
        Ok(repo)
    } else {
        Err(Error::Other(format!(
            "invalid Hugging Face repo id {repo:?}: expected `org/name` made of ASCII letters, \
             digits, '-', '_' and '.'"
        )))
    }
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
/// Snapshot-relative — not bare basenames — because these names are fed to [`pick_gguf`], which must
/// return exactly what the download path's `pick_gguf` selected from the HF API's `rfilename`s, and
/// they are re-joined onto `snap` to test for existence. A NON-recursive listing here was the bug
/// that made a subdirectory GGUF invisible to the cache check, so `infr run` re-downloaded multiple
/// GB on every single invocation.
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
/// quant). Shared by the download path ([`crate::pull`], with `allow_fallback = true`) and the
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
pub(crate) fn pick_gguf(
    names: &[String],
    sel: Option<&str>,
    allow_fallback: bool,
) -> Option<String> {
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
pub(crate) fn fallback_notice(repo: &str, sel: Option<&str>, chosen: &str) -> Option<String> {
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
pub(crate) fn is_mmproj(name: &str) -> bool {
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
/// An explicit `*.gguf` selector matches either the full `rfilename` OR its final path component, so
/// `org/repo:Qwen3-30B-UD-Q4_K_XL.gguf` still selects the API's
/// `UD-Q4_K_XL/Qwen3-30B-UD-Q4_K_XL.gguf` — a user reading the repo's file list types the name they
/// see, not the directory it lives in, and before this an explicit filename could never match a
/// subdirectory GGUF at all.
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
    if loose {
        Match::Loose
    } else {
        Match::No
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Repo ids are judged component-wise and the same way on every OS: a backslash, a drive prefix
    /// or a `..` part is refused here on Linux too, where it would not escape, because on Windows
    /// it would.
    #[test]
    fn repo_ids_are_validated_component_wise() {
        let store = Store {
            hub: PathBuf::from("hub"),
        };
        for ok in ["org/repo", "unsloth/Qwen3-14B-GGUF", "gpt2", "a.b/c_d-1"] {
            let dir = store.repo_dir(ok).unwrap_or_else(|e| panic!("{ok}: {e}"));
            assert_eq!(dir.parent(), Some(Path::new("hub")), "{ok}");
        }
        assert_eq!(
            store.repo_dir("org/repo").unwrap(),
            Path::new("hub").join("models--org--repo")
        );
        for bad in [
            "",
            "org/",
            "/repo",
            "org/..",
            "../repo",
            "./repo",
            "org/repo/extra",
            "org\\..\\..\\evil",
            "C:/evil",
            "C:\\evil",
            "org/re po",
            "org/répo",
            "org/модель",
        ] {
            assert!(store.repo_dir(bad).is_err(), "{bad:?} was accepted");
        }
        // An invalid id lists nothing rather than reaching outside the cache.
        assert!(store.resolve_repo("org\\..\\..", None).is_none());
    }

    /// Build a fake HF Hub repo dir: blobs/<sha> + snapshots/<commit>/<file> -> blob + refs/main.
    ///
    /// `file` may name a subdirectory (`UD-Q4_K_XL/model.gguf`), exactly as an HF `rfilename` can:
    /// the parent is created and the link target is built by the SAME `blob_link_target` the real
    /// download path uses, so these fixtures stay byte-identical to a `huggingface_hub` tree and a
    /// wrong `..` depth shows up here as a dangling link.
    fn fake_hf(hub: &std::path::Path, repo: &str, commit: &str, file: &str, sha: &str) {
        let dir = hub.join(format!("models--{}", repo.replace('/', "--")));
        let blobs = dir.join("blobs");
        let snap = dir.join("snapshots").join(commit);
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snap).unwrap();
        fs::write(blobs.join(sha), b"fake gguf bytes").unwrap();
        let link = snap.join(file);
        fs::create_dir_all(link.parent().unwrap()).unwrap();
        infr_plat::link::link_blob(crate::pull::blob_link_target(file, sha), &link).unwrap();
        fs::create_dir_all(dir.join("refs")).unwrap();
        fs::write(dir.join("refs").join("main"), commit).unwrap();
    }

    fn store_at(hub: PathBuf) -> Store {
        Store { hub }
    }

    /// A snapshot holding a whole model directory resolves to the snapshot itself — with no
    /// selector only, since a directory has no quants — and one missing its weights does not.
    #[test]
    fn a_cached_model_directory_resolves_to_its_snapshot() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let store = store_at(hub.to_path_buf());
        fake_hf(hub, "Qwen/Qwen3-0.6B", "c1", "config.json", "aa");
        fake_hf(hub, "Qwen/Qwen3-0.6B", "c1", "tokenizer.json", "bb");
        assert_eq!(
            store.resolve_repo("Qwen/Qwen3-0.6B", None),
            None,
            "no weights yet"
        );
        fake_hf(hub, "Qwen/Qwen3-0.6B", "c1", "model.safetensors", "cc");
        let snap = hub.join("models--Qwen--Qwen3-0.6B/snapshots/c1");
        assert_eq!(store.resolve_repo("Qwen/Qwen3-0.6B", None), Some(snap));
        assert_eq!(store.resolve_repo("Qwen/Qwen3-0.6B", Some("Q4_K_M")), None);
    }

    /// An `mmproj` projector GGUF cached beside a safetensors model directory is not a model GGUF
    /// and must not stop the snapshot from resolving as a model directory.
    #[test]
    fn a_cached_model_directory_with_mmproj_resolves_to_its_snapshot() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let store = store_at(hub.to_path_buf());
        fake_hf(hub, "Qwen/Qwen3-VL", "c1", "config.json", "aa");
        fake_hf(hub, "Qwen/Qwen3-VL", "c1", "tokenizer.json", "bb");
        fake_hf(hub, "Qwen/Qwen3-VL", "c1", "model.safetensors", "cc");
        fake_hf(hub, "Qwen/Qwen3-VL", "c1", "mmproj-model-f16.gguf", "dd");
        let snap = hub.join("models--Qwen--Qwen3-VL/snapshots/c1");
        assert_eq!(
            store.resolve_repo("Qwen/Qwen3-VL", None),
            Some(snap.clone())
        );
        assert_eq!(store.resolve_repo("Qwen/Qwen3-VL", Some("Q4_K_M")), None);
        assert_eq!(
            store.resolve_repo("Qwen/Qwen3-VL", Some("mmproj-model-f16.gguf")),
            Some(snap.join("mmproj-model-f16.gguf"))
        );
    }

    /// A snapshot holding BOTH a complete safetensors model directory AND a non-default model GGUF
    /// must return `None` for a bare ref (triggering a Hub fetch for `Q4_K_M`), rather than falling
    /// through to the safetensors directory, while an explicit selector still finds the GGUF.
    #[test]
    fn a_mixed_snapshot_with_non_default_gguf_does_not_resolve_as_model_directory() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let store = store_at(hub.to_path_buf());
        fake_hf(hub, "Qwen/Qwen3-Mixed", "c1", "config.json", "aa");
        fake_hf(hub, "Qwen/Qwen3-Mixed", "c1", "tokenizer.json", "bb");
        fake_hf(hub, "Qwen/Qwen3-Mixed", "c1", "model.safetensors", "cc");
        fake_hf(hub, "Qwen/Qwen3-Mixed", "c1", "model-Q8_0.gguf", "dd");
        let snap = hub.join("models--Qwen--Qwen3-Mixed/snapshots/c1");
        assert_eq!(store.resolve_repo("Qwen/Qwen3-Mixed", None), None);
        assert_eq!(
            store.resolve_repo("Qwen/Qwen3-Mixed", Some("Q8_0")),
            Some(snap.join("model-Q8_0.gguf"))
        );
    }

    #[test]
    fn resolve_hf_default_quant() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        fake_hf(
            tmp.path(),
            "unsloth/Qwen3-14B-GGUF",
            "abc123",
            "Qwen3-14B-Q4_K_M.gguf",
            "deadbeef",
        );
        let store = store_at(tmp.path().to_path_buf());
        let got = store.resolve_repo("unsloth/Qwen3-14B-GGUF", None).unwrap();
        assert!(got.ends_with("Qwen3-14B-Q4_K_M.gguf"));
    }

    #[test]
    fn resolve_hf_quant_selector() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        fake_hf(hub, "u/r", "c", "model-Q4_K_M.gguf", "aa");
        fake_hf(hub, "u/r", "c", "model-Q8_0.gguf", "bb");
        let store = store_at(hub.to_path_buf());
        assert!(store
            .resolve_repo("u/r", Some("Q8_0"))
            .unwrap()
            .ends_with("model-Q8_0.gguf"));
        assert!(store
            .resolve_repo("u/r", Some("q4_k_m")) // case-insensitive
            .unwrap()
            .ends_with("model-Q4_K_M.gguf"));
    }

    /// prism-ml/Ternary-Bonsai-*-gguf ships Q2_0 next to PQ2_0 and Q2_0_g64 — all different layouts.
    /// A `Q2_0` selector must land on Q2_0 regardless of listing order, never on its neighbours.
    #[test]
    fn pick_gguf_quant_neighbours_never_collide() {
        let names: Vec<String> = [
            "Ternary-Bonsai-1.7B-F16.gguf",
            "Ternary-Bonsai-1.7B-PQ2_0.gguf",
            "Ternary-Bonsai-1.7B-Q2_0.gguf",
            "Ternary-Bonsai-1.7B-Q2_0_g64.gguf",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(
            pick_gguf(&names, Some("Q2_0"), false).as_deref(),
            Some("Ternary-Bonsai-1.7B-Q2_0.gguf")
        );
        assert_eq!(
            pick_gguf(&names, Some("PQ2_0"), false).as_deref(),
            Some("Ternary-Bonsai-1.7B-PQ2_0.gguf")
        );
        assert_eq!(
            pick_gguf(&names, Some("Q2_0_g64"), false).as_deref(),
            Some("Ternary-Bonsai-1.7B-Q2_0_g64.gguf")
        );
        // No Q2_0 in the repo at all → a PQ2_0/TQ2_0 sibling must NOT be served as a fallback.
        let only_p = vec!["Ternary-Bonsai-4B-TQ2_0.gguf".to_string()];
        assert_eq!(pick_gguf(&only_p, Some("Q2_0"), true), None);
    }

    #[test]
    fn pick_gguf_split_shards_are_loose() {
        let names: Vec<String> = ["m-Q4_K_M-00001-of-00002.gguf", "m-Q8_0.gguf"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            pick_gguf(&names, Some("Q4_K_M"), false).as_deref(),
            Some("m-Q4_K_M-00001-of-00002.gguf")
        );
        assert_eq!(
            pick_gguf(&names, None, false).as_deref(),
            Some("m-Q4_K_M-00001-of-00002.gguf")
        );
        // A quant that is a strict prefix of another must not match it.
        assert_eq!(pick_gguf(&names, Some("Q4_K"), true), None);
    }

    #[test]
    fn pick_gguf_excludes_mmproj_from_fallback() {
        // Repo ships an oddly-named weights file next to an mmproj projector. The download fallback
        // must pick the weights, never the mmproj; the cache lookup (no fallback) rejects both.
        let names: Vec<String> = ["mmproj-model-f16.gguf", "weird-weights.gguf"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            pick_gguf(&names, None, true).as_deref(),
            Some("weird-weights.gguf")
        );
        assert_eq!(pick_gguf(&names, None, false), None);
        // mmproj alone, no real weights → no fallback rather than the projector.
        assert_eq!(
            pick_gguf(&["mmproj-model-f16.gguf".to_string()], None, true),
            None
        );
    }

    fn owned(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_quant_selector_never_picks_an_mmproj_that_matches_it() {
        for sel in ["F16", "f16"] {
            for names in [
                ["mmproj-model-F16.gguf", "model-F16.gguf"],
                ["model-F16.gguf", "mmproj-model-F16.gguf"],
            ] {
                assert_eq!(
                    pick_gguf(&owned(&names), Some(sel), true).as_deref(),
                    Some("model-F16.gguf"),
                    "{names:?} {sel}"
                );
            }
        }
        // A loose hit (a split shard) is held to the same exclusion.
        assert_eq!(
            pick_gguf(
                &owned(&["mmproj-m-Q8_0-extra.gguf", "m-Q8_0-00001-of-00002.gguf"]),
                Some("Q8_0"),
                true,
            )
            .as_deref(),
            Some("m-Q8_0-00001-of-00002.gguf")
        );
        // Only a projector matches the quant → nothing, not the projector.
        assert_eq!(
            pick_gguf(&owned(&["mmproj-model-F16.gguf"]), Some("F16"), true),
            None
        );
    }

    #[test]
    fn an_explicit_mmproj_filename_is_still_returned() {
        let names = owned(&["model-F16.gguf", "mmproj-model-F16.gguf"]);
        assert_eq!(
            pick_gguf(&names, Some("mmproj-model-F16.gguf"), false).as_deref(),
            Some("mmproj-model-F16.gguf")
        );
    }

    #[test]
    fn is_mmproj_recognises_the_token_anywhere_in_the_base_name() {
        for yes in [
            "mmproj-model-f16.gguf",
            "MMPROJ-F16.gguf",
            "name.mmproj-Q8_0.gguf",
            "model-mmproj-f16.gguf",
            "dir/model-mmproj.gguf",
        ] {
            assert!(is_mmproj(yes), "{yes}");
        }
        for no in [
            "model-notmmprojx-f16.gguf",
            "model-mmprojx.gguf",
            "model-Q8_0.gguf",
            "mmproj-dir/model-Q8_0.gguf",
        ] {
            assert!(!is_mmproj(no), "{no}");
        }
    }

    #[test]
    fn the_pick_is_the_same_whatever_order_the_names_come_in() {
        let names = owned(&["b-Q8_0.gguf", "a-Q5_K_M.gguf", "c-Q4_0.gguf"]);
        let mut rev = names.clone();
        rev.reverse();
        assert_eq!(pick_gguf(&names, None, true), pick_gguf(&rev, None, true));
        assert_eq!(
            pick_gguf(&names, None, true).as_deref(),
            Some("a-Q5_K_M.gguf")
        );
        // A loose hit is order-independent too.
        let shards = owned(&["m-Q8_0-00002-of-00002.gguf", "m-Q8_0-00001-of-00002.gguf"]);
        assert_eq!(
            pick_gguf(&shards, Some("Q8_0"), false).as_deref(),
            Some("m-Q8_0-00001-of-00002.gguf")
        );
    }

    /// The download-fallback notice names the file it chose when a bare repo had no `DEFAULT_QUANT`
    /// upstream, and returns `None` for the default quant itself or an explicit selector. GAP: that
    /// the download-path call sites in `pull_repo_from` and `pull_repo_latest_from` emit it via
    /// `tracing::info!` is not tested; it needs a log capture, which the crate has no dependency
    /// for.
    #[test]
    fn the_default_quant_fallback_names_the_file_it_chose() {
        let msg = fallback_notice("org/repo", None, "a-Q8_0.gguf").expect("a fallback is logged");
        assert!(
            msg.contains("no Q4_K_M in org/repo") && msg.contains("a-Q8_0.gguf"),
            "{msg}"
        );
        // The default quant itself and an explicit selector are not fallbacks.
        assert_eq!(fallback_notice("org/repo", None, "m-Q4_K_M.gguf"), None);
        assert_eq!(
            fallback_notice("org/repo", Some("Q8_0"), "a-Q8_0.gguf"),
            None
        );
    }

    /// A bare `org/repo` cache lookup resolves only `DEFAULT_QUANT` (single-file or sharded) — it
    /// must NOT fall back to another cached quant such as `Q8_0` or `Q5_K_M`, so `ensure`/`pull`
    /// fetches the default quant when it is not cached.
    #[test]
    fn bare_ref_cache_lookup_requires_default_quant_and_never_falls_back() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        fake_hf(hub, "u/r", "c", "model-Q8_0.gguf", "aa");
        fake_hf(hub, "u/r", "c", "model-Q5_K_M.gguf", "bb");
        let store = store_at(hub.to_path_buf());

        // No Q4_K_M cached → bare lookup misses instead of silently serving Q8_0 / Q5_K_M.
        assert_eq!(store.resolve_repo("u/r", None), None);
        assert_eq!(
            store
                .resolve(&ModelRef::Repo {
                    repo: "u/r".into(),
                    sel: None,
                })
                .unwrap(),
            None
        );
        // Explicit selectors still resolve the cached non-default quants.
        assert!(store
            .resolve_repo("u/r", Some("Q8_0"))
            .unwrap()
            .ends_with("model-Q8_0.gguf"));
        assert!(store
            .resolve_repo("u/r", Some("Q5_K_M"))
            .unwrap()
            .ends_with("model-Q5_K_M.gguf"));

        // Once Q4_K_M is cached, the bare lookup resolves it.
        fake_hf(hub, "u/r", "c", "model-Q4_K_M.gguf", "cc");
        assert!(store
            .resolve_repo("u/r", None)
            .unwrap()
            .ends_with("model-Q4_K_M.gguf"));

        // Sharded default quant also matches a bare lookup when all shards are present.
        fake_hf(hub, "u/sharded", "c", "m-Q8_0.gguf", "dd");
        fake_hf(hub, "u/sharded", "c", "m-Q4_K_M-00001-of-00002.gguf", "ee");
        fake_hf(hub, "u/sharded", "c", "m-Q4_K_M-00002-of-00002.gguf", "ff");
        assert!(store
            .resolve_repo("u/sharded", None)
            .unwrap()
            .ends_with("m-Q4_K_M-00001-of-00002.gguf"));
    }

    #[test]
    fn pick_gguf_prefers_quant_over_f16_master() {
        // Listing order F16-first must still yield the quant for the download fallback.
        let names: Vec<String> = ["model-F16.gguf", "model-oddquant.gguf"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        assert_eq!(
            pick_gguf(&names, None, true).as_deref(),
            Some("model-oddquant.gguf")
        );
        assert_eq!(pick_gguf(&names, None, false), None);
        // Only an F16 master present → it is served on download fallback (better than nothing),
        // and rejected on cache lookup.
        assert_eq!(
            pick_gguf(&["only-F16.gguf".to_string()], None, true).as_deref(),
            Some("only-F16.gguf")
        );
        assert_eq!(pick_gguf(&["only-F16.gguf".to_string()], None, false), None);
    }

    /// The layout is `huggingface_hub`'s, so it must NOT vary by platform — no `%LOCALAPPDATA%`,
    /// no `~/Library/Caches`. This is what the whole fix is about, so assert it directly: the
    /// resolver is a pure function of the XDG base, and the base is the same shape everywhere.
    #[test]
    fn the_hub_layout_is_identical_on_every_platform() {
        let base = PathBuf::from("/base");
        let got = infr_plat::paths::hf_hub_cache_from(None, None, None, Some(base.clone()))
            .expect("a base always resolves");
        assert_eq!(got, base.join("huggingface").join("hub"));

        // ...and the live resolution uses that same base, rather than the OS-native cache dir,
        // which differs per platform and is only consulted for an older infr's leftovers.
        let live =
            infr_plat::paths::hf_hub_cache_from(None, None, None, infr_plat::paths::cache_home())
                .expect("this platform resolves a cache home");
        assert!(
            live.ends_with("huggingface/hub"),
            "expected <base>/huggingface/hub, got {live:?}"
        );
        if let Some(os) = infr_plat::paths::os_cache_home() {
            assert_eq!(
                cfg!(target_os = "linux"),
                os == infr_plat::paths::cache_home().unwrap(),
                "the OS cache dir coincides with the XDG one on Linux and nowhere else"
            );
        }

        // And that `discover` passes the XDG base rather than the OS one. On Linux the two are
        // equal, so this assertion is only load-bearing on the macOS and Windows CI legs — which
        // is exactly where getting it wrong costs a re-download. Skipped when the environment
        // names a cache, since then neither base is consulted.
        let env_names_a_cache = ["HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"]
            .iter()
            .any(|k| std::env::var_os(k).is_some_and(|v| !v.is_empty()));
        if !env_names_a_cache {
            let expected = infr_plat::paths::cache_home()
                .expect("a cache home")
                .join("huggingface")
                .join("hub");
            let store = Store::discover().expect("discover");
            // `discover` may redirect to an older infr's cache; accept either, reject a third.
            let legacy = infr_plat::paths::os_cache_home().map(|b| b.join("huggingface/hub"));
            assert!(
                store.hub == expected || Some(store.hub.clone()) == legacy,
                "discover resolved {:?}, expected the XDG path {expected:?} (or the legacy \
                 {legacy:?})",
                store.hub,
            );
        }
    }

    /// The one-way migration is a guess about where an OLD infr left files, so it applies only
    /// when nothing else answered the question. A variable naming a cache IS an answer — pointing
    /// `HF_HOME` at an empty directory must use that directory, not go hunting for the old one.
    #[test]
    fn an_env_named_cache_beats_the_legacy_migration() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let os_cache = tmp.path().join("os");
        fs::create_dir_all(os_cache.join("huggingface").join("hub")).unwrap();
        let standard = tmp.path().join("fresh").join("huggingface").join("hub");
        assert!(
            !standard.exists(),
            "the standard location must not exist yet"
        );

        assert_eq!(
            legacy_redirect(&standard, false, Some(os_cache.clone())),
            Some(os_cache.join("huggingface").join("hub")),
            "with nothing else naming a cache, the old one is honoured"
        );
        assert_eq!(
            legacy_redirect(&standard, true, Some(os_cache.clone())),
            None,
            "an env-named cache is the answer; do not redirect off it"
        );
        // And the migration retires itself: once the standard directory exists it is never
        // consulted, whatever is left in the OS-native one.
        fs::create_dir_all(&standard).unwrap();
        assert_eq!(legacy_redirect(&standard, false, Some(os_cache)), None);
    }

    #[test]
    fn resolve_prefers_refs_main_snapshot() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        // Two snapshots each with the same-named gguf; refs/main points at `new`.
        let (old, new) = ("0".repeat(40), "f".repeat(40));
        fake_hf(hub, "u/r", &old, "model-Q4_K_M.gguf", "oldblob");
        fake_hf(hub, "u/r", &new, "model-Q4_K_M.gguf", "newblob");
        // fake_hf sets refs/main to the last commit written; assert it wins.
        let store = store_at(hub.to_path_buf());
        let got = store.resolve_repo("u/r", None).unwrap();
        // Compare components, not a substring: the separator is `\` on Windows, so a literal
        // "snapshots/new/" matches nothing there however right the answer is.
        let mut components = got.components().map(|c| c.as_os_str());
        assert!(
            components.any(|c| c == "snapshots") && components.next() == Some(new.as_ref()),
            "expected a snapshots/{new} path, got {got:?}"
        );
    }

    /// A `refs/main` that is not a commit sha is ignored like a missing one: it is never joined
    /// onto `snapshots/`, and the snapshots are still found.
    #[test]
    fn a_cached_ref_that_is_not_a_sha_is_ignored() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let commit = "a".repeat(40);
        fake_hf(hub, "u/r", &commit, "model-Q4_K_M.gguf", "aa");
        let store = store_at(hub.to_path_buf());
        let snaps = hub.join("models--u--r").join("snapshots");
        let refs = hub.join("models--u--r").join("refs").join("main");
        // A sibling directory a `..` ref would reach, and a second snapshot to order against.
        fs::create_dir_all(hub.join("models--u--r").join("elsewhere")).unwrap();
        for bad in [
            "../elsewhere",
            "c1",
            &commit.to_uppercase(),
            &"a".repeat(41),
        ] {
            fs::write(&refs, bad).unwrap();
            assert_eq!(
                store.ordered_snapshots("u/r"),
                [snaps.join(&commit)],
                "ref {bad:?} is ignored"
            );
        }
        fs::write(&refs, &commit).unwrap();
        assert_eq!(store.ordered_snapshots("u/r"), [snaps.join(&commit)]);
    }

    #[test]
    fn resolve_incomplete_shard_set_is_not_cached() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        // Only shard 1 of 2 present → not usable, must resolve to None (triggering a re-pull).
        fake_hf(hub, "u/r", "c", "m-Q4_K_M-00001-of-00002.gguf", "aa");
        let store = store_at(hub.to_path_buf());
        assert_eq!(store.resolve_repo("u/r", Some("Q4_K_M")), None);
        assert_eq!(store.resolve_repo("u/r", None), None);
    }

    #[test]
    fn resolve_hf_explicit_filename() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        fake_hf(tmp.path(), "u/r", "c", "weird-name.gguf", "aa");
        let store = store_at(tmp.path().to_path_buf());
        assert!(store
            .resolve_repo("u/r", Some("weird-name.gguf"))
            .unwrap()
            .ends_with("weird-name.gguf"));
        assert_eq!(store.resolve_repo("u/r", Some("Q4_K_M")), None);
        assert_eq!(store.resolve_repo("u/r", None), None);
    }

    /// `snapshot_file` returns the named file or nothing: unlike `resolve_repo`, it does no quant
    /// matching, since its callers pin a golden to one exact file.
    #[test]
    fn snapshot_file_is_exact() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        fake_hf(tmp.path(), "u/r", "c", "m-Q8_0.gguf", "aa");
        let store = store_at(tmp.path().to_path_buf());
        let got = store.snapshot_file("u/r", "m-Q8_0.gguf").unwrap();
        assert_eq!(fs::read_to_string(&got).unwrap(), "fake gguf bytes");
        assert_eq!(store.snapshot_file("u/r", "m-Q4_K_M.gguf"), None);
        assert_eq!(store.snapshot_file("nope/missing", "m-Q8_0.gguf"), None);
    }

    #[test]
    fn resolve_hf_missing() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let store = store_at(tmp.path().to_path_buf());
        assert_eq!(store.resolve_repo("nope/missing", None), None);
    }

    /// unsloth's Dynamic quants live in a per-quant SUBDIRECTORY
    /// (`UD-Q4_K_XL/Qwen3-30B-A3B-UD-Q4_K_XL.gguf`). Such a GGUF must read as cached — a
    /// non-recursive snapshot listing made it invisible, so `infr run` re-downloaded ~18 GB every
    /// invocation. Reading THROUGH the returned symlink also pins the `..` depth of its target: a
    /// hardcoded `../../blobs/<sha>` one directory too shallow dangles and this read fails.
    #[test]
    fn resolve_subdirectory_gguf_is_cached() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let rel = "UD-Q4_K_XL/Qwen3-30B-A3B-UD-Q4_K_XL.gguf";
        fake_hf(hub, "unsloth/Qwen3-30B-A3B-GGUF", "c1", rel, "aa");
        let store = store_at(hub.to_path_buf());
        for sel in [
            "Q4_K_XL",                                  // quant token in the filename
            "UD-Q4_K_XL",                               // the fuller quant token
            "Qwen3-30B-A3B-UD-Q4_K_XL.gguf",            // explicit name as the user reads it on HF
            "UD-Q4_K_XL/Qwen3-30B-A3B-UD-Q4_K_XL.gguf", // explicit full rfilename
        ] {
            let got = store
                .resolve_repo("unsloth/Qwen3-30B-A3B-GGUF", Some(sel))
                .unwrap_or_else(|| panic!("selector {sel} should resolve as cached"));
            assert!(got.ends_with(rel), "{sel} → {got:?}");
            assert_eq!(
                fs::read_to_string(&got).unwrap(),
                "fake gguf bytes",
                "{sel}: snapshot symlink must point at the blob"
            );
        }
    }

    /// The whole-shard-set rule must hold for shards living in a subdirectory too — half a split
    /// model in `UD-Q4_K_XL/` is as unloadable as half a split model at the snapshot root.
    #[test]
    fn resolve_subdirectory_shard_set_completeness() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let hub = tmp.path();
        let one = "UD-Q4_K_XL/m-UD-Q4_K_XL-00001-of-00002.gguf";
        let two = "UD-Q4_K_XL/m-UD-Q4_K_XL-00002-of-00002.gguf";
        fake_hf(hub, "u/r", "c", one, "aa");
        let store = store_at(hub.to_path_buf());
        assert_eq!(
            store.resolve_repo("u/r", Some("UD-Q4_K_XL")),
            None,
            "shard 1 of 2 alone must not count as cached"
        );
        fake_hf(hub, "u/r", "c", two, "bb");
        let got = store.resolve_repo("u/r", Some("UD-Q4_K_XL")).unwrap();
        assert!(got.ends_with(one), "must hand back shard 1: {got:?}");
    }

    /// The snapshot walk is recursive but deliberately depth-bounded (see [`MAX_SNAPSHOT_DEPTH`]) so
    /// the `infr run` fast path can't be turned into a full traversal by an arbitrary repo tree.
    #[test]
    fn snapshot_walk_is_recursive_and_depth_bounded() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let snap = tmp.path();
        for rel in ["root.gguf", "a/one.gguf", "a/b/c/deep.gguf"] {
            let p = snap.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"x").unwrap();
        }
        let mut got = snapshot_ggufs(snap);
        got.sort();
        assert_eq!(got, vec!["a/b/c/deep.gguf", "a/one.gguf", "root.gguf"]);
        // One level past the bound is not listed. Raising MAX_SNAPSHOT_DEPTH is a deliberate change,
        // so this assertion is meant to be updated with it, never silently.
        let too_deep = snap.join("a/b/c/d/deeper.gguf");
        fs::create_dir_all(too_deep.parent().unwrap()).unwrap();
        fs::write(&too_deep, b"x").unwrap();
        assert!(!snapshot_ggufs(snap).iter().any(|n| n.contains("deeper")));
    }

    #[test]
    fn resolve_path_variants() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let gguf = tmp.path().join("model.gguf");
        fs::write(&gguf, b"x").unwrap();
        let store = store_at(tmp.path().to_path_buf());
        assert_eq!(
            store.resolve(&ModelRef::Path(gguf.clone())).unwrap(),
            Some(gguf)
        );
        assert_eq!(
            store
                .resolve(&ModelRef::Path(tmp.path().join("nope.gguf")))
                .unwrap(),
            None
        );
    }
}
