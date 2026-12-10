//! Parsed model reference: a HuggingFace `org/repo[:sel]` (no prefix needed) or a filesystem path.
//! `sel` is a quant (`Q4_K_M`, case-insensitive — matches llama.cpp's `-hf`) or an explicit `*.gguf`
//! filename; absent → the default quant. A bare `hf:`/`huggingface:` prefix is accepted but optional.

use infr_core::error::Result;
use infr_gguf::hf_layout::CONFIG;
use std::borrow::Cow;
use std::path::{Path, PathBuf};

/// A parsed model reference.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ModelRef {
    /// `org/repo[:sel]` — `sel` is a quant (e.g. `Q4_K_M`) or an explicit `*.gguf` filename.
    Repo { repo: String, sel: Option<String> },
    /// A filesystem path to a `.gguf` or local Hugging Face model directory.
    Path(PathBuf),
}

impl ModelRef {
    /// Parse a reference. A string that looks like a HuggingFace `org/repo[:sel]` becomes [`ModelRef::Repo`];
    /// anything else (an existing file, an existing local HF model directory with `config.json`, a
    /// path-like string, or a `*.gguf`) becomes [`ModelRef::Path`].
    ///
    /// - `org/repo`                 → `Repo { repo, sel: None }` (default quant)
    /// - `org/repo:Q4_K_M`          → `Repo { repo, sel: Some("Q4_K_M") }`
    /// - `org/repo:model.gguf`      → `Repo { repo, sel: Some("model.gguf") }`
    /// - `hf:org/repo` (legacy)     → same as `org/repo` (prefix stripped)
    /// - `./m.gguf`, `/abs/m.gguf`  → `Path`
    pub fn parse(s: &str) -> Result<Self> {
        Self::parse_in(s, None)
    }

    fn parse_in(s: &str, base: Option<&Path>) -> Result<Self> {
        let p = Path::new(s);
        let probe = match base {
            Some(dir) if p.is_relative() => Cow::Owned(dir.join(p)),
            _ => Cow::Borrowed(p),
        };
        // An existing file or local HF model directory (containing `config.json`) is always a
        // path, even when its relative name looks like `org/repo`. An unrelated directory without
        // `config.json` does not shadow a Hub ref.
        if probe.is_file() || (probe.is_dir() && probe.join(CONFIG).is_file()) {
            return Ok(ModelRef::Path(PathBuf::from(s)));
        }
        // Legacy/explicit prefix is accepted but not required.
        let body = s
            .strip_prefix("hf:")
            .or_else(|| s.strip_prefix("huggingface:"))
            .unwrap_or(s);
        let (repo, sel) = match body.split_once(':') {
            Some((r, sel)) if !sel.is_empty() => (r, Some(sel.to_owned())),
            // A lone trailing `:` (`org/repo:`) has an empty selector — strip the colon so it does
            // not leak into the repo name (which would 404 on every resolve URL).
            _ => (body.strip_suffix(':').unwrap_or(body), None),
        };
        if is_repo(repo) {
            Ok(ModelRef::Repo {
                repo: repo.to_owned(),
                sel,
            })
        } else {
            Ok(ModelRef::Path(PathBuf::from(s)))
        }
    }
}

/// Does `repo` look like a HuggingFace `org/repo` (vs a filesystem path)? It must contain a `/`, not
/// be path-rooted (`/ . ~`), and not itself name a `.gguf` file.
fn is_repo(repo: &str) -> bool {
    repo.contains('/')
        && !repo.starts_with(['/', '.', '~'])
        && !repo.to_lowercase().ends_with(".gguf")
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn repo(repo: &str, sel: Option<&str>) -> ModelRef {
        ModelRef::Repo {
            repo: repo.into(),
            sel: sel.map(Into::into),
        }
    }

    #[test]
    fn bare_repo_no_sel() {
        assert_eq!(
            ModelRef::parse("unsloth/Qwen3-14B-GGUF").unwrap(),
            repo("unsloth/Qwen3-14B-GGUF", None)
        );
    }

    #[test]
    fn repo_with_quant() {
        assert_eq!(
            ModelRef::parse("unsloth/Qwen3-14B-GGUF:Q4_K_M").unwrap(),
            repo("unsloth/Qwen3-14B-GGUF", Some("Q4_K_M"))
        );
    }

    #[test]
    fn repo_with_explicit_file() {
        assert_eq!(
            ModelRef::parse("org/repo:model-Q4_K_M.gguf").unwrap(),
            repo("org/repo", Some("model-Q4_K_M.gguf"))
        );
    }

    #[test]
    fn legacy_hf_prefix_optional() {
        assert_eq!(
            ModelRef::parse("hf:org/repo:Q4_K_M").unwrap(),
            repo("org/repo", Some("Q4_K_M"))
        );
        assert_eq!(
            ModelRef::parse("huggingface:org/repo").unwrap(),
            repo("org/repo", None)
        );
    }

    #[test]
    fn paths_are_paths() {
        for p in [
            "/abs/m.gguf",
            "./m.gguf",
            "../m.gguf",
            "~/m.gguf",
            "model.gguf",
        ] {
            assert_eq!(
                ModelRef::parse(p).unwrap(),
                ModelRef::Path(PathBuf::from(p))
            );
        }
    }

    #[test]
    fn trailing_colon_stripped() {
        // `org/repo:` — empty selector, the colon must NOT stay in the repo name.
        assert_eq!(
            ModelRef::parse("org/repo:").unwrap(),
            repo("org/repo", None)
        );
        // With the legacy prefix too.
        assert_eq!(
            ModelRef::parse("hf:org/repo:").unwrap(),
            repo("org/repo", None)
        );
    }

    #[test]
    fn relative_gguf_in_subdir_is_path() {
        // ends in .gguf → a file, not a repo, even with a slash
        assert_eq!(
            ModelRef::parse("models/foo.gguf").unwrap(),
            ModelRef::Path(PathBuf::from("models/foo.gguf"))
        );
    }

    #[test]
    fn relative_hf_model_dir_with_config_json_is_path_and_plain_dir_is_repo() {
        let tmp = infr_plat::test_support::retry_denied(tempfile::tempdir).unwrap();
        let model_dir = tmp.path().join("models").join("qwen3");
        std::fs::create_dir_all(&model_dir).unwrap();
        std::fs::write(model_dir.join(CONFIG), b"{}").unwrap();

        let plain_dir = tmp.path().join("models").join("not-a-model");
        std::fs::create_dir_all(&plain_dir).unwrap();

        let dir_config = tmp.path().join("models").join("dir-config").join(CONFIG);
        std::fs::create_dir_all(&dir_config).unwrap();

        assert_eq!(
            ModelRef::parse_in("models/qwen3", Some(tmp.path())).unwrap(),
            ModelRef::Path(PathBuf::from("models/qwen3"))
        );
        assert_eq!(
            ModelRef::parse_in("models/not-a-model", Some(tmp.path())).unwrap(),
            repo("models/not-a-model", None)
        );
        assert_eq!(
            ModelRef::parse_in("models/dir-config", Some(tmp.path())).unwrap(),
            repo("models/dir-config", None)
        );
    }
}
