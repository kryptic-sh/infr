//! Finding the model files the unit tests load.

/// Locate the Qwen3-0.6B Q4_K_M GGUF in the HF Hub cache (or `INFR_TEST_MODEL`) for the model-backed
/// unit tests; `None` → the test self-skips. We use the shared HF cache everywhere now (no bespoke
/// local model dir).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(crate) fn test_qwen3_06b() -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("INFR_TEST_MODEL") {
        // Never missing, but a value of the variable that is refused is refused here too.
        return infr_testkit::required_model(Some(std::path::PathBuf::from(p)), "INFR_TEST_MODEL");
    }
    test_hub_gguf("unsloth/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q4_K_M.gguf")
}

/// `file` from `repo` in the HF Hub cache, resolved exactly as `infr` itself finds the cache
/// (`HF_HUB_CACHE`, `HF_HOME`, `XDG_CACHE_HOME`, the home directory on every platform), or `None`
/// when it is not downloaded.
fn hub_cache_file(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    infr_hub::Store::discover()
        .ok()
        .and_then(|s| s.snapshot_file(repo, file))
}

/// [`hub_cache_file`] for a required model: `None` means the test skips, but where
/// `INFR_TEST_REQUIRE_MODELS` requires models (the CI golden jobs set it) a missing file panics
/// instead, naming it — so a wrong cache path or a failed download cannot report green. The caller
/// prints its own skip line.
pub(crate) fn test_hub_gguf(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    let policy = infr_testkit::RequireModels::from_env();
    let found = hub_cache_file(repo, file);
    if found.is_none() {
        if let Err(why) = policy.without_required(&format!("{repo}/{file}")) {
            panic!("{why}");
        }
    }
    found
}

/// [`hub_cache_file`] for a model deliberately OUTSIDE the CI golden set — one too big for the job
/// to download (the 17 GiB MoE). A model absent from every runner by design skips rather than fail
/// every run, unless `INFR_TEST_REQUIRE_MODELS` asks for optional models too. The skip line is
/// printed here, naming the test, so the callers print none of their own. The name is the calling
/// thread's, so this must be called on the test's own thread.
pub(crate) fn test_hub_gguf_optional(repo: &str, file: &str) -> Option<std::path::PathBuf> {
    infr_testkit::optional_model(hub_cache_file(repo, file), repo, file)
}
