//! The model's recommended sampling defaults: the architecture table, the GGUF's own
//! keys and `generation_config.json`, folded under what the user specified.

use crate::*;
use infr_llama::arch::{DeclaredSampling, SamplingHeader};

/// Resolved model-recommended sampling defaults before user overrides are checked.
#[derive(Debug, Clone, PartialEq)]
struct ResolvedSampling {
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    repeat_last_n: usize,
    source: String,
}

/// Architecture-family recommended sampling `(temp, top_k, top_p)` — the published per-family
/// defaults (`top_k = 0` = keep-all, i.e. top_k disabled). infr enables `<think>` by default, so
/// the Qwen3.x row uses its THINKING recommendation. An unknown arch falls back to the neutral
/// chat default the whole engine used before this table existed.
fn arch_sampling(arch: &str) -> (f32, usize, f32) {
    use infr_llama::arch::*;
    match arch {
        // Qwen3.x thinking rec (Qwen team): temp 0.6 / top_k 20 / top_p 0.95.
        QWEN3 | QWEN3_MOE | QWEN3VL | QWEN3VLMOE | QWEN3TTS | QWEN35 | QWEN35_MOE | QWEN3NEXT
        | QWEN4EXP => (0.6, 20, 0.95),
        // Qwen2/2.5 rec: a touch hotter, tighter nucleus.
        QWEN2 => (0.7, 20, 0.8),
        // Gemma (Google): higher temp, wide top_k.
        GEMMA3 | GEMMA4 | DIFFUSION_GEMMA => (1.0, 64, 0.95),
        // Meta Llama 3.x / 4 default generation_config: temp 0.6, top_p 0.9, top_k off.
        LLAMA | LLAMA4 => (0.6, 0, 0.9),
        // SmolLM3 (Hugging Face): the model card and generation_config recommend temp 0.6 /
        // top_p 0.95 and name no top_k, so top_k stays off as for Llama.
        SMOLLM3 => (0.6, 0, 0.95),
        // ERNIE 4.5 (Baidu): the checkpoint's generation_config.json sets temp 0.8 / top_p 0.8
        // and names no top_k; the 21B-A3B MoE GGUF declares the same in `general.sampling.*`.
        ERNIE4_5 | ERNIE4_5_MOE => (0.8, 0, 0.8),
        // Mistral 3 (Ministral 3, Mistral Small 3.1/3.2, Devstral Small) publishes no sampling
        // values in its generation_config; the family keeps the neutral default Mistral4 uses.
        MISTRAL3 | MISTRAL4 => (0.6, 20, 0.95),
        // DeepSeek: neutral chat default. The family publishes no per-arch recommendation, so all
        // of its arch strings stay on the same neutral values rather than on invented ones; a file
        // that declares its own (`general.sampling.*`, or a `generation_config.json` sibling)
        // overrides them in `model_sampling_defaults`.
        DEEPSEEK | DEEPSEEK2 | DEEPSEEK32 | DEEPSEEK4 => (0.6, 20, 0.95),
        _ => (0.6, 20, 0.95),
    }
}

/// Per-field sampling override from the model's `generation_config.json` (the HF convention — the
/// model's OWN recommended generation params), found by [`generation_config_path`]. Present for
/// full-repo checkouts and for repos `infr pull` fetched it from; absent otherwise (then the
/// [`arch_sampling`] table drives). Each field is independent — a config that sets only
/// `temperature` overrides just that.
fn generation_config_sampling(gguf: &std::path::Path) -> DeclaredSampling {
    let Some(path) = generation_config_path(gguf) else {
        return DeclaredSampling::default();
    };
    let read = std::fs::read_to_string(&path)
        .map_err(anyhow::Error::from)
        .and_then(|text| Ok(serde_json::from_str::<serde_json::Value>(&text)?));
    let v = match read {
        Ok(v) => v,
        Err(e) => {
            tracing::warn!("ignoring {}: {e:#}", path.display());
            return DeclaredSampling::default();
        }
    };
    DeclaredSampling {
        temp: v
            .get("temperature")
            .and_then(|x| x.as_f64())
            .map(|x| x as f32),
        // A negative top_k is "keep all", as in the GGUF layer.
        top_k: v
            .get("top_k")
            .and_then(|x| x.as_i64())
            .map(|x| usize::try_from(x).unwrap_or(0)),
        top_p: v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32),
        ..Default::default()
    }
}

/// The `generation_config.json` that belongs to `gguf`: the one beside it (inside it, for a Hugging
/// Face model directory), else — for a GGUF inside a Hugging Face cache snapshot — the nearest one
/// between it and the snapshot root.
///
/// `infr pull` caches the file at the snapshot ROOT, the repo's own top level, while unsloth-style
/// repos keep their GGUFs a directory down (`snapshots/<commit>/UD-Q4_K_XL/<file>.gguf`), so
/// looking only beside the model never found it there. The walk stops at the snapshot root (the
/// directory directly inside `snapshots/`): above it is the cache, where nothing is this model's. A
/// GGUF outside any snapshot gets only the file beside it.
fn generation_config_path(gguf: &std::path::Path) -> Option<std::path::PathBuf> {
    const NAME: &str = "generation_config.json";
    // A Hugging Face model directory is its own snapshot: the file sits inside it.
    let dir = if gguf.is_dir() { gguf } else { gguf.parent()? };
    let root = dir
        .ancestors()
        .find(|a| a.parent().and_then(|p| p.file_name()) == Some("snapshots".as_ref()))
        .unwrap_or(dir);
    dir.ancestors()
        .take_while(|a| a.starts_with(root))
        .map(|a| a.join(NAME))
        .find(|p| p.is_file())
}

/// The model-aware sampling defaults for `gguf`: the [`arch_sampling`] family table, then any
/// [`generation_config_sampling`] sibling, then the file's own `general.sampling.*` keys
/// ([`infr_llama::arch::SamplingHeader::declared`]), each applied per field. The GGUF goes last
/// because it is the artifact actually being run: the converter seeds the keys from the checkout's
/// `generation_config.json`, but a `--metadata` override or a later edit can change them, and
/// llama.cpp reads only the GGUF.
fn model_sampling_defaults(gguf: &std::path::Path, header: &SamplingHeader) -> ResolvedSampling {
    let arch = &header.arch;
    let (temp, top_k, top_p) = arch.as_deref().map_or((0.6, 20, 0.95), arch_sampling);
    let mut cur = ResolvedSampling {
        temp,
        top_k,
        top_p,
        min_p: 0.0,
        repeat_penalty: 1.0,
        repeat_last_n: 64,
        source: arch.clone().unwrap_or_else(|| "default".to_string()),
    };
    for (layer, found) in [
        ("generation_config", generation_config_sampling(gguf)),
        ("gguf", header.declared),
    ] {
        let contributed = fold_sampling_layer(layer, &mut cur, found);
        if contributed {
            cur.source = format!("{}+{layer}", cur.source);
        }
    }
    cur
}

/// One layer of [`model_sampling_defaults`] over `current`. A model file's recommendation is not
/// user input, so a value outside the range the sampler accepts (`NaN`, `3.0`) is skipped with a
/// warning naming the layer, and the lower layer's value (ultimately the arch table's) stays,
/// rather than dropping the model to the library's greedy default. Returns whether the layer
/// contributed any accepted value, for the banner's source label.
fn fold_sampling_layer(
    layer: &str,
    current: &mut ResolvedSampling,
    found: DeclaredSampling,
) -> bool {
    let mut contributed = false;
    let accept_range =
        |key: &str, value: f32, range: &std::ops::RangeInclusive<f32>, slot: &mut f32| -> bool {
            if range.contains(&value) {
                *slot = value;
                true
            } else {
                tracing::warn!(
                    "ignoring the model's recommended {key} = {value} ({layer}): outside {} to {}",
                    range.start(),
                    range.end(),
                );
                false
            }
        };
    if let Some(x) = found.temp {
        contributed |= accept_range("sampling.temp", x, &TEMPERATURE_RANGE, &mut current.temp);
    }
    if let Some(x) = found.top_p {
        contributed |= accept_range("sampling.top_p", x, &TOP_P_RANGE, &mut current.top_p);
    }
    if let Some(x) = found.min_p {
        contributed |= accept_range("sampling.min_p", x, &MIN_P_RANGE, &mut current.min_p);
    }
    if let Some(x) = found.top_k {
        current.top_k = x;
        contributed = true;
    }
    if let Some(x) = found.repeat_penalty {
        if valid_repeat_penalty(x) {
            current.repeat_penalty = x;
            contributed = true;
        } else {
            tracing::warn!(
                "ignoring the model's recommended sampling.repeat_penalty = {x} ({layer}): must be finite and > 0 with a finite reciprocal",
            );
        }
    }
    if let Some(x) = found.repeat_last_n {
        if x <= MAX_REPEAT_LAST_N {
            current.repeat_last_n = x;
            contributed = true;
        } else {
            tracing::warn!(
                "ignoring the model's recommended sampling.repeat_last_n = {x} ({layer}): must be at most {MAX_REPEAT_LAST_N}",
            );
        }
    }
    contributed
}

/// Fold the model's recommended sampling (see [`model_sampling_defaults`]) into the config the
/// models this command loads are handed, for the knobs no layer specified, and print a one-line
/// banner of the EFFECTIVE sampler. A `--temp`/`--top-k`/`--top-p` the user passed is already in
/// the resolved `cfg` (via `SamplingOpts::overrides`), so it wins and shows through here. Shared
/// by `run`, `serve` and `multi`.
///
/// The seam reads `sampling.*` off this returned `Config`, so what this function returns IS
/// what `infr run` samples with — the library default is greedy, which is right for goldens and
/// wrong for a chat REPL (pure argmax makes a thinking model degenerate).
///
/// **Precedence, unchanged:** the model recommendation is the LOWEST source, below the config file
/// and below the environment — so it may only fill a knob NO layer specified. "Did a
/// layer specify it?" used to be answered by re-publishing the resolved values into the process
/// environment and then probing `std::env::var(..).is_ok()`; now the `specified`
/// [`PartialConfig`] is threaded down from `main()` directly, and nothing writes `INFR_*` any
/// more.
///
/// A model recommendation outside the range the sampler accepts is skipped per layer in
/// [`model_sampling_defaults`]; a value the user gave (`--temp`, `INFR_TEMP`, the config file) is
/// range-checked by `Config::load` and is never replaced here.
pub fn apply_model_sampling_defaults(
    cfg: &Arc<Config>,
    specified: &PartialConfig,
    gguf: &std::path::Path,
) -> Arc<Config> {
    // A file that cannot be peeked at leaves the sampler without its recommendation, which the
    // user would not otherwise see.
    let header = infr_llama::arch::sampling_header(gguf).unwrap_or_else(|e| {
        tracing::warn!(
            "the model's sampling recommendation was not read: {:#}",
            anyhow::Error::new(e)
        );
        SamplingHeader::default()
    });
    let resolved = model_sampling_defaults(gguf, &header);
    let unapplied = &header.unapplied;
    if !unapplied.is_empty() {
        tracing::warn!(
            "the model declares sampling settings infr does not apply: {}; only {} are honoured",
            unapplied.join(", "),
            infr_llama::arch::APPLIED_SAMPLING_KEYS.join(", "),
        );
    }
    let mut out = (**cfg).clone();
    if !specified.is_path_set("sampling.temp") {
        out.sampling.temp = resolved.temp;
    }
    if !specified.is_path_set("sampling.top_k") {
        out.sampling.top_k = resolved.top_k;
    }
    if !specified.is_path_set("sampling.top_p") {
        out.sampling.top_p = resolved.top_p;
    }
    if !specified.is_path_set("sampling.min_p") {
        out.sampling.min_p = resolved.min_p;
    }
    if !specified.is_path_set("sampling.repeat_penalty") {
        out.sampling.repeat_penalty = resolved.repeat_penalty;
    }
    if !specified.is_path_set("sampling.repeat_last_n") {
        out.sampling.repeat_last_n = resolved.repeat_last_n;
    }
    let mut extras = String::new();
    if out.sampling.min_p > 0.0 {
        let _ =
            std::fmt::Write::write_fmt(&mut extras, format_args!(" min_p={}", out.sampling.min_p));
    }
    if out.sampling.repeat_penalty != 1.0 || out.sampling.repeat_last_n != 64 {
        let _ = std::fmt::Write::write_fmt(
            &mut extras,
            format_args!(
                " repeat_penalty={} repeat_last_n={}",
                out.sampling.repeat_penalty, out.sampling.repeat_last_n
            ),
        );
    }
    tracing::info!(
        "[sampling: temp={} top_k={} top_p={}{extras} ({}); --temp/--top-k/--top-p to override]",
        out.sampling.temp,
        out.sampling.top_k,
        out.sampling.top_p,
        resolved.source,
    );
    Arc::new(out)
}

#[cfg(test)]
#[path = "sampling_defaults_tests.rs"]
mod tests;
