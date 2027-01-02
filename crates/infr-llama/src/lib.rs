//! Running GGUF language models on infr's backends: a loaded model ([`SeamModel`]) and its graph on
//! the CPU, Vulkan and Metal backends ([`seam`]), sampling and grammar constraints ([`sampling`],
//! [`grammar`]), chat turns ([`chat`], `parallel` on non-macOS targets) and the gate that holds a GPU run to the CPU
//! reference ([`tolerance`]).

// The shared V4 test fixture (`tests/dsv4_fixture`) names this crate by its public name; unit
// tests include it too (`seam::dsv4_emit`'s session tests), so the name must resolve in here.
#[cfg(test)]
extern crate self as infr_llama;

pub mod arch;
mod bench_prompts;
pub use bench_prompts::BenchPrompt;
pub mod chat;
pub(crate) use chat::template_err;
mod config;
mod hadamard;
pub mod seam;
pub use seam::model::{
    BENCH_TEXT_BUILTIN, BenchDevice, BenchMulti, BenchMultiMode, BenchPlacement, BenchWorkload,
    SeamModel,
};
pub mod diffusion;
mod eog;
mod gguf_meta;
#[cfg(test)]
mod harmony_stream_tests;
#[cfg(test)]
mod interrupted_backend;
#[cfg(test)]
mod marker_tests;
mod per_layer_embd;
mod stream_decode;
#[cfg(test)]
mod test_models;
mod warmup;
pub(crate) use eog::*;
pub(crate) use gguf_meta::*;
pub(crate) use per_layer_embd::*;
pub(crate) use stream_decode::*;
#[cfg(test)]
pub(crate) use test_models::*;
pub(crate) use warmup::*;
pub mod grammar;
#[cfg(feature = "mutations")]
pub mod mutation;
/// N-slot concurrent generation (`infr serve --parallel N`) — see [`parallel::ParallelSeam`].
#[cfg(vulkan_backend)]
pub mod parallel;
pub mod residency;
pub mod sampling;
pub mod tolerance;
pub use config::{Config, MoeConfig, PoolingType, trained_context};

/// The ENGINE configuration ([`infr_core::config::Config`]), re-exported under a name that cannot
/// be confused with this crate's own MODEL [`Config`] (the GGUF-derived architecture description).
///
/// Every setting this crate takes (`kv.*`, `spec.*`, `sampling.*`, `multi.*`, `device.ubatch*`,
/// `paging.cache`, the seam's `prof.*` diagnostics and the rest) is read from a value of this type,
/// owned by [`SeamModel`] and by each [`seam::model::DenseSession`] and BORROWED at every read site
/// (no globals, no per-token clone), so two models in one process can hold different
/// configurations.
pub use infr_core::config::Config as EngineConfig;
mod weights;
mod yarn;
pub use weights::{WeightFootprint, weight_footprint, weight_footprint_for};

/// Notices a weight file being overwritten under a live mapping — see [`infr_gguf::watch`].
///
/// Re-exported here because the CLI reaches every GGUF concern through this crate rather than
/// depending on `infr-gguf` directly, and a watch is opened beside each model load.
pub use infr_gguf::watch::WeightWatch;
#[cfg(metal_backend)]
pub use infr_metal::working_set as metal_working_set;
pub mod mtp;
mod quant;
mod tokenizer;
pub(crate) use quant::*;

/// The prompt plus the reply budget does not fit the KV context. Typed rather than a bare message
/// so `infr serve` can answer it as an over-long REQUEST (the client's to fix) instead of a server
/// fault the client would retry unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextOverflow {
    pub prompt: usize,
    pub r#gen: usize,
    pub max_ctx: usize,
}

impl std::fmt::Display for ContextOverflow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "prompt {} + gen {} exceeds the session KV capacity {}",
            self.prompt, self.r#gen, self.max_ctx
        )
    }
}

impl std::error::Error for ContextOverflow {}

/// Embeddings are not supported by this model or backend (e.g. `pooling_type = none` or `rank`,
/// or diffusion/speculative backends).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingsUnsupported(pub String);

impl std::fmt::Display for EmbeddingsUnsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EmbeddingsUnsupported {}

/// L2-normalize `v` in place using `f64` accumulation; leaves an all-zero vector unchanged.
pub fn l2_normalize(v: &mut [f32]) {
    let sum_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let norm = sum_sq.sqrt();
    if norm > 0.0 {
        let inv = 1.0 / norm;
        for x in v {
            *x = (f64::from(*x) * inv) as f32;
        }
    }
}

/// Truncate an embedding vector to Matryoshka `dimensions` and re-normalize L2 in place.
///
/// # Errors
///
/// Returns an error if `dimensions == 0` or `dimensions > v.len()`.
pub fn truncate_and_l2_normalize(v: &mut Vec<f32>, dimensions: usize) -> anyhow::Result<()> {
    if dimensions == 0 || dimensions > v.len() {
        anyhow::bail!(
            "dimensions must be between 1 and {}, got {dimensions}",
            v.len()
        );
    }
    v.truncate(dimensions);
    l2_normalize(v);
    Ok(())
}

/// Per-turn generation timing, the same on every backend. `prompt_secs` = prefill (time to first
/// token), `decode_secs` = generation.
#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    /// Prompt tokens PREFILLED by this call. On a KV prefix-cache hit that is only the un-cached
    /// suffix; the whole prompt is `n_prompt + n_cached`.
    pub n_prompt: usize,
    pub prompt_secs: f64,
    pub n_gen: usize,
    pub decode_secs: f64,
    /// Prompt tokens reused from the KV prefix cache instead of prefilled.
    pub n_cached: usize,
    /// The reply ran out of context, not out of the caller's budget: the engine lowered `max_new`
    /// to the room the context had left, and the generation used all of that lowered budget. The
    /// caller's own `n_gen >= max_new` test cannot see this case.
    pub ctx_full: bool,
    /// The generation ended itself — it sampled EOS, or a grammar-constrained span completed — so
    /// it did not run out of budget even when `n_gen` reached it (the EOS token is counted).
    /// Reported by the dense seam runner; `false` from paths that do not track it.
    pub natural_stop: bool,
    /// A grammar-constrained generation ended because its grammar was not accepting and allowed
    /// no token, EOS included. The reply is cut off at a state no budget would complete, which is
    /// neither a stop nor `length`: the grammar cannot be satisfied. `false` from paths that do not
    /// constrain or do not report it.
    pub grammar_stuck: bool,
    /// Of `n_gen`, the tokens that came back from chained submits (several decode steps in one
    /// submission, `spec.decode_chain`); the rest took one step each. Reported by the dense seam
    /// runner; 0 from paths that do not chain.
    pub n_chained: usize,
    /// The longest chain the backend allowed where the runner clamped one
    /// (`Backend::max_decode_chain`), the smallest it reported over the generation: the bound can
    /// tighten while the generation runs, as the backend measures its forwards. A chain that ran
    /// shorter than asked counts as such a bound. `None` where the
    /// runner never reached a chain (the chain off, a step that needs host work, a path that does
    /// not chain).
    pub decode_chain_allowed: Option<usize>,
}

/// Whether a generation that asked for `asked` tokens, was given only `budget` because the
/// context had no more room, and ended with `stats`, was cut off by the context.
pub(crate) fn ran_out_of_context(asked: usize, budget: usize, stats: &GenStats) -> bool {
    budget < asked && stats.n_gen >= budget && !stats.natural_stop
}

#[cfg(test)]
mod tests {
    use super::{GenStats, ran_out_of_context};

    fn stats(n_gen: usize, natural_stop: bool) -> GenStats {
        GenStats {
            n_gen,
            natural_stop,
            ..Default::default()
        }
    }

    /// The reply used every token the context had left: cut off. The same count ending on EOS is
    /// the model finishing (the EOS token is counted in `n_gen`), and a budget the context did not
    /// lower is the caller's own `max_tokens`, not the context.
    #[test]
    fn only_a_lowered_budget_used_up_without_eos_is_a_context_cut() {
        assert!(ran_out_of_context(2048, 95, &stats(95, false)));
        assert!(!ran_out_of_context(2048, 95, &stats(95, true)));
        assert!(!ran_out_of_context(2048, 95, &stats(40, false)));
        assert!(!ran_out_of_context(2048, 2048, &stats(2048, false)));
    }
}
