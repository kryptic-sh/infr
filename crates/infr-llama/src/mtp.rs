//! MTP (multi-token prediction) head weights + forward for qwen35 (issue #33 — see
//! `docs/models/mtp.md`).
//!
//! `weights` locates + shape-checks the tensors the head's 1-layer graph needs
//! (`load_mtp_head`). `graph` holds the head's 1-layer forward as its own backend-generic
//! `Graph` (`build_mtp_graph` and the chained `build_mtp_draft_chain_graph`, whose layer follows
//! the trunk's `c.attn_out_gate` branch in `seam/runner/attention.rs`, reading `qg` in place).
//! `draft` holds the two engine-level driver
//! primitives `docs/models/mtp.md` specifies (`catch_up`/`draft`, porting
//! `common/speculative.cpp`'s `common_speculative_impl_draft_mtp`). `MtpHeadSession` is a session
//! over the head's OWN 1-layer KV, driven by tokens/h-rows the CALLER supplies (from the trunk's
//! `h_out` tap); the generation loop that drives it is in `spec`. This module holds the opt-in
//! decision.
//!
//! The head layer sits at GGUF index `blk.{n_layer}` (`Config::n_layer` is already the TRUNK
//! count — see `Config::n_layer_nextn`'s doc), one index past the trunk's last layer, and carries
//! a FULL qwen35 attention-layer tensor set (same names/shapes/interleaved-q+gate layout as a
//! trunk full-attention layer, `docs/models/qwen35.md`) plus the `nextn.*` bridging tensors. Its
//! FFN is the dense SwiGLU on a `qwen35` file and, on a `qwen35moe` one, the same routed-expert
//! bank + gated shared expert the trunk's MoE layers carry (`weights::MtpFfnWeights`).

use anyhow::{Result, anyhow, bail};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::graph::{Activation, AttnMask, Graph, Op};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::{TensorInfo, WeightSource};
use infr_gguf::Gguf;

mod backends;
mod draft;
mod gate;
mod graph;
mod session;
mod spec;
mod weights;
pub(crate) use backends::generate_mtp_spec_cpu_session_tokens;
#[cfg(vulkan_backend)]
pub use backends::{
    MtpVulkanCache, ensure_mtp_head_cache, generate_mtp_spec_vulkan,
    generate_mtp_spec_vulkan_session_tokens, generate_mtp_spec_vulkan_timed,
    generate_mtp_spec_vulkan_timed_on, generate_mtp_spec_vulkan_timed_on_cached,
    generate_mtp_spec_vulkan_timed_on_tokens,
};
pub use backends::{generate_mtp_spec_cpu_timed, generate_mtp_spec_cpu_timed_tokens};
#[cfg(metal_backend)]
pub use backends::{
    generate_mtp_spec_metal, generate_mtp_spec_metal_timed, generate_mtp_spec_metal_timed_tokens,
    generate_mtp_spec_metal_tokens,
};
pub use draft::{DEFAULT_P_MIN, catch_up, draft};
use draft::{draft_stochastic, top1_softmax};
pub(crate) use gate::MtpGate;
use graph::{build_mtp_draft_chain_graph, build_mtp_graph};
pub(crate) use session::MtpDraftState;
pub use session::{MtpHeadCache, MtpHeadSession};
#[cfg(test)]
use spec::nonleading_base;
pub use spec::{DEFAULT_N_MAX, MtpTiming};
use spec::{MtpBudget, generate_mtp_spec_core, generate_mtp_spec_core_with};
use weights::{BindWeightFn, build_embed_chain_buf, upload_mtp_head_bufs};
pub use weights::{
    MtpFfnWeights, MtpHeadWeights, MtpSharedExpert, MtpTensor, load_mtp_head,
    resolve_own_embed_table,
};

/// Master switch for the MTP self-speculative decode path — **ENABLED**.
///
/// Every MTP entry point (`chat/{cpu,metal,vulkan}.rs` `INFR_MTP=1` gates, `infr compare`'s
/// `mtp128` column) routes through this; `infr bench --mtp` is an explicit opt-in flag and does
/// not consult it (plain `infr bench` never runs the arm).
///
/// Greedy identity against non-speculative target-only decode is preserved by matching the
/// ordinary prompt-prefill + `m = 1` frontier split, keeping verify batches within the
/// bit-identical `MMV_MROW_ROWS` band, and re-verifying tight-margin GPU rows at `m = 1`.
pub fn mtp_enabled() -> bool {
    true
}

/// The SINGLE MTP opt-in decision the chat backends share (`chat::vulkan`/`chat::metal`/`chat::cpu`
/// `ChatModel`s, each through an `MtpGate`). Returns `true` only when the user asked
/// (`INFR_MTP=1`), [`mtp_enabled`] is `true`, AND the GGUF actually ships an MTP head
/// (`cfg.n_layer_nextn > 0`). If [`mtp_enabled`] were `false` it would warn once and return
/// `false` (the head-bearing GGUF still runs — its `nextn` tensors are simply unused). Extracted
/// because the Vulkan and Metal gates had drifted: one warned on the disabled path, the other
/// silently ignored the env var.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn should_use_mtp(cfg: &crate::Config, ec: &crate::EngineConfig) -> bool {
    if !ec.spec.mtp {
        return false;
    }
    if !mtp_enabled() {
        tracing::warn!(
            "[infr] INFR_MTP=1 ignored: MTP speculative decode is disabled (known-broken — it \
             no longer matches greedy output under the int8 decode kernels; see README). \
             Running the ordinary decode path."
        );
        return false;
    }
    cfg.n_layer_nextn > 0
}

/// Cheap arch/head check from a resolved GGUF path — no `Config`/tensor validation, just the
/// metadata flag (mirrors `diffusion::is_diffusion_gemma`'s "peek without a full load" convention).
/// `infr compare`'s MTP DECODE section and the `--sweep` `mtp` column (issue #33 —
/// perf-bottleneck visibility) use this to decide whether a model needs the extra measurement at
/// all, cheaper than `Config::from_gguf` (which validates every other field too) for a check this
/// narrow. Callers must ALSO check [`mtp_enabled`] — this reports whether the FILE carries an
/// MTP head (`nextn_predict_layers > 0`), leaving the enablement check to [`mtp_enabled`].
/// `false` for a file infr does not read.
///
/// # Errors
/// When the file cannot be read or is damaged.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn has_mtp_head(path: &std::path::Path) -> infr_gguf::Result<bool> {
    let Some(g) = crate::arch::peek_header(path)? else {
        return Ok(false);
    };
    let arch = g.metadata().str("general.architecture").unwrap_or("");
    Ok(g.metadata()
        .u64(&format!("{arch}.nextn_predict_layers"))
        .unwrap_or(0)
        > 0)
}

/// The head's graph as a `rows`-row forward at `start_pos` builds it, with `Q4_K` stand-ins for
/// its weights, for the arena reserve estimate.
#[cfg(all(test, vulkan_backend))]
pub(crate) fn mtp_graph_for_estimate(
    cfg: &crate::Config,
    max_ctx: usize,
    rows: usize,
    start_pos: usize,
) -> infr_core::graph::Graph {
    let wspecs = vec![(infr_core::tensor::DType::Q4K, 32); weights::head_weight_count(cfg)];
    build_mtp_graph(cfg, &wspecs, max_ctx, rows, start_pos, false, true).0
}

/// The `qwen35moe` head's tests.
#[cfg(test)]
#[path = "mtp/moe_tests.rs"]
mod moe_tests;
#[cfg(test)]
#[path = "mtp/mtp_tests.rs"]
mod tests;
