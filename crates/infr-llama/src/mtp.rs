//! MTP (multi-token prediction) head weights + forward for qwen35 (issue #33 — see
//! `docs/models/mtp.md`).
//!
//! `weights` locates + shape-checks the tensors the head's 1-layer graph needs
//! (`load_mtp_head`). `graph` holds the head's 1-layer forward as its own backend-generic
//! `Graph` (`build_mtp_graph` and the chained `build_mtp_draft_chain_graph`, whose layer follows
//! the trunk's `c.attn_out_gate` branch in `seam/runner/attention.rs`, except that it copies the q
//! and gate halves out first — see `emit_step`). `draft` holds the two engine-level driver
//! primitives `docs/models/mtp.md` specifies (`catch_up`/`draft`, porting
//! `common/speculative.cpp`'s `common_speculative_impl_draft_mtp`). `MtpHeadSession` is a session
//! over the head's OWN 1-layer KV, driven by tokens/h-rows the CALLER supplies (from the trunk's
//! `h_out` tap); the generation loop that drives it is in `spec`. This module holds the opt-in
//! decision.
//!
//! The head layer sits at GGUF index `blk.{n_layer}` (`Config::n_layer` is already the TRUNK
//! count — see `Config::n_layer_nextn`'s doc), one index past the trunk's last layer, and carries
//! a FULL qwen35 attention-layer tensor set (same names/shapes/interleaved-q+gate layout as a
//! trunk full-attention layer, `docs/models/qwen35.md`) plus the `nextn.*` bridging tensors.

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
pub use backends::*;
pub use draft::{DEFAULT_P_MIN, catch_up, draft};
use draft::{draft_stochastic, top1_softmax};
pub(crate) use gate::MtpGate;
use graph::{build_mtp_draft_chain_graph, build_mtp_graph};
pub use session::MtpHeadSession;
#[cfg(test)]
use spec::nonleading_base;
pub use spec::{DEFAULT_N_MAX, MtpTiming};
use spec::{MtpBudget, generate_mtp_spec_core};
use weights::{BindWeightFn, build_embed_chain_buf, upload_mtp_head_bufs};
pub use weights::{MtpHeadWeights, MtpTensor, load_mtp_head, resolve_own_embed_table};

/// MASTER KILL-SWITCH for the whole MTP self-speculative decode path — currently **DISABLED**.
///
/// Every MTP entry point (the `chat/{cpu,metal,vulkan}.rs` `INFR_MTP=1` gates, `infr bench`'s
/// `mtp` arm, `infr compare`'s `mtp128` column) routes through this. While it returns `false`:
/// `INFR_MTP=1` is IGNORED with a warning, and a head-bearing GGUF (Qwen3.5-*-MTP) simply runs the
/// ORDINARY non-speculative decode path — the `nextn` head tensors are left unused, which is
/// harmless (they are extra tensors, not a different trunk).
///
/// WHY (2026-07-13): MTP's contract is that its output is token-identical to non-speculative greedy
/// ("pure speedup"). That no longer holds. int8-activation decode kernels — which every fast dtype
/// now uses — carry small per-token rounding noise, and MTP's verify batch and the plain-decode
/// chain it must match are computed at DIFFERENT sequence positions with different KV state. The
/// same noise that plain decode absorbs harmlessly is enough to flip a close-margin greedy argmax
/// across the two streams, so `mtp_spec_matches_target_only_greedy` fails. This is NOT a
/// bit-identity bug (`mmv_row1_bit_identical` passes — decode and verify share one kernel, but for
/// Q4_K and Q6_K under `mmv_mrow.m1_decode`, whose one-row build is another) and NOT an accuracy
/// cliff (the `gpu_seam_matches_cpu_*` tests pass, output stays coherent). It is inherent
/// quantization noise, and it was BLOCKING the int8 decode tier for Q6_K (+10% decode, +34%
/// prefill) and others. Rather than hold every other dtype's win hostage to a speculative-decode
/// path that was already our slowest row (0.59-0.78x vs llama.cpp), MTP is parked.
///
/// TO RE-ENABLE: return `true` here, then make `mtp_spec_matches_target_only_greedy` pass again.
/// The real fix is an accuracy mitigation (e.g. re-verify in f32 when the top-2 logit margin is
/// below a threshold), NOT faster kernels — see `infr_vulkan`'s `mmv_mw_choice` doc.
pub fn mtp_enabled() -> bool {
    false
}

/// The SINGLE MTP opt-in decision the chat backends share (`chat::vulkan`/`chat::metal`/`chat::cpu`
/// `ChatModel`s, each through an `MtpGate`). Returns `true` only when the user asked
/// (`INFR_MTP=1`), MTP is not parked ([`mtp_enabled`]), AND the GGUF actually ships an MTP head
/// (`cfg.n_layer_nextn > 0`). When `INFR_MTP=1` but MTP is parked it warns once and returns `false`
/// (the head-bearing GGUF still runs — its `nextn` tensors are simply unused). Extracted because
/// the Vulkan and Metal gates had drifted: one warned on the parked path, the other silently
/// ignored the env var.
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
/// narrow. Callers must ALSO check [`mtp_enabled`] — while MTP is parked this stays truthful about
/// the FILE (the head really is there), it just must not be acted on. `false` for a file infr does
/// not read.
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
#[cfg(test)]
pub(crate) fn mtp_graph_for_estimate(
    cfg: &crate::Config,
    max_ctx: usize,
    rows: usize,
    start_pos: usize,
) -> infr_core::graph::Graph {
    let wspecs = [(infr_core::tensor::DType::Q4K, 32); 16];
    build_mtp_graph(cfg, &wspecs, max_ctx, rows, start_pos, false, true).0
}

#[cfg(test)]
#[path = "mtp/mtp_tests.rs"]
mod tests;
