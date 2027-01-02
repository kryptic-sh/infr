//! [`ForwardJob`]: what one `generate_dense_backend` call is asked for beyond its prompt.

use super::routing::RouteTap;
use super::runner::PrefillTap;
use super::sc::DenoiseReq;
use super::weights::BoundWeights;

/// Embedding extraction request for [`ForwardJob::embed`]: pools post-`output_norm` hidden
/// states per `pooling` and writes the L2-normalized `[n_embd]` vector to `out` (skipping the LM
/// head matmul).
pub struct EmbedTap<'a> {
    pub pooling: crate::PoolingType,
    pub out: &'a mut Vec<f32>,
}

/// Multi-layer post-layer residual tap request for [`ForwardJob::layer_taps`].
///
/// Captures the post-layer residual `[m, n_embd]` at each requested target layer index in
/// `layers` (in exact request order) and writes the per-row concatenated `[m, layers.len() *
/// n_embd]` floats into `out`.
pub struct LayerTaps<'a> {
    pub layers: &'a [u32],
    pub out: &'a mut Vec<f32>,
}

/// Exported post-RoPE/post-norm target K and V rows (`[m * n_kv * head_dim]` f32 each) for one
/// target attention layer.
#[derive(Clone, Debug, Default)]
pub struct SharedKvLayerData {
    pub layer: usize,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
}

/// Shared-KV tap request for [`ForwardJob::shared_kv_tap`]: exports post-RoPE/post-norm target K
/// and V rows for each target layer index in `layers` (e.g. the designated SWA and full-attention
/// layers for `gemma4-assistant`).
pub struct SharedKvTap<'a> {
    pub layers: &'a [usize],
    pub out: &'a mut Vec<SharedKvLayerData>,
}

/// The optional inputs and outputs of one
/// [`generate_dense_backend`](super::runner::generate_dense_backend) /
/// [`generate_dense_backend_bound`](super::runner::generate_dense_backend_bound) call. `Default`
/// asks for none of them: the ordinary prefill and sampled decode. Set only the fields a call
/// needs.
///
/// `'a` borrows the buffers and requests the caller keeps; `'r` is the lifetime inside the
/// [`RouteTap`] (its forced [`Routing`](super::Routing)). They are separate because `&mut T` is
/// invariant in `T`: one shared lifetime would keep the tap mutably borrowed for as long as the
/// routing lives, and `forced_run` could not read the tap after the call.
#[derive(Default)]
pub struct ForwardJob<'a, 'r> {
    /// What an earlier call on this same backend bound (see [`BoundWeights`]): a cold `state` then
    /// takes those weights and session-stable derivations instead of binding and deriving its
    /// own, and allocates only its KV and IO buffers.
    pub(crate) prebound: Option<&'a BoundWeights>,
    /// A grammar the sampled tokens must follow. It needs host logits, so it turns the
    /// GPU-resident argmax paths off.
    pub(crate) constraint: Option<&'a mut crate::grammar::Constraint>,
    /// Speculative VERIFY: one batched forward of the prompt's un-cached suffix with the LM head
    /// on every suffix row, whose `[m, vocab]` logits are written here.
    pub(crate) verify: Option<&'a mut Vec<f32>>,
    /// GPU-resident MTP verify accept (issue #31): when `Some` alongside `verify`, the VERIFY
    /// branch appends a per-row `Op::Argmax` to the batched forward and downloads the `m` u32
    /// greedy ids into this (leaving `verify`'s logits vec EMPTY, so only `m * 4` bytes cross the
    /// bus, not `m * vocab * 4`). Falls back to the full-logits download (this vec left empty,
    /// `verify` filled as before) when the backend lacks `Capabilities::argmax_rows`, when a
    /// grammar constraint needs host logits, or under `INFR_GPU_ARGMAX=0` /
    /// `INFR_GPU_MTP_ACCEPT=0`. The caller must handle both shapes (`ids.is_empty()` is the host
    /// path).
    pub(crate) verify_ids: Option<&'a mut Vec<u32>>,
    /// Captures the LAST prompt token's raw logits (the per-token loop's first `is_decode` row,
    /// i.e. the causal-prefill result) without disturbing the sampled continuation. Unlike
    /// `verify` (a batched m-row forward, MoE-incompatible) this rides the existing rows == 1
    /// per-token loop, so it works for MoE and diffusion-gemma models too.
    pub(crate) logits_out: Option<&'a mut Vec<f32>>,
    /// MTP h-tap (issue #33, docs/models/mtp.md): captures the LM-head INPUT rows (post
    /// `output_norm`, pre `w_lm`; see `DecodeHandles::h_out`) for the same row(s) `logits_out` /
    /// `verify` came from: `[ne]` for the per-token decode loop's frontier row, `[m * ne]` for
    /// speculative VERIFY's `m` rows. `None` adds no extra op or download (see `h_tap`'s doc on
    /// `build_graph`). This is the MTP driver's primitive (`h_p` in `docs/models/mtp.md`); it is
    /// also checked against the logits (`lm_head(h_row) == logits_row`).
    pub(crate) h_out: Option<&'a mut Vec<f32>>,
    /// Appends the LM-head input row of EVERY prompt row this call feeds before the frontier (the
    /// rows a `max_new == 0` call feeds), `[ne]` each, in position order, whether the batched
    /// prefill or the per-token loop fed it. The layer ops are the ordinary ones: this is what
    /// the MTP prime reads, so that its trunk is plain generation's.
    pub(crate) h_fed: Option<&'a mut Vec<f32>>,
    /// The rows this call feeds are rows plain generation decodes one at a time (generated
    /// tokens), so a batched forward of them takes the decode-matching kernels
    /// (`Graph::mtp_verify`). `false` for prompt rows.
    pub(crate) decoded_rows: bool,
    /// DiffusionGemma canvas denoise (see [`DenoiseReq`]): short-circuits the call into one
    /// forward over the canvas rows.
    pub(crate) denoise_req: Option<DenoiseReq<'a>>,
    /// The in-flight SEQUENCE's own state (`infr serve`): its sampling overrides, its
    /// stop-sequence abort latch, and its turn on the GPU baton. `None` resolves sampling purely
    /// from the env, polls no abort latch and takes no gate. See [`crate::sampling::RequestCtx`].
    pub(crate) req: Option<&'a crate::sampling::RequestCtx>,
    /// Teacher-forced scoring (`crate::tolerance`): when `Some`, every ORDINARY batched-prefill
    /// chunk also runs the LM head over the trailing rows [`PrefillTap::rows`] names, and appends
    /// their logits and positions to the tap, in position order. The layer ops are the production
    /// prefill's unchanged; only the head is added. Left empty when the prompt takes no batched
    /// prefill (a suffix of two tokens or fewer, or a model without one). `None` adds no head,
    /// buffer or download.
    pub(crate) prefill_logits: Option<&'a mut PrefillTap>,
    /// Teacher-forced scoring of a routed-expert model: when `Some`, every graph the ordinary
    /// prefill, the per-token decode and a canvas denoise build also reads back each
    /// router-selected layer's own selection (`Op::MoeRoute`), and with [`RouteTap::forced`] runs
    /// those layers on the supplied selection instead of their own. Positions are the sequence's,
    /// but for a canvas denoise, whose positions are its canvas rows from 0 ([`DenoiseReq`]).
    /// An MTP verify refuses it. `None` adds no op, input, buffer or download.
    pub(crate) route: Option<&'a mut RouteTap<'r>>,
    /// Sequence embedding extraction: runs the forward up through `output_norm` (skipping `w_lm`
    /// and sampling), pools per [`EmbedTap::pooling`], and writes the L2-normalized `[n_embd]`
    /// vector into [`EmbedTap::out`].
    pub(crate) embed: Option<EmbedTap<'a>>,
    /// Multi-layer post-layer residual taps for specialized drafters (`eagle3`, `dflash`): copies
    /// the post-layer residual `[m, n_embd]` at each layer index in [`LayerTaps::layers`] into a
    /// concatenated `[m, K * n_embd]` buffer. `None` adds zero ops, buffers, or downloads.
    pub(crate) layer_taps: Option<LayerTaps<'a>>,
    /// Shared target KV taps for `gemma4-assistant`: exports post-RoPE/post-norm target K and V
    /// rows for each requested target attention layer during verify/prefill. `None` adds zero ops,
    /// buffers, or downloads.
    pub(crate) shared_kv_tap: Option<SharedKvTap<'a>>,
}
