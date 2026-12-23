//! One call's graph builder: what each build is asked for.
use super::DecodeHandles;
use infr_core::graph::Graph;

/// What one graph is built for.
pub(super) struct BuildArgs {
    pub(super) batch: usize,
    pub(super) start_pos: usize,
    pub(super) logits_rows: usize,
    pub(super) denoise: bool,
    pub(super) gpu_sc: Option<bool>,
    pub(super) dyn_sc_scale: bool,
    pub(super) h_tap: bool,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
    // Append an in-graph `Op::Copy` from `logits` (post-softcap) into a host-visible
    // Output (`DecodeHandles::logits_host`) when the LM head writes a device-local
    // buffer and the host will read this step's logits.
    pub(super) copy_logits_to_host: bool,
    // build the graph input as TOKEN IDS + an in-graph EmbedGather (gpu_embed
    // callers) instead of the host-embedded f32 `hidden` rows.
    pub(super) use_ids: bool,
    // Sets `Graph::mtp_verify` — see that field's doc. `true` from ONLY the
    // speculative-VERIFY call site in `verify` (`ForwardJob::verify` is `Some`);
    // `false` from every other caller (decode loop, batched prefill, DG denoise).
    pub(super) mtp_verify: bool,
    // LAYER SPAN: emit the ops for `span` only, and carry the residual stream in a
    // caller-owned buffer instead of graph scratch — `hidden` becomes an `Input` the
    // caller binds and the ops mutate in place, so a span that is not the whole model
    // can be chained with the spans around it (`Capabilities::graph_input_inplace` is
    // what makes that chaining real; the seam's layer-major prefill is the caller).
    // `None` = the whole model with `hidden` as scratch — every other call site, and
    // byte-identical to what they built before the parameter existed.
    pub(super) span: Option<std::ops::Range<usize>>,
}

/// The graph builder `generate_dense_backend_bound` makes for one call.
pub(super) type BuildGraph<'a> = dyn Fn(BuildArgs) -> (Graph, DecodeHandles) + 'a;
