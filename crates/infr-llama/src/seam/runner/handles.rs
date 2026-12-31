//! What a driver binds to a built graph: the graph's handles and the slot's buffers.
use crate::seam::routing::RouteHandles;
use anyhow::{Result as AResult, anyhow};
use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage};
use infr_core::tensor::{DType, TensorId};

/// Graph output handles for one layer's shared-KV tap (`k` in its native post-RoPE dtype and `v`
/// in `DType::F32`).
#[derive(Clone, Copy, Debug)]
pub(super) struct SharedKvHandle {
    pub(super) layer: usize,
    pub(super) k: TensorId,
    pub(super) k_dtype: DType,
    pub(super) v: TensorId,
    pub(super) kvrow: usize,
}

/// Per-layer handles covering `first..first + items.len()`, indexed by absolute layer number. A
/// whole-model graph holds every layer; a layer-span graph holds only its own, so declaration and
/// binding scale with the span rather than the model depth.
#[derive(Clone, Debug)]
pub(in crate::seam) struct LayerSlice<T> {
    first: usize,
    items: Vec<T>,
}

impl<T> LayerSlice<T> {
    pub(super) fn new(first: usize, items: Vec<T>) -> Self {
        Self { first, items }
    }

    /// The absolute layer range this slice covers.
    pub(super) fn range(&self) -> std::ops::Range<usize> {
        self.first..self.first + self.items.len()
    }
}

impl<T> std::ops::Index<usize> for LayerSlice<T> {
    type Output = T;

    fn index(&self, l: usize) -> &T {
        assert!(
            l >= self.first && l < self.first + self.items.len(),
            "layer {l} is outside the graph's span {}..{}",
            self.first,
            self.first + self.items.len()
        );
        &self.items[l - self.first]
    }
}

/// The slot's buffers an execution binds: the KV caches, the weights and rope divisors, and the
/// per-step IO. Every field is a shared borrow of the slot (`SeamKv`), taken once per call.
#[derive(Clone, Copy)]
pub(super) struct SessionBufs<'a> {
    pub(super) kbufs: &'a [Box<dyn Buffer>],
    pub(super) vbufs: &'a [Box<dyn Buffer>],
    pub(super) cbufs: &'a [Vec<Box<dyn Buffer>>],
    pub(super) wbufs: &'a [Box<dyn Buffer>],
    pub(super) rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    pub(super) hidden_buf: &'a dyn Buffer,
    pub(super) pos_buf: &'a dyn Buffer,
    pub(super) ipl_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) q4_ple_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) q4_ple_state: &'a Option<Box<dyn Buffer>>,
    pub(super) dsv41_engram_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) engram_valid_buf: &'a Option<Box<dyn Buffer>>,
    pub(super) host_logits: &'a crate::seam::logits::HostLogits,
}

/// Bind the per-layer IO + weights shared by EVERY decode/prefill/verify/denoise execution: the
/// `rope_freqs` Input (when present), each layer's K/V cache pair and V4 compressed-tier buffers
/// across `layers` (a whole-model graph's `0..n_layer`, or a layer-span graph's own span), the
/// graph's per-step i32/f32 inputs (`step_bufs`, from [`upload_step_inputs`]), and each declared weight
/// handle to the slot of its uploaded buffer (`weight_bufs`). Extracted so the bind sites
/// (denoise, verify, record-once, per-token, prefill chunks) can never drift — a forgotten bind
/// here (e.g. `rope_freqs`) is a live unbound-Input panic at execute. The caller still binds the
/// per-site pieces (hidden/tok_ids, positions, logits, sampling/h-tap/ipl/SC handles).
pub(super) fn bind_layer_io<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    layers: std::ops::Range<usize>,
    bufs: &SessionBufs<'a>,
    step_bufs: &'a [Box<dyn Buffer>],
) {
    let SessionBufs {
        kbufs,
        vbufs,
        cbufs,
        wbufs,
        rf_buf,
        yff_buf,
        q4_ple_state,
        ..
    } = *bufs;
    if let (Some(pid), Some(pb)) = (h.q4_ple_state, q4_ple_state) {
        b.bind(pid, pb.as_ref());
    }
    if let (Some(rid), Some((rb, _))) = (h.rope_freqs, rf_buf) {
        b.bind(rid, rb.as_ref());
    }
    if let (Some(yid), Some((yb, _))) = (h.yarn_ff, yff_buf) {
        b.bind(yid, yb.as_ref());
    }
    debug_assert_eq!(h.k_cache.range(), layers);
    debug_assert_eq!(h.v_cache.range(), layers);
    debug_assert_eq!(h.comp.range(), layers);
    for l in layers {
        b.bind(h.k_cache[l], kbufs[l].as_ref());
        // A layer whose V handle IS its K cache (deepseek4) has no V tensor to bind; binding the
        // placeholder there would rebind the K cache to it.
        if h.v_cache[l] != h.k_cache[l] {
            b.bind(h.v_cache[l], vbufs[l].as_ref());
        }
        for (id, buf) in h.comp[l].iter().zip(&cbufs[l]) {
            b.bind(*id, buf.as_ref());
        }
    }
    let step_ids = h
        .step_i32
        .iter()
        .map(|(id, _)| *id)
        .chain(h.step_f32.iter().map(|(id, _)| *id));
    for (id, buf) in step_ids.zip(step_bufs) {
        b.bind(id, buf.as_ref());
    }
    for (wid, &slot) in h.weights.iter().zip(&h.weight_bufs) {
        b.bind(*wid, wbufs[slot].as_ref());
    }
}

/// The entropy-bound sampler op a denoise graph folds in (`BuildArgs::eb_sample`): the per-step
/// `draws` Input and the `[rows]` outputs the driver binds its session buffers to. `max`/`z` are
/// the row's `max z` and `Z` outputs (`BuildArgs::eb_stats`), present where the backend writes
/// them (Vulkan; the CPU reference too).
pub(super) struct EbSampleHandles {
    pub(super) draws: TensorId,
    pub(super) argmax: TensorId,
    pub(super) entropy: TensorId,
    pub(super) sampled: TensorId,
    pub(super) max: Option<TensorId>,
    pub(super) z: Option<TensorId>,
}

/// Handles into one freshly-built decode graph that the driver re-binds each step.
pub struct DecodeHandles {
    pub(super) hidden: TensorId,
    pub(super) kokoro_tok_in: Option<TensorId>,
    pub(super) positions: TensorId,
    // rope frequency divisors: `rope_freqs.weight` (`Config::rope_freq_factors`) or the generic
    // YaRN ramp (`Config::yarn_rope_divisors`)
    pub(super) rope_freqs: Option<TensorId>,
    // DeepSeek V2+ YaRN per-pair frequency divisors (qk_rope_dim/2 floats): the graph Input the
    // driver binds `yff_buf` to (a per-step f32 Input like `rope_freqs`). `None` for non-yarn.
    pub(super) yarn_ff: Option<TensorId>,
    // gemma4 E2B host-gathered per-layer TOKEN embedding rows `[n_layer*npl]` — the graph Input
    // the driver binds `ipl_buf` to; the GPU prologue turns this into the layer loop's actual
    // per-layer input vector (see `per_layer_inp` in `emit_prologue`).
    pub(super) pl_tok_in: Option<TensorId>,
    pub(super) q4_ple_in: Option<TensorId>,
    pub(super) q4_ple_state: Option<TensorId>,
    pub(super) dsv41_engram_in: Option<TensorId>,
    pub(super) hy_v4_flash_engram_valid_in: Option<TensorId>,
    // Perf: DiffusionGemma in-graph self-conditioning inputs/weight — `Some` only when
    // `build_graph` was called with `gpu_sc: Some(true)` (see `build_graph`'s doc). `sc_logits` is
    // the per-step Input (host-premultiplied previous canvas logits); `sc_embt` is the one-time
    // device weight bound from `SeamKv::sc_embt`, NOT from the ordinary `weights` upload loop.
    pub(super) sc_logits: Option<TensorId>,
    pub(super) sc_embt: Option<TensorId>,
    // The experimental sparse SC plan's dropped-mass Output (`Op::ExpSparseSoft`'s
    // `dst_dropped`, bound from the plan's own readback buffer): `Some` only when the plan was
    // built with `gpu_sc: Some(true)` and `sparse_sc` on.
    pub(super) sc_dropped: Option<TensorId>,
    /// The fused SC plan's (`BuildArgs::sc_fused`) two `[batch]` f32 Inputs: the previous step's
    /// `Op::EbSample` row `max` and `Z`, which the denoise call site binds to that step's
    /// `EbBufs::max`/`z`. `None` unless `gpu_sc == Some(true) && sc_fused`.
    pub(super) sc_max: Option<TensorId>,
    pub(super) sc_z: Option<TensorId>,
    // Vulkan-only perf (`dyn_sc_scale`'s doc on `build_graph`): the 1-element Input the SC
    // subgraph's `Op::Softmax` reads its scale from instead of a baked constant. `Some` only when
    // `build_graph` was called with `gpu_sc: Some(true)` AND `dyn_sc_scale: true`; `None` otherwise
    // (Metal's SC subgraph, and every non-SC build) — mirrors `sc_logits`/`sc_embt`'s gating.
    pub(super) temp_inv: Option<TensorId>,
    // `None` for headless builds (`logits_rows == 0` — the batched-prefill chunks, whose logits
    // nothing consumes); `Some` everywhere else.
    pub(super) logits: Option<TensorId>,
    // Host-visible copy target for a staged decode logits row (`copy_logits_to_host` on
    // `build_graph`): `Some` when the graph appends an in-graph `Op::Copy` from `logits`
    // (post-softcap) into this Output so the transfer runs inside the forward command buffer
    // instead of a separate `be.copy_buffer` (`one_shot` submit + fence wait). `None` when the LM
    // head writes directly or the host does not read the logits on this graph.
    pub(super) logits_host: Option<TensorId>,
    // MTP h-tap (issue #33, docs/models/mtp.md): the LM-head INPUT — the same rows `logits` was
    // computed from, one op earlier (post-`output_norm`, pre-`w_lm`). `Some` only when
    // `build_graph` was called with `h_tap: true`; `None` for every ordinary caller (no extra op,
    // no extra download). This is the primitive the MTP head needs (`h_p` in `docs/models/mtp.md`'s
    // forward pseudocode).
    pub(super) h_out: Option<TensorId>,
    // Multi-layer post-layer residual tap output (`[batch, K * n_embd]` f32): `Some` only when
    // `BuildArgs::layer_taps` is non-empty; `None` for every ordinary caller.
    pub(super) layer_taps_out: Option<TensorId>,
    // Exported post-RoPE/post-norm target K/V outputs for requested shared-KV layers; empty for
    // every ordinary caller.
    pub(super) shared_kv_out: Vec<SharedKvHandle>,
    // GPU embed gather (`use_ids` on `build_graph`): the I32 token-id Input the driver binds
    // instead of uploading embedded f32 rows into `hidden` (which is then an Internal fed by the
    // in-graph `Op::EmbedGather`). `None` on host-embed builds.
    pub(super) tok_ids: Option<TensorId>,
    // GPU stochastic sampling (`gpu_sample` on `build_graph`): the 1-float Input holding this
    // step's host-drawn uniform (see `Op::Sample`). `None` on greedy/host-sampled builds.
    pub(super) u_in: Option<TensorId>,
    // On-device penalties (`gpu_penalties` on `build_graph`): token history buffer (`[hist_cap]`
    // u32) and zero-initialized sparse-cleared scratch (`[vocab]` u32). `None` when penalties are
    // inactive or handled on the host.
    pub(super) pen_hist: Option<TensorId>,
    pub(super) pen_state: Option<TensorId>,
    // GPU-resident greedy sampling (`gpu_argmax` on `build_graph`): the `Op::Argmax` output — one
    // u32 token id (as an f32-slot bit-pattern). The decode loop reads THIS back (4 bytes) instead
    // of the `[vocab]` logits. `None` when the build didn't append the op (sampling temp > 0, a
    // grammar constraint, or a multi-row logits build).
    pub(super) tok_id: Option<TensorId>,
    pub(super) k_cache: LayerSlice<TensorId>,
    pub(super) v_cache: LayerSlice<TensorId>,
    // DeepSeek V4: each layer's compressed-tier buffer Inputs, bound to `SeamKv::cbufs[l]` in
    // `crate::seam::dsv4_comp_bufs` order; empty for every other layer.
    pub(super) comp: LayerSlice<Vec<TensorId>>,
    // DeepSeek V4 built as a PARTIAL layer span (a layer-major prefill): the `[batch, hc_mult *
    // n_embd]` widened residual stream, carried between spans in a caller-owned buffer the ops
    // advance in place. `None` for every whole-model build, where it is graph scratch.
    pub(super) hc_resid: Option<TensorId>,
    // Per-step i32/f32 Inputs whose values the build computed from this graph's positions (V4's
    // compressor plan: APE row ids, gather indices, block rope positions; QSA block reads/pos and
    // unit head weights), with those values. The driver uploads each into a buffer of its own and
    // binds it (`upload_step_inputs`).
    pub(super) step_i32: Vec<(TensorId, Vec<i32>)>,
    pub(super) step_f32: Vec<(TensorId, Vec<f32>)>,
    // The teacher-forced harness's routing handles (`RouteTap`), one per router-selected layer
    // the graph holds, in layer order. Empty on every other build.
    pub(super) route: Vec<RouteHandles>,
    /// The folded entropy-bound sampler op (`BuildArgs::eb_sample`) on a DiffusionGemma denoise
    /// graph, `None` on every other build.
    pub(super) eb: Option<EbSampleHandles>,
    /// The declared weight handles, in declaration order.
    pub(super) weights: Vec<TensorId>,
    /// The `wbufs` slot each handle in `weights` binds.
    pub(super) weight_bufs: Vec<usize>,
}

/// Upload each of `h.step_i32` and `h.step_f32`'s values into a buffer of its own, in order, for
/// [`bind_layer_io`] to bind. Empty, and free, for every graph without such inputs.
pub(super) fn upload_step_inputs(
    be: &dyn Backend,
    h: &DecodeHandles,
) -> AResult<Vec<Box<dyn Buffer>>> {
    let mut out = Vec::with_capacity(h.step_i32.len() + h.step_f32.len());
    for (_, v) in &h.step_i32 {
        let b = be
            .alloc((v.len() * 4).max(4), BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(v))
            .map_err(|e| anyhow!("{e}"))?;
        out.push(b);
    }
    for (_, v) in &h.step_f32 {
        let b = be
            .alloc((v.len() * 4).max(4), BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(b.as_ref(), bytemuck::cast_slice(v))
            .map_err(|e| anyhow!("{e}"))?;
        out.push(b);
    }
    Ok(out)
}
