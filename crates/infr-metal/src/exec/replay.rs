//! Record-once decode replay: the tape, what may be recorded on it, and running it back.

use super::*;

/// One recorded dispatch: everything `encode_tg` needs to re-encode it verbatim. The buffer clones
/// are retains, so the tape keeps every transient (intermediate activations, cached weights) alive
/// across replays — replaying reuses the exact buffers the recording ran on.
pub struct TapeEntry {
    pub(super) pso: Pso,
    pub(super) bufs: Vec<MtlBuffer>,
    /// Per-buffer byte offset for `set_buffer` (parallel to `bufs`; all zero except the
    /// fused-QKV weight slices — see the Linear arm's `w_off`).
    pub(super) offs: Vec<u64>,
    /// Bitmask over `bufs`: which buffers this dispatch WRITES. Replay runs a CONCURRENT
    /// encoder and derives the exact barrier placement from these (see `replay_tape`); sites
    /// that don't annotate record `u32::MAX` — treated as writing everything, i.e. serialized.
    pub(super) wmask: u32,
    pub(super) params: Vec<u8>,
    pub(super) threads: usize,
    pub(super) tg: usize,
}

/// A recorded decode forward for the seam's record-once replay (`Capabilities::decode_replay`):
/// the engine compiles the decode graph once (baked pos=0), binds everything once, and re-executes
/// the same plan per token after uploading the new embedding + position. Metal command buffers are
/// single-use, so "replay" here is re-encoding this flat dispatch list — no graph walk, no host
/// mirror, no transient allocation, no routing. Ops whose behavior depends on the position use
/// DYNAMIC-POS kernels that read the bound positions buffer (`attnvec_dyn_*`, `writekv_dyn_f16`;
/// RoPE already reads it), so the recorded params stay valid for every token.
pub struct Tape {
    /// Fingerprint of (op discriminants, tensor count, bound buffers): a tape is replayed only for
    /// a graph with the identical op sequence over the identical bindings. Baked pos /
    /// kv_len MAY differ across tokens — the dynamic-pos kernels ignore them by construction.
    pub(super) fp: u64,
    pub(super) entries: Vec<TapeEntry>,
}

/// Fingerprint the (graph shape, bindings) pair for tape matching. Op kind + tensor count pins the
/// graph structure; the bound buffers' allocation uids pin the weights/caches/IO. Two graphs that
/// agree on all of that and pass [`replay_shape`] differ at most in baked positions, which replay
/// reads dynamically. Uids, not addresses: a freed buffer's address is handed to the next
/// allocation, which would match a tape that still binds the old buffer (see `idcache`).
pub(super) fn replay_fp(g: &infr_core::graph::Graph, bindings: &Bindings) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    let mut mix = |v: u64| {
        h ^= v;
        h = h.wrapping_mul(0x100000001b3);
    };
    mix(g.tensors.len() as u64);
    for op in &g.ops {
        mix(op_name(op).as_ptr() as u64);
    }
    for i in 0..g.tensors.len() {
        if let Some(b) = bindings.get(TensorId(i as u32)) {
            mix(metal_buf(b).uid);
        }
    }
    h
}

/// Classify the GPU-resident decode tail ops that may appear on an otherwise replayable graph.
/// `None` leaves the op to the main replay-shape match; `Some(false)` is an explicit rejection.
pub(super) fn replay_gpu_decode_op_supported(op: &Op, g: &infr_core::graph::Graph) -> Option<bool> {
    match op {
        Op::Argmax { rows, .. } => Some(*rows == 1),
        Op::ArgmaxProb { .. } => Some(true),
        Op::Sample { .. } => Some(true),
        Op::EmbedGather { table, rows, .. } => {
            Some(*rows == 1 && metal_embed_gather_kern(g.desc(*table).dtype).is_some())
        }
        _ => None,
    }
}

/// Is this graph the decode shape the replay tape supports? Every op must be one the recorder
/// handles fully on-device, attention must be the rows=1 f16 shape with a dynamic-pos kernel
/// instantiation (hd 64/128/256), and a QkNormRope must exist to name the positions buffer.
///
/// `m` is the backend's [`MetalCfg`]: the Conv1dSilu/DeltaNet gates mirror their arms'
/// `cfg.deltanet` (`INFR_METAL_DELTANET`) and the MoeFfn gate mirrors `cfg.moe`
/// (`INFR_METAL_MOE`) — each key is read BOTH ways with one meaning.
pub(super) fn replay_shape(g: &infr_core::graph::Graph, bindings: &Bindings, m: &MetalCfg) -> bool {
    use infr_core::graph::TensorKind;
    // The graph's own opt-out (DiffusionGemma), which the Vulkan adapter honours too.
    if g.no_decode_replay {
        return false;
    }
    if !policy::one_positions_tensor(g) {
        return false;
    }
    let mut has_rope = false;
    let mut has_attn = false;
    for op in &g.ops {
        if let Some(supported) = replay_gpu_decode_op_supported(op, g) {
            if !supported {
                return false;
            }
            continue;
        }
        match op {
            Op::ActQuant { .. }
            | Op::RmsNorm { .. }
            | Op::RmsNormAdd { .. }
            | Op::Linear { .. }
            | Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::Add { .. }
            // Qwen2 q/k/v bias: pos-independent elementwise over a bound weight — replay-safe.
            | Op::AddBias { .. } => {}
            Op::QkNormRope { rows, .. } | Op::Rope { rows, .. } => {
                if *rows != 1 {
                    return false;
                }
                has_rope = true;
            }
            // qwen35 (Qwen3-Next) decode ops: all pos-independent, on-device, recurrent state
            // updated in the BOUND buffer — tape-safe when the arm's device gate holds (the
            // host fallbacks can't tape, so the gates mirror the arms').
            // HeadGate (LFM3) is pos-independent elementwise and always on the device.
            Op::QkNorm { .. }
            | Op::Softmax { .. }
            | Op::GatedRmsNorm { .. }
            | Op::Scale { .. }
            | Op::Silu { .. }
            | Op::Gelu { .. }
            | Op::GeluErf { .. }
            | Op::ReluSquared { .. }
            | Op::Xielu { .. }
            | Op::GaussianTopk { .. }
            | Op::MatchMagnitude { .. }
            | Op::AltupPredict { .. }
            | Op::HyperConnectMixIndep { .. }
            | Op::HyperConnectPostIndep { .. }
            | Op::HyperConnectPreGated { .. }
            | Op::HyperConnectPostGated { .. }
            | Op::PleGate { .. }
            | Op::AttnRes { .. }
            | Op::Copy { .. }
            | Op::CopyStrided { .. }
            | Op::HeadGate { .. }
            | Op::MoeSharedExpertAdd { .. } => {}
            Op::GatherI32 { table, .. } => {
                if g.desc(*table).dtype != DType::I32 || bindings.get(*table).is_none() {
                    return false;
                }
            }
            // LFM's ShortConv takes the same device gate as Conv1dSilu.
            Op::Conv1dSilu { state, kernel, .. } => {
                if *kernel > 8 || !m.deltanet || bindings.get(*state).is_none() {
                    return false;
                }
            }
            Op::ShortConv { state, kernel, .. } => {
                if *kernel > 8 || !m.deltanet || bindings.get(*state).is_none() {
                    return false;
                }
            }
            Op::Mamba2 {
                state,
                n_head,
                head_dim,
                d_state,
                n_group,
                ..
            } => {
                if *n_head == 0
                    || *head_dim == 0
                    || *d_state == 0
                    || *n_group == 0
                    || !n_head.is_multiple_of(*n_group)
                    || !m.deltanet
                    || bindings.get(*state).is_none()
                {
                    return false;
                }
            }
            Op::DeltaNet {
                state,
                head_k,
                head_v,
                ..
            } => {
                if policy::deltanet_kpl_index(*head_k as usize).is_none()
                    || !(head_v.is_multiple_of(4) && *head_v <= 1024)
                    || !m.deltanet
                    || bindings.get(*state).is_none()
                {
                    return false;
                }
            }
            Op::Kda {
                state,
                n_vhead,
                n_khead,
                head_k,
                head_v,
                ..
            } => {
                if *head_k == 0
                    || *head_v == 0
                    || *n_khead == 0
                    || *n_vhead == 0
                    || !n_vhead.is_multiple_of(*n_khead)
                    || !m.deltanet
                    || bindings.get(*state).is_none()
                {
                    return false;
                }
            }
            // MoE decode tapes only when the arm takes the fully-on-device path (the gate the
            // MoeFfn arm asks too, `moe_ffn_on_device`): dtypes with expert kernels, in-bounds
            // shapes, separate gate/up banks, no down scale, escape hatch off. The host fallback
            // computes on the CPU per token — a tape can't represent it.
            Op::MoeFfn { .. } => {
                if !moe_ffn_on_device(op, g, m) {
                    return false;
                }
            }
            Op::WriteKv { cache, rows, .. } => {
                if *rows != 1
                    || !matches!(
                        g.desc(*cache).dtype,
                        DType::F16
                            | DType::F32
                            | DType::Bf16
                            | DType::Q8_0
                            | DType::Q4_0
                            | DType::Q4_1
                            | DType::Q5_0
                            | DType::Q5_1
                            | DType::Iq4Nl
                    )
                {
                    return false;
                }
            }
            Op::Penalties { hist, state, .. } => {
                if bindings.get(*hist).is_none() || bindings.get(*state).is_none() {
                    return false;
                }
            }
            Op::AttnTemp {
                rows, floor_scale, ..
            } => {
                if *rows != 1 || *floor_scale == 0 {
                    return false;
                }
            }
            Op::Ssmax { rows, .. } => {
                if *rows != 1 {
                    return false;
                }
            }
            Op::Mla {
                rows,
                k_cache,
                kv_lora_rank,
                qk_rope_dim,
                mask,
                ..
            } => {
                if *rows != 1
                    || g.desc(*k_cache).dtype != DType::F16
                    || *kv_lora_rank + *qk_rope_dim > attention_mla::MLA_MAX_KEY_LEN
                    || *kv_lora_rank > attention_mla::MLA_MAX_KV_LORA_RANK
                    || !matches!(
                        mask,
                        infr_core::graph::AttnMask::Causal
                            | infr_core::graph::AttnMask::SlidingWindow(_)
                    )
                    || bindings.get(*k_cache).is_none()
                {
                    return false;
                }
                has_attn = true;
            }
            Op::TopkMask {
                rows,
                block_ratio,
                top_k,
                dst,
                ..
            } => {
                if *rows != 1
                    || *block_ratio == 0
                    || *top_k == 0
                    || g.desc(*dst).numel() < *top_k as usize
                {
                    return false;
                }
            }
            Op::LightningIndexer {
                rows,
                k_cache,
                block_ratio,
                top_k,
                ..
            } => {
                if *rows != 1
                    || g.desc(*k_cache).dtype != DType::F16
                    || *block_ratio == 0
                    || *top_k == 0
                    || bindings.get(*k_cache).is_none()
                {
                    return false;
                }
            }
            Op::LightningIndexerCand {
                rows,
                k_cache,
                block_ratio,
                top_k,
                cand_block_size,
                cand_top_k,
                ..
            } => {
                if *rows != 1
                    || g.desc(*k_cache).dtype != DType::F16
                    || *block_ratio == 0
                    || *top_k == 0
                    || *cand_block_size == 0
                    || *cand_top_k == 0
                    || bindings.get(*k_cache).is_none()
                {
                    return false;
                }
            }
            Op::MsaIndexer {
                rows,
                k_cache,
                head_dim,
                ..
            } => {
                if *rows != 1
                    || !matches!(g.desc(*k_cache).dtype, DType::F16 | DType::F32)
                    || *head_dim > 512
                    || bindings.get(*k_cache).is_none()
                {
                    return false;
                }
            }
            Op::MsaAttention {
                rows,
                k_cache,
                v_cache,
                head_dim,
                ..
            } => {
                let (kdt, vdt) = (g.desc(*k_cache).dtype, g.desc(*v_cache).dtype);
                if *rows != 1
                    || kdt != vdt
                    || !matches!(kdt, DType::F16 | DType::F32)
                    || *head_dim > 512
                    || bindings.get(*k_cache).is_none()
                    || bindings.get(*v_cache).is_none()
                {
                    return false;
                }
                has_attn = true;
            }
            Op::IndexPool {
                k_cache,
                pool_idxs,
                kpool,
                n_embd,
                ..
            } => {
                if g.desc(*k_cache).dtype != DType::F16
                    || *kpool == 0
                    || *n_embd == 0
                    || bindings.get(*k_cache).is_none()
                    || bindings.get(*pool_idxs).is_none()
                {
                    return false;
                }
            }
            Op::IndexPoolSelect {
                rows,
                pool_idxs,
                tail_idxs,
                n_pool,
                kpool,
                n_head,
                head_dim,
                n_top_pool,
                ..
            } => {
                if *rows != 1
                    || *n_pool == 0
                    || *kpool == 0
                    || *n_head == 0
                    || *head_dim == 0
                    || *n_top_pool == 0
                    || *n_top_pool > *n_pool
                    || bindings.get(*pool_idxs).is_none()
                    || tail_idxs.is_some_and(|t| bindings.get(t).is_none())
                {
                    return false;
                }
            }
            Op::Attention {
                rows,
                head_dim,
                k_cache,
                v_cache,
                comp,
                ..
            } => {
                if comp.is_some() {
                    return false;
                }
                has_attn = true;
                let (kdt, vdt) = (g.desc(*k_cache).dtype, g.desc(*v_cache).dtype);
                // Only a COUPLED pair has a native-read dyn kernel, so require k == v for EVERY
                // format (q8/f32 are coupled by the runner's clamp anyway; f16/f16 is the
                // default). Checking K alone admitted the reachable MIXED K=f16 + V=q4_0/iq4_nl
                // pair (prepass formats compose per-side — the recommended high-K + quant-V
                // shape), and the tape's f16 dyn kernel would read the quantized V cache as
                // half — corrupt decode under replay. Mixed pairs keep the static prepass path.
                let native = kdt == vdt
                    && matches!(
                        kdt,
                        DType::F16 | DType::Q8_0 | DType::Q4_0 | DType::Iq4Nl
                    );
                if *rows != 1 || !matches!(*head_dim, 64 | 128 | 256) || !native {
                    return false;
                }
            }
            _ => return false,
        }
    }
    // Every non-in-place tensor the recording direct-binds must actually be bound.
    for (i, decl) in g.tensors.iter().enumerate() {
        let needs_binding = matches!(decl.kind, TensorKind::Input | TensorKind::Output);
        if needs_binding && bindings.get(TensorId(i as u32)).is_none() {
            return false;
        }
    }
    has_rope && has_attn
}

/// Dynamic-pos vector attention kernel for a KV cache dtype (`replay_shape` admitted it): the
/// name feeds both the recording route and the pipeline-cap check, so they can never disagree.
pub(super) fn dyn_attnvec_kern(dt: DType, hd: usize) -> &'static str {
    match (dt, hd) {
        (DType::Q8_0, 64) => "attnvec_dyn_q8kv_hd64",
        (DType::Q8_0, 256) => "attnvec_dyn_q8kv_hd256",
        (DType::Q8_0, _) => "attnvec_dyn_q8kv_hd128",
        (DType::Q4_0, 64) => "attnvec_dyn_q4_0kv_hd64",
        (DType::Q4_0, 256) => "attnvec_dyn_q4_0kv_hd256",
        (DType::Q4_0, _) => "attnvec_dyn_q4_0kv_hd128",
        (DType::Iq4Nl, 64) => "attnvec_dyn_iq4nlkv_hd64",
        (DType::Iq4Nl, 256) => "attnvec_dyn_iq4nlkv_hd256",
        (DType::Iq4Nl, _) => "attnvec_dyn_iq4nlkv_hd128",
        (_, 64) => "attnvec_dyn_f16kv_hd64",
        (_, 256) => "attnvec_dyn_f16kv_hd256",
        _ => "attnvec_dyn_f16kv_hd128",
    }
}

impl MetalBackend {
    fn encode_tape(&self, cb: &ProtocolObject<dyn MTLCommandBuffer>, tape: &Tape) {
        // CONCURRENT dispatch: with the serial type every dispatch implicitly orders after the
        // previous one. Explicit barriers below preserve only the actual RAW/WAW/WAR hazards.
        let enc = cb
            .computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent)
            .expect("metal: could not create concurrent compute command encoder");
        let mut written: Vec<*const c_void> = Vec::with_capacity(8);
        let mut read: Vec<*const c_void> = Vec::with_capacity(24);
        let mut touched: Vec<&MtlBuffer> = Vec::with_capacity(32);
        for e in &tape.entries {
            let is_w = |i: usize| e.wmask & (1u32 << i.min(31)) != 0;
            let hazard = e.bufs.iter().enumerate().any(|(i, b)| {
                let p = b.as_ptr();
                written.contains(&p) || (is_w(i) && read.contains(&p))
            });
            if hazard {
                let refs: Vec<NonNull<ProtocolObject<dyn MTLResource>>> = touched
                    .iter()
                    .map(|b| NonNull::from(b.as_resource()))
                    .collect();
                if !refs.is_empty() {
                    let ptr = NonNull::new(refs.as_ptr().cast_mut())
                        .expect("non-empty Vec pointer is non-null");
                    // SAFETY: `refs` holds `refs.len()` valid `MTLResource` pointers for the
                    // duration of this barrier call.
                    unsafe { enc.memoryBarrierWithResources_count(ptr, refs.len()) };
                }
                written.clear();
                read.clear();
                touched.clear();
            }
            for (i, b) in e.bufs.iter().enumerate() {
                let p = b.as_ptr();
                if is_w(i) {
                    written.push(p);
                } else {
                    read.push(p);
                }
                if !touched.iter().any(|t| t.as_ptr() == p) {
                    touched.push(b);
                }
            }
            self.note_dispatch(&e.pso, DispatchVia::Replay);
            enc.setComputePipelineState(e.pso.as_metal());
            for (i, b) in e.bufs.iter().enumerate() {
                // SAFETY: `b` is retained by `tape` for the command buffer's lifetime, `e.offs[i]`
                // is in bounds, and `i` is the kernel's buffer slot.
                unsafe { enc.setBuffer_offset_atIndex(Some(b.as_metal()), e.offs[i] as usize, i) };
            }
            if !e.params.is_empty() {
                let ptr = NonNull::new(e.params.as_ptr().cast_mut().cast::<c_void>())
                    .expect("slice pointer is non-null");
                // SAFETY: `e.params` is valid for `e.params.len()` bytes; Metal copies inline bytes.
                unsafe { enc.setBytes_length_atIndex(ptr, e.params.len(), e.bufs.len()) };
            }
            let cap = e.pso.max_total_threads_per_threadgroup() as usize;
            let tg = if e.tg == 0 { cap } else { e.tg.min(cap) }.min(e.threads.max(1));
            enc.dispatchThreads_threadsPerThreadgroup(
                MTLSize {
                    width: e.threads,
                    height: 1,
                    depth: 1,
                },
                MTLSize {
                    width: tg,
                    height: 1,
                    depth: 1,
                },
            );
        }
        enc.endEncoding();
    }

    /// Re-encode a recorded tape: one command buffer, the flat dispatch list, commit + wait.
    /// This IS the per-token decode cost on the replay path — no graph walk, no host mirror,
    /// no allocation.
    pub(super) fn replay_tape(&self, tape: &Tape) -> Result<()> {
        autoreleasepool(|_| {
            let cb = self
                .queue
                .commandBuffer()
                .ok_or_else(|| Error::Backend("metal: could not create command buffer".into()))?;
            self.encode_tape(&cb, tape);
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(&cb);
            if let Some(t0) = t0 {
                let mut pr = self.prof.lock().unwrap();
                pr.add_dispatch(t0.elapsed());
                pr.add_forward();
            }
            waited
        })?;
        self.note_flush_replay(1);
        Ok(())
    }

    /// Under `prof.metal_device_time=flush` a replayed token is never walked op by op, so the
    /// per-op device rows describe the one recorded token; tell the profiler (`counters` mode
    /// disables the tape instead). Respects profiling suppression (warmup).
    fn note_flush_replay(&self, replays: u64) {
        if self.flush_per_op && self.profiling_enabled() {
            infr_core::prof::note_metal_untimed_replay(&self.cfg().prof, replays);
        }
    }

    pub(super) fn replay_capable(&self, g: &infr_core::graph::Graph, bindings: &Bindings) -> bool {
        self.replay_blocker(g, bindings).is_none()
    }

    /// Why [`Self::replay_capable`] refuses `g` over `bindings`, or `None` when the executor
    /// records and replays the tape for it.
    pub(super) fn replay_blocker(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Option<&'static str> {
        if !self.cfg().kernels.vulkan.replay {
            return Some("decode replay is switched off (INFR_SEAM_REPLAY=0)");
        }
        if self.active_counter_set().is_some() {
            return Some("GPU-counter profiling is on, which disables the tape");
        }
        if !replay_shape(g, bindings, self.metal()) {
            return Some("the graph is not a shape the replay tape records (see `replay_shape`)");
        }
        if g.ops.iter().any(|op| matches!(op, Op::Softmax { .. })) {
            let fits = self
                .pipelines
                .get("softmax_wide_f32")
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= 256);
            if !fits {
                return Some(
                    "this device's softmax pipeline allows fewer than 256 threads per \
                     threadgroup, so Softmax falls back to the host",
                );
            }
        }
        if let Some((kern, need)) = g.ops.iter().find_map(|op| match op {
            Op::Attention {
                head_dim: hd @ (64 | 128 | 256),
                k_cache,
                ..
            } => Some((
                dyn_attnvec_kern(g.desc(*k_cache).dtype, *hd as usize),
                attnvec_threads(*hd as usize) as u64,
            )),
            _ => None,
        }) {
            let fits = self
                .pipelines
                .get(kern)
                .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= need);
            if !fits {
                return Some(
                    "this device's dynamic-position attention pipeline allows fewer threads per \
                     threadgroup than the kernel needs",
                );
            }
        }
        None
    }

    /// Does the STATIC walk of `g` over `bindings` decode the position the bound positions
    /// buffer names? The graph-only half is `policy::static_walk_live_positions`; the walk also
    /// needs the positions buffer it reads the live position from to be bound (`run_graph`'s
    /// `dynpos`).
    fn static_walk_live(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> std::result::Result<(), &'static str> {
        let positions = policy::static_walk_live_positions(g)?;
        match bindings.get(positions) {
            Some(b) if metal_buf(b).len >= 4 => Ok(()),
            _ => Err("the positions buffer the walk reads the live position from is not bound"),
        }
    }

    /// `Backend::decode_replay_ready`: `plan`, executed once per token over `bindings` with the
    /// bound positions advanced, decodes each position correctly — by the tape
    /// ([`Self::replay_capable`]) or by a static walk that takes every position from live state
    /// ([`Self::static_walk_live`]).
    pub(crate) fn plan_replays(&self, plan: &dyn Plan, bindings: &Bindings) -> bool {
        plan.as_any()
            .downcast_ref::<infr_core::backend::GraphPlan>()
            .is_some_and(|p| {
                self.replay_capable(&p.graph, bindings)
                    || self.static_walk_live(&p.graph, bindings).is_ok()
            })
    }

    /// The error for a graph built for record-once decode replay (`Graph::replay_only`) that
    /// neither the tape nor a live-position static walk decodes correctly: walking it would
    /// decode at the positions baked into it. `Ok` for every other graph. The same predicate as
    /// [`Self::plan_replays`], so a caller that asked never gets here.
    pub(super) fn refuse_replay_only(
        &self,
        g: &infr_core::graph::Graph,
        bindings: &Bindings,
    ) -> Result<()> {
        if !g.replay_only {
            return Ok(());
        }
        let Err(walk) = self.static_walk_live(g, bindings) else {
            return Ok(());
        };
        let tape = self
            .replay_blocker(g, bindings)
            .unwrap_or("the tape was not recorded");
        Err(Error::Backend(format!(
            "metal backend: refusing to walk a graph built for record-once decode replay \
             (Graph::replay_only), which would decode at its baked positions: the tape does not \
             apply ({tape}) and the static walk does not take every position live ({walk})"
        )))
    }

    pub(crate) fn execute_graph_chain(
        &self,
        plan: &dyn Plan,
        bindings: &Bindings,
        n: usize,
    ) -> Result<Option<Vec<u32>>> {
        if n == 0 || n > 64 || self.active_counter_set().is_some() {
            return Ok(None);
        }
        let Some(g) = plan
            .as_any()
            .downcast_ref::<infr_core::backend::GraphPlan>()
            .map(|p| &p.graph)
        else {
            return Ok(None);
        };
        if !self.replay_capable(g, bindings) {
            // Declining would hand the caller back to `execute_graph`, which refuses the same
            // graph; say why here, where the caller asked for the replay.
            self.refuse_replay_only(g, bindings)?;
            return Ok(None);
        }
        let positions = g.ops.iter().find_map(|op| match op {
            Op::QkNormRope { positions, .. } | Op::Rope { positions, .. } => Some(*positions),
            _ => None,
        });
        let feed = g.ops.iter().find_map(|op| match op {
            Op::EmbedGather { ids, .. } => Some(*ids),
            _ => None,
        });
        let sampled = g
            .ops
            .iter()
            .find_map(|op| match op {
                Op::Sample { dst, .. } => Some(*dst),
                _ => None,
            })
            .or_else(|| {
                g.ops.iter().find_map(|op| match op {
                    Op::Argmax { dst, .. } => Some(*dst),
                    Op::ArgmaxProb { dst_id, .. } => Some(*dst_id),
                    _ => None,
                })
            });
        let (Some(positions), Some(feed), Some(sampled)) = (positions, feed, sampled) else {
            return Ok(None);
        };
        let (Some(pos_buf), Some(feed_buf), Some(sampled_buf)) = (
            bindings.get(positions),
            bindings.get(feed),
            bindings.get(sampled),
        ) else {
            return Ok(None);
        };
        let pos_buf = metal_buf(pos_buf);
        let feed_buf = metal_buf(feed_buf);
        let sampled_buf = metal_buf(sampled_buf);
        if feed_buf.raw.as_ptr() != sampled_buf.raw.as_ptr() {
            return Ok(None);
        }

        // Every step of the chain, before the first runs: `advance` moves the position on the
        // device, where nothing bounds it.
        check_live_position(g, bindings, n)?;

        // Got before any step runs: once one has, the ids come back unless a command buffer
        // fails, which is an error.
        let result = new_shared_buffer(&self.device, n * std::mem::size_of::<u32>())?;
        let advance = self.pipelines.get("advance_position_i32")?;
        let hist_log = g
            .ops
            .iter()
            .find_map(|op| match op {
                Op::Penalties {
                    hist,
                    prompt_len,
                    seed_len,
                    ..
                } => bindings.get(*hist).map(|b| {
                    (
                        metal_buf(b),
                        *prompt_len,
                        *seed_len,
                        g.desc(*hist).numel() as u32,
                    )
                }),
                _ => None,
            })
            .map(|(hb, prompt_len, seed_len, hist_len)| -> Result<_> {
                Ok((
                    self.pipelines.get("hist_log_f32")?,
                    hb,
                    prompt_len,
                    seed_len,
                    hist_len,
                ))
            })
            .transpose()?;
        let fp = replay_fp(g, bindings);
        let mut ids = Vec::with_capacity(n);
        let tape_ready = self
            .replay
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(|t| t.fp == fp);
        if !tape_ready {
            // This runs a step. From here on a decline would make the caller feed the same
            // position again, advancing a recurrent state twice, so a missing tape returns the
            // one id instead (see `Backend::execute_chain`).
            self.execute_graph(plan, bindings)?;
            // SAFETY: the step has completed, every `MetalBuffer` holds at least four shared,
            // page-aligned bytes (`alloc`), and `execute_chain` holds `MetalBackend::access`,
            // so nothing writes them meanwhile.
            ids.push(unsafe { *(sampled_buf.raw.contents() as *const u32) });
            let recorded = self
                .replay
                .lock()
                .unwrap()
                .as_ref()
                .is_some_and(|t| t.fp == fp);
            if !recorded {
                return Ok(Some(ids));
            }
        }

        let remaining = n - ids.len();
        if remaining == 0 {
            return Ok(Some(ids));
        }
        // Compared again under the lock that is held while the tape runs: another thread's
        // `compile` on this backend, which does not take `access`, may have dropped it since.
        let guard = self.replay.lock().unwrap();
        let Some(tape) = guard.as_ref().filter(|t| t.fp == fp) else {
            // A decline is only free before a step has run (see above).
            return Ok((!ids.is_empty()).then_some(ids));
        };
        autoreleasepool(|_| {
            let cb = self
                .queue
                .commandBuffer()
                .ok_or_else(|| Error::Backend("metal: could not create command buffer".into()))?;
            for i in 0..remaining {
                if !ids.is_empty() || i > 0 {
                    let enc = cb.computeCommandEncoder().ok_or_else(|| {
                        Error::Backend("metal: could not create compute command encoder".into())
                    })?;
                    self.note_dispatch(&advance, DispatchVia::Encode);
                    enc.setComputePipelineState(advance.as_metal());
                    // SAFETY: `pos_buf` is bound for the command buffer's lifetime, offset 0 is in
                    // bounds, and slot 0 is `advance_position_i32`'s argument.
                    unsafe { enc.setBuffer_offset_atIndex(Some(pos_buf.raw.as_metal()), 0, 0) };
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc.endEncoding();
                }
                self.encode_tape(&cb, tape);
                if let Some((ref hl_pso, hb, prompt_len, seed_len, hist_len)) = hist_log {
                    let mut hp = Vec::with_capacity(12);
                    hp.extend_from_slice(&prompt_len.to_ne_bytes());
                    hp.extend_from_slice(&seed_len.to_ne_bytes());
                    hp.extend_from_slice(&hist_len.to_ne_bytes());
                    let enc = cb.computeCommandEncoder().ok_or_else(|| {
                        Error::Backend("metal: could not create compute command encoder".into())
                    })?;
                    self.note_dispatch(hl_pso, DispatchVia::Encode);
                    enc.setComputePipelineState(hl_pso.as_metal());
                    let ptr = NonNull::new(hp.as_ptr().cast_mut().cast::<c_void>())
                        .expect("slice pointer is non-null");
                    // SAFETY: buffers stay alive for the command buffer's lifetime at offset 0 and
                    // `hp` is valid for `hp.len()` bytes (copied inline by Metal).
                    unsafe {
                        enc.setBuffer_offset_atIndex(Some(pos_buf.raw.as_metal()), 0, 0);
                        enc.setBuffer_offset_atIndex(Some(sampled_buf.raw.as_metal()), 0, 1);
                        enc.setBuffer_offset_atIndex(Some(hb.raw.as_metal()), 0, 2);
                        enc.setBytes_length_atIndex(ptr, hp.len(), 3);
                    }
                    enc.dispatchThreads_threadsPerThreadgroup(
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                        MTLSize {
                            width: 1,
                            height: 1,
                            depth: 1,
                        },
                    );
                    enc.endEncoding();
                }
                let blit = cb.blitCommandEncoder().ok_or_else(|| {
                    Error::Backend("metal: could not create blit command encoder".into())
                })?;
                // SAFETY: `sampled_buf` holds at least 4 bytes and `result` holds `n * 4` bytes
                // with `i < remaining <= n`.
                unsafe {
                    blit.copyFromBuffer_sourceOffset_toBuffer_destinationOffset_size(
                        sampled_buf.raw.as_metal(),
                        0,
                        result.as_metal(),
                        i * 4,
                        4,
                    );
                }
                blit.endEncoding();
            }
            let t0 = self.profiling_enabled().then(std::time::Instant::now);
            cb.commit();
            let waited = wait_checked(&cb);
            if let Some(t0) = t0 {
                let mut pr = self.prof.lock().unwrap();
                pr.add_dispatch(t0.elapsed());
                pr.add_forward();
            }
            waited
        })?;
        self.note_flush_replay(remaining as u64);
        // SAFETY: `result` holds `n` ids, `remaining <= n`, and its command buffer completed.
        let chained = unsafe {
            std::slice::from_raw_parts(result.contents() as *const u32, remaining).to_vec()
        };
        ids.extend(chained);
        Ok(Some(ids))
    }
}
