//! `lower_op`'s arms for the mixture-of-experts routing and FFN, with the small-m scratch handle.

use super::*;

/// Small-m MoE scratch handle: a pooled `(tag, bytes)` key (the default — rides the per-execute
/// `pool`, so ALL MoE layers share one buffer per tag and the alloc happens at most once), or an
/// owned per-layer zero-filled `Backend::alloc` under the `INFR_MOE_SM_POOL=0` escape. Resolve
/// with [`SmB::get`] at each use site (immutable pool indexing, same discipline as the batched
/// arm's `pool[&k]`); the owned variant is drained into `transient` via [`SmB::into_transient`] so
/// it outlives `rec.finish()` (pooled buffers are moved into `transient` at the end of the loop).
enum SmB {
    Pool((&'static str, usize)),
    Own(Box<dyn Buffer>),
}

impl SmB {
    fn get<'a>(&'a self, pool: &'a ScratchPool) -> &'a dyn Buffer {
        match self {
            SmB::Pool(k) => pool[k].as_ref(),
            SmB::Own(b) => b.as_ref(),
        }
    }

    /// Move an owned (escape-path) buffer into `transient` so the recording can't reference a freed
    /// buffer. Pooled buffers are owned by `pool` (drained into `transient` at the end of the loop),
    /// so `Pool` is a no-op here.
    fn into_transient(self, transient: &mut Vec<Box<dyn Buffer>>) {
        if let SmB::Own(b) = self {
            transient.push(b);
        }
    }
}

/// Allocate one small-m MoE scratch buffer of `elems` f32/u32 elements: pooled uninit by default
/// (every buffer is fully written before it is read within the op — see the small-m arm's scratch
/// doc for the per-buffer argument), or a fresh calloc-contract `Backend::alloc` when `no_pool`
/// (the `INFR_MOE_SM_POOL=0` A/B escape — each device-local zero-fill costs a one-shot submit +
/// queue_wait_idle, the exact per-layer overhead pooling kills).
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn sm_buf(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    no_pool: bool,
    tag: &'static str,
    elems: usize,
) -> Result<SmB> {
    if no_pool {
        Ok(SmB::Own(
            be_.alloc((elems * 4).max(4), BufferUsage::Activations)?,
        ))
    } else {
        Ok(SmB::Pool(pooled(pool, be_, tag, elems * 4)?))
    }
}

pub(in crate::adapter) fn moe_shared_expert_add(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx { rec, .. } = cx;
    let Op::MoeSharedExpertAdd {
        moe,
        shexp,
        gate,
        dst,
        rows,
        n,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MoeSharedExpertAdd` here");
    };
    rec.moe_shared_expert_add(
        r(*moe)?,
        r(*shexp)?,
        r(*gate)?,
        r(*dst)?,
        *rows as usize,
        *n as usize,
    );
    Ok(())
}

/// The router's own selection and nothing run on it (the teacher-forced tolerance
/// comparison): the router dispatch and the `moe_topk` call of the `Op::MoeFfn` arm below,
/// with no hash selection, so the ids are the ones that arm picks from the same operands.
/// Keep the two in step; `gpu_seam_tolerance_own_routing_is_the_selection_it_runs` fails
/// when they select differently.
pub(in crate::adapter) fn moe_route(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        pool,
        ..
    } = cx;
    let Op::MoeRoute {
        router_x,
        router,
        exp_probs_b,
        dst_ids,
        dst_scores,
        ne,
        n_expert,
        n_used,
        gating,
        n_expert_groups,
        n_expert_groups_used,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MoeRoute` here");
    };
    if dst_scores.is_some() {
        return Err(be(
            "vulkan adapter: Op::MoeRoute dst_scores is not implemented (moe_topk writes \
             the selection, not the scores it ranked by)",
        ));
    }
    let (ne, n_expert, n_used) = (*ne as usize, *n_expert as usize, *n_used as usize);
    let rows = graph.desc(*router_x).numel() / ne;
    let gating_u32 = match gating {
        infr_core::graph::MoeGating::Softmax => 0u32,
        infr_core::graph::MoeGating::Sigmoid => 1u32,
        infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
    };
    let bias_buf: &dyn Buffer = match exp_probs_b {
        Some(epb) => r(*epb)?,
        None => be_.unused_binding()?,
    };
    let logits = pooled(pool, be_, "moe_route_logits", rows * n_expert * 4)?;
    // `moe_topk` writes a weight per slot as well; nothing reads these.
    let wts = pooled(pool, be_, "moe_route_wts", rows * n_used * 4)?;
    let (rxb, rw) = (r(*router_x)?, r(*router)?);
    let rdt = graph.desc(*router).dtype;
    if native_dense_supported(rdt) {
        rec.linear_native(rdt, rw, 0, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
    } else if matches!(rdt, infr_core::DType::F32) {
        rec.linear_f32(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
    } else {
        rec.linear(rw, rxb, pool[&logits].as_ref(), rows, ne, n_expert);
    }
    rec.moe_topk(
        pool[&logits].as_ref(),
        r(*dst_ids)?,
        pool[&wts].as_ref(),
        bias_buf,
        rows,
        n_expert,
        n_used,
        1.0,
        gating_u32,
        false,
        exp_probs_b.is_some(),
        *n_expert_groups,
        *n_expert_groups_used,
        be_.unused_binding()?,
        false,
    )?;
    Ok(())
}

/// What the two arms of [`moe_ffn`] share: the op's operands and shape, checked and resolved
/// once.
struct MoeFfnCx<'a, 'c> {
    be_: &'a VulkanBackend,
    graph: &'c Graph,
    scratch: &'c [Option<Box<dyn Buffer>>],
    bindings: &'c Bindings<'c>,
    aliases: Option<&'c crate::pager::WeightAliases>,
    x: &'c TensorId,
    router_x: &'c TensorId,
    router: &'c TensorId,
    gate_exps: &'c TensorId,
    up_exps: &'c TensorId,
    down_exps: &'c TensorId,
    dst: &'c TensorId,
    down_scale: &'c Option<TensorId>,
    fused_gate_up: &'c bool,
    weight_before: &'c bool,
    act: &'c Activation,
    swiglu_clamp: &'c Option<f32>,
    scale: &'c f32,
    norm_w: &'c bool,
    n_expert_groups: &'c u32,
    n_expert_groups_used: &'c u32,
    ep_band: &'c Option<(u32, u32)>,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
    ne: usize,
    n_expert: usize,
    n_used: usize,
    nff: usize,
    rows: usize,
    gu_width: usize,
    stride: usize,
    down_stride: usize,
    ep_lo: u32,
    n_expert_local: usize,
    gating_u32: u32,
    bias_buf: &'c dyn Buffer,
    has_bias: bool,
    hash_buf: &'c dyn Buffer,
    hash: bool,
}

/// MoE FFN (single token): router GEMV → GPU-resident top-k (gating-dependent weighting,
/// ×scale) → fused multi-slot expert SwiGLU (gate/up share the row, down reads each slot's
/// act) → weighted accumulate. Mirrors the production GPU-resident decode path
/// (transformer.rs) and the CPU `Op::MoeFfn` interpreter. Expert banks must use an
/// id-native quant format.
pub(in crate::adapter) fn moe_ffn(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        rec,
        transient,
        scratch,
        bindings,
        aliases,
        pool,
        ..
    } = cx;
    let Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        down_scale,
        fused_gate_up,
        dst,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        scale,
        act,
        gating,
        norm_w,
        weight_before,
        ep_band,
        exp_probs_b,
        n_expert_groups,
        n_expert_groups_used,
        swiglu_clamp,
        expert_ids,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MoeFfn` here");
    };
    // Router gating (softmax vs sigmoid) and renormalization are `moe_topk` push-constant
    // flags — see its shader doc. `weight_before` (llama4: the routing weight scales the
    // expert INPUT) is folded in as a post-GEMM/GEMV, pre-activation scale of the gate/up
    // outputs (`moe_weight_scale`, exact since gate/up are linear — see its shader doc),
    // with the corresponding accumulate/reduce stage told `prescaled` so it doesn't also
    // apply the weight to the (already-weighted) down output.
    let gating_u32 = match gating {
        infr_core::graph::MoeGating::Softmax => 0u32,
        infr_core::graph::MoeGating::Sigmoid => 1u32,
        infr_core::graph::MoeGating::SqrtSoftplus => 2u32,
    };
    // exp_probs_b: resolve if present, else bind the backend's placeholder (the shader
    // ignores it when `has_bias == 0`). One float is enough — the shader reads only
    // indices < n_expert, which push constants clamp before the bias buffer is touched.
    let bias_buf: &dyn Buffer = if let Some(epb) = exp_probs_b {
        r(*epb)?
    } else {
        be_.unused_binding()?
    };
    let has_bias = exp_probs_b.is_some();
    // DeepSeek V4 hash routing: the selection arrives pre-gathered, so `moe_topk` copies
    // it in and skips its whole selection phase (see `moe_topk.comp`). Same dummy-bind
    // shape as `bias_buf` when absent. The two SELECTION-only inputs have nothing left to
    // select on a hash layer, so refuse rather than ignore them.
    let hash_buf: &dyn Buffer = if let Some(hid) = expert_ids {
        r(*hid)?
    } else {
        be_.unused_binding()?
    };
    let hash = expert_ids.is_some();
    if hash && (has_bias || *n_expert_groups > 1) {
        return Err(be(
            "vulkan adapter: MoeFfn expert_ids (hash routing) supplies the selection — \
             exp_probs_b and group routing have nothing to select",
        ));
    }
    if swiglu_clamp.is_some() && (matches!(act, Activation::Sigmoid) || *weight_before) {
        return Err(be(
            "vulkan adapter: MoeFfn swiglu_clamp needs a gated SiLU/GELU with \
             output-side weighting",
        ));
    }
    let (ne, n_expert, n_used, nff) = (
        *ne as usize,
        *n_expert as usize,
        *n_used as usize,
        *n_ff_exp as usize,
    );
    // Expert-parallel (multi-GPU EP) band: under EP this rank's bound expert banks
    // (`gate_exps`/`up_exps`/`down_exps`) hold ONLY experts `[ep_lo, ep_lo+n_expert_local)`
    // of the global `n_expert`. The router GEMV + `moe_topk` below still run over the FULL
    // `n_expert` (the router weight is replicated, so every rank makes the identical global
    // top-k selection); a `moe_ep_band_remap` right after top-k rewrites the selected ids
    // into this rank's LOCAL shard indices (out-of-band → id 0, weight 0) so the expert
    // GEMV/GEMM stages index the local bank (`n_expert_local` distinct experts) and the
    // weighted combine drops the assignments this rank doesn't own. The EP backend then
    // all-reduces every rank's partial `dst`. `None` (single-device) ⇒ `n_expert_local ==
    // n_expert`, no remap ⇒ byte-identical to before this field existed.
    let (ep_lo, n_expert_local) = ep_band.map_or((0u32, n_expert), |(b, nl)| (b, nl as usize));
    // Fused gate_up_exps stores BOTH roles per expert ([ne, 2*nff, n_expert]) — the id-native
    // dtype check below reads `up_exps` too, but the call site binds it to the SAME handle as
    // `gate_exps` when fused (never separately read), so the dtype check still holds.
    // `down_exps` is ALWAYS width-`nff` per expert (unaffected by a fused gate/up) — its own
    // stride, used by the per-token path below (the batched path never sees `fused_gate_up`,
    // guarded above, so reusing `stride` there for gate/up/down alike stays correct).
    let stride = if *fused_gate_up { 2 * nff } else { nff } * ne;
    let down_stride = nff * ne;
    let (gdt, udt, ddt) = (
        graph.desc(*gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    if !(crate::linear::native_id_kernel_name(gdt).is_some()
        && crate::linear::native_id_kernel_name(udt).is_some()
        && crate::linear::native_id_kernel_name(ddt).is_some())
    {
        return Err(be(
            "vulkan adapter: MoeFfn expert banks need an id-native quant format",
        ));
    }
    let rows = graph.desc(*x).numel() / ne;
    // ── BATCHED MoE FFN (rows > 1: the seam's prefill chunks AND DiffusionGemma's canvas
    // denoise): GPU-resident expert routing (top-k → bucket count/scan/scatter, all
    // on-GPU) + a prologue that writes per-expert INDIRECT dispatch args from the counts —
    // so the whole expert loop records with NO host readback (indirect dispatch sizes the
    // GEMMs from the on-GPU counts). Gate/up AND down each independently accept
    // Q4_K/Q5_K/Q6_K/Q8_0/Q5_0/Q5_1/Q2_K/Q3_K (split OR fused gate/up; Q5_0 is what the
    // shipped diffusiongemma-26B-A4B-it-GGUF's down banks use; Q5_1 is what the shipped
    // gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers); Q5_K/Q6_K is what
    // unsloth-dynamic Qwen3.6-MoE quants mix into most layers' gate/up/down banks;
    // Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K) — every dtype
    // routes through the SAME dtype-generic `matmul_mmq_experts` dp4a kernel table, so
    // there's no per-role dtype restriction beyond that shared set — MXFP4/NVFP4 joined it
    // via the IQ4_NL signed-codebook treatment, IQ2_S/IQ3_S (the UD-IQ3_S expert pair) via
    // shared-LUT grid staging. The remaining non-mmq formats (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS,
    // ternary, floats — see `MOE_MMQ_DTYPES`'s DELIBERATE EXCLUSIONS doc) route through the
    // per-token path below regardless of role.
    //
    // Fused gate_up (diffusion-gemma): native block formats can't be split at an
    // arbitrary row offset without block-alignment gymnastics (Q4_K's superblocks straddle
    // 256-element runs), so instead of two GEMMs at different `w_off`s we run ONE GEMM
    // over the whole [ne, 2*nff] expert slice (`gu_width` below) and split gate/up in the
    // activation kernel — `gelu_mul_fused`/`silu_mul_fused` already implement exactly that
    // split (gate half first, up half second per row), reused unchanged from the per-token
    // path. Split gate/up (qwen3moe): unchanged two-GEMM shape.
    //
    // Gated on `rows > moe_small_m_threshold()` (not `rows > 1`): tiny prefill chunks (e.g.
    // `pp4`) take the small-m fast path below instead — see its doc for why.
    // ALSO gated on `caps.i8_dot`: the batched path's expert GEMM (`matmul_mmq_experts`,
    // below) is dp4a int8 ONLY — no coopmat, no scalar sibling. A device lacking packed
    // integer dot product falls through to the small-m path unconditionally instead (its
    // `linear_native_id_multi` id-indexed GEMVs are plain dequant-in-shader, no dp4a) —
    // correct for any `rows`, just without the batched path's cross-token weight-bank
    // reuse (a real perf cost for large-batch MoE prefill on such hardware). The tuning
    // switch `moe.int8_experts` turns the same arms off on a device that has the dot. A
    // gate/up or down width the expert GEMMs' column tile does not divide takes it too
    // (`infr_core::tensor::moe_expert_gemm_widths_ok`: they cover whole tiles only and
    // would leave the rest of the output unwritten). The small-m path is correct at any
    // row count but was measured only up to `infr_core::tensor::MOE_SMALL_M_CHUNK_MAX_ROWS`
    // rows, and a full default chunk through it can hang the GPU (see
    // `moe_small_m_threshold`), so the seam caps such a model's prefill chunk at that
    // height; this arm does not bound `rows` itself.
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let ffn = MoeFfnCx {
        be_,
        graph,
        scratch,
        bindings,
        aliases,
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        dst,
        down_scale,
        fused_gate_up,
        weight_before,
        act,
        swiglu_clamp,
        scale,
        norm_w,
        n_expert_groups,
        n_expert_groups_used,
        ep_band,
        gdt,
        udt,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        rows,
        gu_width,
        stride,
        down_stride,
        ep_lo,
        n_expert_local,
        gating_u32,
        bias_buf,
        has_bias,
        hash_buf,
        hash,
    };
    if rows > moe_small_m_threshold(be_)
        && be_.caps().i8_dot
        && be_.tuning().moe_int8_experts
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
    {
        return batched_ffn(&ffn, rec, transient, pool);
    }
    small_m_ffn(&ffn, rec, transient, pool)
}

/// The batched arm of [`moe_ffn`]: route on the GPU into packed per-expert buckets, then one
/// dispatch per stage of the int8 expert GEMMs.
fn batched_ffn(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    transient: &mut Vec<Box<dyn Buffer>>,
    pool: &mut ScratchPool,
) -> Result<()> {
    let &MoeFfnCx {
        be_,
        scratch,
        bindings,
        aliases,
        x,
        router_x,
        dst,
        fused_gate_up,
        act,
        gdt,
        udt,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        rows,
        gu_width,
        n_expert_local,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    // `matmul_mmq_experts` is dtype-generic (dp4a mmq kernels exist for every dtype in
    // `infr_core::tensor::MOE_MMQ_DTYPES` — that's why `down_ok` already covered the
    // wider set) and role-agnostic (gate/up/down all call the SAME function, just with
    // a different weight handle and stride) — so gate/up get the SAME coverage as
    // down. The uncovered grid i-quants (IQ1_*/IQ2_XXS/IQ2_XS/IQ3_XXS), ternary (TQ*),
    // and float banks have no dp4a-mmq kernel (deliberate — see `MOE_MMQ_DTYPES`'s
    // EXCLUSIONS doc) and stay out; those experts keep the per-token path below.
    //
    // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this gate and infr-llama/seam/
    // runner/session_init.rs's `moe_mmq_ok` both derive from — see its doc for why a mismatch
    // here either silently falls back to per-token prefill (this gate stricter) or compiles
    // a batched graph this adapter then rejects (that gate stricter), and
    // `moe_mmq_drift_test` (this crate's test suite) for the guard that catches drift.
    let mmq_ok = infr_core::tensor::moe_mmq_ok;
    let down_ok = mmq_ok(ddt);
    let act_ok = if *fused_gate_up {
        matches!(act, Activation::Silu | Activation::Gelu)
    } else {
        // qwen3moe/llama4 (the split-gate_up batched callers) ship SiLU only; a non-
        // fused GELU batched kernel doesn't exist (no caller needs it today).
        matches!(act, Activation::Silu)
    };
    if !(mmq_ok(gdt) && mmq_ok(udt) && down_ok && act_ok) {
        return Err(be(format!(
            "vulkan adapter: batched MoeFfn needs a dtype in \
                 infr_core::tensor::MOE_MMQ_DTYPES for gate/up/down \
                 (+ SiLU, or GELU when fused_gate_up) \
                 (got gate={gdt:?} up={udt:?} \
                 down={ddt:?} act={act:?} fused={fused_gate_up})"
        )));
    }
    let alu = |n: usize| be_.alloc_uninit(n.max(4), BufferUsage::Activations);
    let n_pairs = rows * n_used;
    let xb = r(*x)?;
    let yb = r(*dst)?;
    // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the
    // experts (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
    let rxb = r(*router_x)?;

    // ── SINGLE-DISPATCH-PER-STAGE pipeline over the PACKED bucket layout. The old
    // shape ran every stage per expert (8-way waves of indirect dispatches): ~1050
    // dispatches and ~110 barriers per layer, and at pp512 the launch/serialization
    // overhead — not GEMM math — was ~60% of MoE prefill GPU time (quant 25%,
    // gather+scatter+silu 34%). Instead every stage runs ONCE over all n_pairs
    // packed rows: the expert GEMMs put the expert id on gl_WorkGroupID.y
    // (segment = offsets[e]..+counts[e], worst-case row tiles exit immediately),
    // gather fuses into the activation quant, and a per-token reduce over `inv_pos`
    // (assignment → bucket slot, fixed slot order — deterministic, no atomics)
    // replaces the KWAY per-set dst copies + adds. ~13 dispatches per layer, no
    // indirect args, no host readback.
    //
    // The GEMM As stage reads up to 63 rows past a segment end (garbage, results
    // discarded) — pad the packed row dimension so the LAST expert's overread stays
    // in-bounds.
    let npad = n_pairs.div_ceil(64) * 64 + 64;
    let logits = alu(rows * n_expert * 4)?;
    let ids = alu(n_pairs * 4)?;
    let wts = alu(n_pairs * 4)?;
    // Bucket arrays index the LOCAL expert shard under EP (ids are remapped to
    // `[0, n_expert_local)` right after top-k); `n_expert_local == n_expert` off EP.
    // Device-zeroed by `rec.zero(counts,…)` below (bucket_count accumulates), so the
    // non-blocking `alu` alloc is correct — the blocking zeroing alloc would add one
    // pointless host `queue_wait_idle` per MoE layer for a buffer re-zeroed on-GPU anyway.
    let counts = alu(n_expert_local * 4)?;
    let offsets = alu(n_expert_local * 4)?;
    let fill = alu(n_expert_local * 4)?;
    let bucket_rows = alu(n_pairs * 4)?;
    let bucket_wts = alu(n_pairs * 4)?;
    let inv_pos = alu(n_pairs * 4)?;

    // Packed scratch, POOLED — one set serves every MoE layer in the graph. `gu_width`
    // is the fused gate|up GEMM's output width (2*nff) vs split's (nff); `ue` (the
    // split path's separate up-projection buffer) is unused/unallocated when fused.
    let qa = pooled(pool, be_, "moe_qa", npad * ne)?;
    let qda = pooled(pool, be_, "moe_qda", npad * (ne / 32) * 2)?;
    let qsa = pooled(pool, be_, "moe_qsa", npad * (ne / 32) * 2)?;
    let ge = pooled(pool, be_, "moe_ge", npad * gu_width * 4)?;
    let ue = if *fused_gate_up {
        None
    } else {
        Some(pooled(pool, be_, "moe_ue", npad * nff * 4)?)
    };
    let ae = pooled(pool, be_, "moe_ae", npad * nff * 4)?;
    let dqa = pooled(pool, be_, "moe_dqa", npad * nff)?;
    let dda = pooled(pool, be_, "moe_dda", npad * (nff / 32) * 2)?;
    let dsa = pooled(pool, be_, "moe_dsa", npad * (nff / 32) * 2)?;
    let ye = pooled(pool, be_, "moe_ye", npad * ne * 4)?;
    // `quant_q8.experts_hi`: each stage whose GEMMs all have an outlier build quantizes
    // on it and carries each block's outlier remainder (`vec2`, 8 bytes a block).
    let hi = be_.tuning().quant_q8_experts_hi;
    let gu_hi = hi
        && crate::recorder::moe_mmq_hi_ok(gdt)
        && (*fused_gate_up || crate::recorder::moe_mmq_hi_ok(udt));
    let down_hi = hi && crate::recorder::moe_mmq_hi_ok(ddt);
    let qha = if gu_hi {
        Some(pooled(pool, be_, "moe_qha", npad * (ne / 32) * 8)?)
    } else {
        None
    };
    let dha = if down_hi {
        Some(pooled(pool, be_, "moe_dha", npad * (nff / 32) * 8)?)
    } else {
        None
    };

    let buckets = Buckets {
        logits: &logits,
        ids: &ids,
        wts: &wts,
        counts: &counts,
        offsets: &offsets,
        fill: &fill,
        bucket_rows: &bucket_rows,
        bucket_wts: &bucket_wts,
        inv_pos: &inv_pos,
    };
    route_into_buckets(ffn, &buckets, rxb, n_pairs, rec)?;

    let pass = ExpertPass {
        xb,
        yb,
        n_pairs,
        qa,
        qda,
        qsa,
        ge,
        ue,
        ae,
        dqa,
        dda,
        dsa,
        ye,
        qha,
        dha,
    };
    run_bucketed_experts(ffn, &buckets, &pass, rec, pool)?;
    transient.extend([
        logits,
        ids,
        wts,
        counts,
        offsets,
        fill,
        bucket_rows,
        bucket_wts,
        inv_pos,
    ]);
    Ok(())
}

/// The small-m arm of [`moe_ffn`]: id-indexed GEMVs over every (token, expert) pair.
fn small_m_ffn(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    transient: &mut Vec<Box<dyn Buffer>>,
    pool: &mut ScratchPool,
) -> Result<()> {
    let &MoeFfnCx {
        be_,
        graph,
        scratch,
        bindings,
        aliases,
        x,
        router_x,
        router,
        down_exps,
        dst,
        down_scale,
        fused_gate_up,
        weight_before,
        scale,
        norm_w,
        n_expert_groups,
        n_expert_groups_used,
        ep_band,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        rows,
        down_stride,
        ep_lo,
        n_expert_local,
        gating_u32,
        bias_buf,
        has_bias,
        hash_buf,
        hash,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    // ── SMALL-m fast path (`rows` ≤ `moe_small_m_threshold()`, covering decode's rows==1
    // AND tiny prefill chunks like `pp4`): the batched path above pays a near-fixed
    // per-ACTIVE-expert cost — its tiled GEMM streams that expert's FULL weight bank no
    // matter how few rows use it (inherent to any approach — the weight has to be read
    // once if the expert is used at all), but ALSO pays quant_q8_gather + bucket
    // count/scan/scatter and a 64-row-tile GEMM that computes 60+ garbage rows when only
    // 1-8 are real. For a handful of tokens that overhead dominates. Instead: one dispatch
    // per stage computes ALL `rows*n_used` (token, expert) pairs' id-indexed GEMVs
    // directly against the native block format (no int8 quant pass, no bucket sort) —
    // `linear_native_id_multi`'s `rows` widening (see its doc) flattens `(row, slot)` into
    // the same indexing the decode path always used for its single token. Trade-off: an
    // expert used by more than one of the `rows` tokens gets its weight bank re-read once
    // per occurrence (no shared BM=64-row-tile reuse like the batched path gets), so this
    // loses once `rows` grows enough for cross-token expert overlap to matter — hence the
    // threshold (measured; see `moe_small_m_threshold`'s doc).
    //
    // Per-layer scratch rides the per-execute `pool` (same (tag, bytes) key across layers
    // → same buffer; the recorder's hazard tracking serializes the reuse, exactly like the
    // batched arm's packed scratch above), resolved at each use site via `SmB::get(pool)`.
    // Every one of these 7 buffers is FULLY WRITTEN before it is read within this op, so
    // `pooled`'s alloc_uninit is safe (no zero-init needed): the router GEMV writes all
    // `rows*n_expert` logits; `moe_topk` writes all `n_slots = rows*n_used` ids/wts
    // (n_slots is EXACT — every top-k slot is a real assignment, no padding/unrouted rows
    // like the batched path's `npad`); the id-GEMVs write every `n_slots` row of gate/up,
    // act, and y; and `dst` (a separate scratch tensor, not one of these) is explicitly
    // `rec.zero`'d before the accumulate. The previous shape alloc'd 7 FRESH zero-filled
    // buffers per MoE layer per execute — `Backend::alloc`'s calloc contract fills each
    // device-local buffer through a one-shot submit + queue_wait_idle (~27us each), and at
    // qwen3moe's 48 MoE layers that was ~340 fence-waited submits of pure host stall
    // (decode never sees this — record-once replay allocs the pool once).
    // `INFR_MOE_SM_POOL=0` restores the per-layer zeroed allocs (A/B correctness oracle).
    let no_pool = !be_.cfg().kernels.vulkan.moe_sm_pool;
    let n_slots = rows * n_used;
    let logits = sm_buf(pool, be_, no_pool, "moe_sm_logits", rows * n_expert)?;
    let ids = sm_buf(pool, be_, no_pool, "moe_sm_ids", n_slots)?;
    let wts = sm_buf(pool, be_, no_pool, "moe_sm_wts", n_slots)?;
    // Fused: one [n_slots, 2*nff] gate|up buffer (gate half first, up half second per row —
    // `Op::GatedActFused`'s convention); split: separate [n_slots, nff] gate/up buffers.
    let gubuf = if *fused_gate_up {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_gu", n_slots * 2 * nff)?)
    } else {
        None
    };
    let gbuf = if *fused_gate_up {
        None
    } else {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_g", n_slots * nff)?)
    };
    let ubuf = if *fused_gate_up {
        None
    } else {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_u", n_slots * nff)?)
    };
    let abuf = sm_buf(pool, be_, no_pool, "moe_sm_a", n_slots * nff)?;
    let ybuf = sm_buf(pool, be_, no_pool, "moe_sm_y", n_slots * ne)?;
    // All `sm_buf` allocations are done — from here `pool` is only indexed immutably (via
    // `SmB::get`), so multiple pooled buffers can be resolved at once (the batched arm's
    // `pool[&k]` discipline).
    let xb = r(*x)?;
    // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the experts
    // (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
    let rxb = r(*router_x)?;

    // Router logits over all experts, all `rows` tokens in one dispatch.
    let rdt = graph.desc(*router).dtype;
    let rw = r(*router)?;
    rec.op_part(Part::Router);
    if native_dense_supported(rdt) {
        rec.linear_native(rdt, rw, 0, rxb, logits.get(pool), rows, ne, n_expert);
    } else if matches!(rdt, infr_core::DType::F32) {
        // qwen3moe ships the router (ffn_gate_inp) as F32 — the f16 GEMV would read its
        // bytes as f16 garbage and route to arbitrary experts.
        rec.linear_f32(rw, rxb, logits.get(pool), rows, ne, n_expert);
    } else {
        rec.linear(rw, rxb, logits.get(pool), rows, ne, n_expert);
    }
    rec.op_part(Part::ExpertsGateUp);
    // Top-`n_used` per token (gating-dependent weighting), weights pre-scaled by `scale`.
    rec.moe_topk(
        logits.get(pool),
        ids.get(pool),
        wts.get(pool),
        bias_buf,
        rows,
        n_expert,
        n_used,
        *scale,
        gating_u32,
        *norm_w,
        has_bias,
        *n_expert_groups,
        *n_expert_groups_used,
        hash_buf,
        hash,
    )?;
    // EP: rewrite the global top-k ids into this rank's local shard indices (out-of-band →
    // id 0, weight 0). The id-indexed GEMVs below then read the local bank; the weighted
    // `moe_accumulate` drops the zero-weight (out-of-band) slots. No-op off EP.
    if ep_band.is_some() {
        rec.moe_ep_band_remap(
            ids.get(pool),
            wts.get(pool),
            n_slots,
            ep_lo,
            ep_lo + n_expert_local as u32,
        );
    }
    let pass = SmallGateUp {
        xb,
        n_slots,
        ids: &ids,
        wts: &wts,
        gubuf: &gubuf,
        gbuf: &gbuf,
        ubuf: &ubuf,
        abuf: &abuf,
    };
    small_m_gate_up(ffn, &pass, rec, pool)?;
    rec.op_part(Part::ExpertsDown);
    rec.linear_native_id_multi(
        ddt,
        r(*down_exps)?,
        ids.get(pool),
        n_used,
        down_stride,
        abuf.get(pool),
        true,
        ybuf.get(pool),
        nff,
        ne,
        rows,
    );
    // `Op::MoeFfn` dst is the pure FFN output (residual Add is a separate op), but
    // moe_accumulate(_scaled) ADDs — zero dst first.
    let dstb = r(*dst)?;
    rec.zero(dstb, rows * ne);
    match down_scale {
        Some(ds) => rec.moe_accumulate_scaled(
            ybuf.get(pool),
            wts.get(pool),
            ids.get(pool),
            r(*ds)?,
            dstb,
            ne,
            n_used,
            rows,
        ),
        None => rec.moe_accumulate(
            ybuf.get(pool),
            wts.get(pool),
            dstb,
            ne,
            n_used,
            rows,
            *weight_before,
        ),
    }
    // Under the `no_pool` escape these are owned per-layer boxes — drain them into
    // `transient` so the recording outlives them; pooled buffers are no-ops here (owned by
    // `pool`, itself drained into `transient` at the end of the op loop).
    for b in [logits, ids, wts, abuf, ybuf] {
        b.into_transient(transient);
    }
    for b in [gubuf, gbuf, ubuf].into_iter().flatten() {
        b.into_transient(transient);
    }
    Ok(())
}

/// The buffers the batched arm's routing fills: the router's output, and the assignments sorted
/// into per-expert buckets.
struct Buckets<'s> {
    logits: &'s Box<dyn Buffer>,
    ids: &'s Box<dyn Buffer>,
    wts: &'s Box<dyn Buffer>,
    counts: &'s Box<dyn Buffer>,
    offsets: &'s Box<dyn Buffer>,
    fill: &'s Box<dyn Buffer>,
    bucket_rows: &'s Box<dyn Buffer>,
    bucket_wts: &'s Box<dyn Buffer>,
    inv_pos: &'s Box<dyn Buffer>,
}

/// Run the router over every row and sort the (token, expert) assignments into per-expert buckets,
/// all on the GPU.
fn route_into_buckets(
    ffn: &MoeFfnCx<'_, '_>,
    buckets: &Buckets<'_>,
    rxb: &dyn Buffer,
    n_pairs: usize,
    rec: &Recorder<'_>,
) -> Result<()> {
    let &MoeFfnCx {
        graph,
        scratch,
        bindings,
        aliases,
        router,
        down_scale,
        scale,
        norm_w,
        n_expert_groups,
        n_expert_groups_used,
        ep_band,
        ne,
        n_expert,
        n_used,
        rows,
        ep_lo,
        n_expert_local,
        gating_u32,
        bias_buf,
        has_bias,
        hash_buf,
        hash,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let &Buckets {
        logits,
        ids,
        wts,
        counts,
        offsets,
        fill,
        bucket_rows,
        bucket_wts,
        inv_pos,
    } = buckets;
    // Router logits for all rows (on `router_x`, NOT `x`), then GPU routing.
    let rdt = graph.desc(*router).dtype;
    let rw = r(*router)?;
    rec.op_part(Part::Router);
    if native_dense_supported(rdt) {
        rec.linear_native(rdt, rw, 0, rxb, logits.as_ref(), rows, ne, n_expert);
    } else if matches!(rdt, infr_core::DType::F32) {
        rec.linear_f32(rw, rxb, logits.as_ref(), rows, ne, n_expert);
    } else {
        rec.linear(rw, rxb, logits.as_ref(), rows, ne, n_expert);
    }
    rec.op_part(Part::ExpertsGateUp);
    rec.moe_topk(
        logits.as_ref(),
        ids.as_ref(),
        wts.as_ref(),
        bias_buf,
        rows,
        n_expert,
        n_used,
        *scale,
        gating_u32,
        *norm_w,
        has_bias,
        *n_expert_groups,
        *n_expert_groups_used,
        hash_buf,
        hash,
    )?;
    // EP: rewrite the global top-k ids into this rank's local shard indices before the
    // bucket sort (out-of-band → id 0, weight 0 — those assignments bucket harmlessly
    // and the weighted combine drops them). No-op off EP.
    if ep_band.is_some() {
        rec.moe_ep_band_remap(
            ids.as_ref(),
            wts.as_ref(),
            n_pairs,
            ep_lo,
            ep_lo + n_expert_local as u32,
        );
    }
    rec.zero(counts.as_ref(), n_expert_local);
    // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
    // clear overlaps the count/scan rather than riding the 1-lane serial scan.
    rec.zero(fill.as_ref(), n_expert_local);
    rec.moe_bucket_count(ids.as_ref(), counts.as_ref(), n_pairs);
    rec.moe_bucket_scan(counts.as_ref(), offsets.as_ref(), n_expert_local);
    // Per-expert down_scale (diffusion-gemma) is baked into `bucket_wts` HERE (the
    // scatter already has the expert id in hand to index it) rather than as a separate
    // post-GEMM pass — `moe_scatter_reduce` then needs no changes at all, and the
    // scale multiply is exactly equivalent to `moe_accumulate_scaled`'s per-token
    // semantics since it's linear in the down output.
    let dsb: Option<&dyn Buffer> = match down_scale {
        Some(ds) => Some(r(*ds)?),
        None => None,
    };
    rec.moe_bucket_scatter(
        ids.as_ref(),
        wts.as_ref(),
        offsets.as_ref(),
        fill.as_ref(),
        bucket_rows.as_ref(),
        bucket_wts.as_ref(),
        inv_pos.as_ref(),
        dsb,
        n_pairs,
        n_used,
    );
    Ok(())
}

/// What the bucketed expert dispatches read and write besides the buckets: the operands, the
/// packed row count and the pooled scratch.
struct ExpertPass<'s> {
    xb: &'s dyn Buffer,
    yb: &'s dyn Buffer,
    n_pairs: usize,
    qa: (&'static str, usize),
    qda: (&'static str, usize),
    qsa: (&'static str, usize),
    ge: (&'static str, usize),
    ue: Option<(&'static str, usize)>,
    ae: (&'static str, usize),
    dqa: (&'static str, usize),
    dda: (&'static str, usize),
    dsa: (&'static str, usize),
    ye: (&'static str, usize),
    qha: Option<(&'static str, usize)>,
    dha: Option<(&'static str, usize)>,
}

/// Quantize the gathered rows, run the expert gate/up GEMMs, the activation and the down GEMM over
/// the buckets, and reduce back to one row per token.
fn run_bucketed_experts(
    ffn: &MoeFfnCx<'_, '_>,
    buckets: &Buckets<'_>,
    pass: &ExpertPass<'_>,
    rec: &Recorder<'_>,
    pool: &ScratchPool,
) -> Result<()> {
    let &MoeFfnCx {
        scratch,
        bindings,
        aliases,
        gate_exps,
        up_exps,
        down_exps,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_used,
        nff,
        rows,
        gu_width,
        stride,
        down_stride,
        n_expert_local,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let &Buckets {
        counts,
        offsets,
        bucket_rows,
        bucket_wts,
        inv_pos,
        ..
    } = buckets;
    let &ExpertPass {
        xb,
        yb,
        n_pairs,
        qa,
        qda,
        qsa,
        ge,
        ue,
        ae,
        dqa,
        dda,
        dsa,
        ye,
        qha,
        dha,
    } = pass;
    let (gw, dw) = (r(*gate_exps)?, r(*down_exps)?);
    // Gather+quant all assignments into the packed layout in one pass.
    let qh = qha.map(|k| pool[&k].as_ref());
    rec.quant_q8_gather_with(
        xb,
        bucket_rows.as_ref(),
        pool[&qa].as_ref(),
        pool[&qda].as_ref(),
        pool[&qsa].as_ref(),
        qh,
        n_pairs,
        ne,
    );
    // `sact` (the activation's per-block min-correction sums) is only READ by the
    // dtypes in `infr_core::tensor::MOE_MMQ_SACT_DTYPES` (Q4_K/Q5_K/Q5_1/Q4_1) — the
    // rest of `MOE_MMQ_DTYPES` are symmetric (no min term), and Q2_K (also
    // min-carrying) self-computes its own narrower Σx in-shader instead (its 16-elem
    // sub-block is half `sact`'s 32-elem granularity — see
    // `native_gemm_mmq_q2_k.comp`'s doc). Same split `down_needs_sact` already uses
    // below. Mirrored per-role here since gate/up can each independently be any
    // `MOE_MMQ_DTYPES` member.
    let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
    rec.matmul_mmq_experts_with(
        gdt,
        "expert_gateup",
        pool[&qa].as_ref(),
        pool[&qda].as_ref(),
        gate_needs_sact.then(|| pool[&qsa].as_ref()),
        qh,
        gw,
        0,
        stride,
        counts.as_ref(),
        offsets.as_ref(),
        pool[&ge].as_ref(),
        rows,
        ne,
        gu_width,
        n_expert_local,
        n_used,
    );
    if let Some(ue) = ue {
        // Split (qwen3moe, llama4): the up GEMM reads the same quantized activations
        // and writes its own buffer — disjoint from the gate GEMM, no barrier needed.
        let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
        rec.suppress_sync(true);
        rec.matmul_mmq_experts_with(
            udt,
            "expert_gateup",
            pool[&qa].as_ref(),
            pool[&qda].as_ref(),
            up_needs_sact.then(|| pool[&qsa].as_ref()),
            qh,
            r(*up_exps)?,
            0,
            stride,
            counts.as_ref(),
            offsets.as_ref(),
            pool[&ue].as_ref(),
            rows,
            ne,
            nff,
            n_expert_local,
            n_used,
        );
        rec.suppress_sync(false);
        // llama4 weight-before-FFN: scale the gate/up GEMM outputs by the packed
        // per-pair routing weight (`bucket_wts`, indexed the same way `ge`/`ue` are
        // packed) BEFORE the activation — exact-equivalent to the CPU's input-side
        // fold (see `moe_weight_scale`'s doc). `moe_scatter_reduce` below is told
        // `prescaled` so it doesn't apply the weight a second time.
        if *weight_before {
            rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts.as_ref(), n_pairs, nff);
            rec.moe_weight_scale(pool[&ue].as_ref(), bucket_wts.as_ref(), n_pairs, nff);
        }
        rec.silu_mul(
            pool[&ge].as_ref(),
            pool[&ue].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
            *swiglu_clamp,
        );
    } else {
        // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second
        // per row) from the single wide GEMM above.
        if *weight_before {
            rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts.as_ref(), n_pairs, gu_width);
        }
        match act {
            Activation::Silu => rec.silu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                *swiglu_clamp,
            ),
            Activation::Gelu => rec.gelu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                *swiglu_clamp,
            ),
            Activation::Sigmoid => {
                return Err(be(
                    "vulkan adapter: fused_gate_up batched MoeFfn Sigmoid unsupported",
                ))
            }
        }
    }
    let dh = dha.map(|k| pool[&k].as_ref());
    rec.op_part(Part::ExpertsDown);
    rec.quant_q8_with(
        pool[&ae].as_ref(),
        pool[&dqa].as_ref(),
        pool[&dda].as_ref(),
        pool[&dsa].as_ref(),
        dh,
        n_pairs,
        nff,
    );
    // The min-carrying down formats (Q4_K/Q5_K's K-quant min, Q5_1/Q4_1's legacy min)
    // bind `sact` — the rest of `MOE_MMQ_DTYPES` are symmetric (no min), and Q2_K
    // self-computes its own min term in-shader (see the gate/up `_needs_sact` comment
    // above), same as the per-token path's dtype-gated `sact` use.
    let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
    rec.matmul_mmq_experts_with(
        ddt,
        "expert_down",
        pool[&dqa].as_ref(),
        pool[&dda].as_ref(),
        down_needs_sact.then(|| pool[&dsa].as_ref()),
        dh,
        dw,
        0,
        down_stride,
        counts.as_ref(),
        offsets.as_ref(),
        pool[&ye].as_ref(),
        rows,
        nff,
        ne,
        n_expert_local,
        n_used,
    );
    rec.moe_scatter_reduce(
        pool[&ye].as_ref(),
        bucket_wts.as_ref(),
        inv_pos.as_ref(),
        yb,
        rows,
        ne,
        n_used,
        *weight_before,
    );
    Ok(())
}

/// What the small-m expert gate/up GEMVs and their activation read and write.
struct SmallGateUp<'s> {
    xb: &'s dyn Buffer,
    n_slots: usize,
    ids: &'s SmB,
    wts: &'s SmB,
    gubuf: &'s Option<SmB>,
    gbuf: &'s Option<SmB>,
    ubuf: &'s Option<SmB>,
    abuf: &'s SmB,
}

/// The id-indexed gate and up GEMVs of every (token, expert) pair, and the activation over them.
fn small_m_gate_up(
    ffn: &MoeFfnCx<'_, '_>,
    pass: &SmallGateUp<'_>,
    rec: &Recorder<'_>,
    pool: &ScratchPool,
) -> Result<()> {
    let &MoeFfnCx {
        scratch,
        bindings,
        aliases,
        gate_exps,
        up_exps,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ne,
        n_used,
        nff,
        rows,
        stride,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let &SmallGateUp {
        xb,
        n_slots,
        ids,
        wts,
        gubuf,
        gbuf,
        ubuf,
        abuf,
    } = pass;
    let n_act = n_slots * nff;
    if let Some(gubuf) = &gubuf {
        // Fused per-role expert GEMV: ONE dispatch over all rows' [ne, 2*nff] expert slices.
        rec.linear_native_id_multi(
            gdt,
            r(*gate_exps)?,
            ids.get(pool),
            n_used,
            stride,
            xb,
            false,
            gubuf.get(pool),
            ne,
            2 * nff,
            rows,
        );
        // llama4 weight-before-FFN: scale the fused gate|up GEMV output by the per-slot
        // routing weight (`wts`, one weight per (token,slot) = one row of `gubuf`) BEFORE
        // the activation — see `moe_weight_scale`'s doc. `moe_accumulate` below is told
        // `prescaled` so it doesn't apply the weight a second time.
        if *weight_before {
            rec.moe_weight_scale(gubuf.get(pool), wts.get(pool), n_slots, 2 * nff);
        }
        match act {
            Activation::Silu => {
                rec.silu_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff, *swiglu_clamp)
            }
            Activation::Gelu => {
                rec.gelu_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff, *swiglu_clamp)
            }
            Activation::Sigmoid => {
                return Err(be(
                    "vulkan adapter: fused_gate_up MoeFfn Sigmoid unsupported",
                ))
            }
        }
    } else {
        // Split per-role expert GEMVs: gate/up read the shared row; down reads each slot's act.
        let (gbuf, ubuf) = (gbuf.as_ref().unwrap(), ubuf.as_ref().unwrap());
        rec.linear_native_id_multi(
            gdt,
            r(*gate_exps)?,
            ids.get(pool),
            n_used,
            stride,
            xb,
            false,
            gbuf.get(pool),
            ne,
            nff,
            rows,
        );
        rec.linear_native_id_multi(
            udt,
            r(*up_exps)?,
            ids.get(pool),
            n_used,
            stride,
            xb,
            false,
            ubuf.get(pool),
            ne,
            nff,
            rows,
        );
        if *weight_before {
            rec.moe_weight_scale(gbuf.get(pool), wts.get(pool), n_slots, nff);
            rec.moe_weight_scale(ubuf.get(pool), wts.get(pool), n_slots, nff);
        }
        match act {
            Activation::Silu => rec.silu_mul(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                n_act,
                *swiglu_clamp,
            ),
            Activation::Sigmoid => rec.mul_sigmoid(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                n_act,
                0,
                0,
                0,
            ),
            Activation::Gelu => rec.gelu_mul_off(
                gbuf.get(pool),
                ubuf.get(pool),
                0,
                0,
                nff,
                0,
                nff,
                0,
                abuf.get(pool),
                n_act,
            ),
        }
    }
    Ok(())
}
