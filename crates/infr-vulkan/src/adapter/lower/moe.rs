//! `lower_op`'s arms for the mixture-of-experts routing and FFN.

use super::*;

mod batched;
mod small_m;
use batched::{batched_ffn, batched_ffn_kq_fma};
use small_m::small_m_ffn;
pub(in crate::adapter) use small_m::{small_m_int8_dtype_ok, small_m_int8_roles};

/// Whether the batched MoE activation stage implements `act` under `fused_gate_up` / `ungated`.
pub(in crate::adapter) fn batched_act_ok(
    act: Activation,
    fused_gate_up: bool,
    ungated: bool,
) -> bool {
    if ungated {
        matches!(
            act,
            Activation::ReluSquared | Activation::Silu | Activation::Gelu | Activation::GeluErf
        )
    } else if fused_gate_up {
        matches!(
            act,
            Activation::Silu
                | Activation::Gelu
                | Activation::GeluErf
                | Activation::SwigluOai
                | Activation::ReluSquared
                | Activation::Situ { .. }
        )
    } else {
        matches!(
            act,
            Activation::Silu
                | Activation::SwigluOai
                | Activation::ReluSquared
                | Activation::Situ { .. }
        )
    }
}

/// Whether the batched fp32 expert tile (`native_gemm_kq_fma.comp` `-DEXPERT_GRID`) serves this
/// `Op::MoeFfn`: opt-in behind `gemm.kq_fma` (off by default), requires no `i8_dot`, and checks
/// the format's block alignment, column-tile divisibility, activation support, and shared memory.
/// Shared by `lower::moe`, `paged_moe`, and `arena_scratch` so scratch collection and dispatch
/// never disagree.
#[expect(
    clippy::too_many_arguments,
    reason = "the tuning, device caps, and layer dtype/activation/shape facts the arm gate reads"
)]
pub(in crate::adapter) fn batched_kq_fma_ok(
    tuning: &crate::tuning::Tuning,
    max_shared: u32,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
    act: Activation,
    fused_gate_up: bool,
    ungated: bool,
    ne: usize,
    nff: usize,
    gu_width: usize,
    rows: usize,
) -> bool {
    tuning.gemm_kq_fma
        && rows > tuning.moe_small_m
        && batched_act_ok(act, fused_gate_up, ungated)
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
        && crate::kernels::native_gemm_kq_fma_block(gdt).is_some_and(|b| ne.is_multiple_of(b))
        && (fused_gate_up
            || ungated
            || crate::kernels::native_gemm_kq_fma_block(udt).is_some_and(|b| ne.is_multiple_of(b)))
        && crate::kernels::native_gemm_kq_fma_block(ddt).is_some_and(|b| nff.is_multiple_of(b))
        && crate::kernels::native_gemm_kq_fma_expert_shared_bytes(
            crate::kernels::KQ_FMA_EXPERT_BM,
            64,
        ) <= max_shared
}

pub(in crate::adapter) fn moe_shared_expert_add(cx: LowerCtx<'_, '_>, op: &Op) -> Result<()> {
    let r = cx.resolver();
    let op_idx = cx.op_idx;
    let LowerCtx {
        rec,
        fused_shared_expert_add,
        ..
    } = cx;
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
    let fused = fused_shared_expert_add.get(&op_idx).copied();
    let gate = gate.as_ref().map(|g| r(*g)).transpose()?;
    let (dst, residual) = match fused {
        Some(f) => (r(f.dst)?, Some((r(f.residual)?, f.dst_is_a))),
        None => (r(*dst)?, None),
    };
    rec.moe_shared_expert_add(
        r(*moe)?,
        r(*shexp)?,
        gate,
        residual,
        dst,
        *rows as usize,
        *n as usize,
    )?;
    Ok(())
}

/// The router's own selection and nothing run on it (the teacher-forced tolerance
/// comparison): the router dispatch and the `moe_topk` call of the `Op::MoeFfn` arms (`batched`,
/// `small_m`), with no hash selection, so the ids are the ones those arms pick from the same
/// operands. Keep them in step; `gpu_seam_tolerance_own_routing_is_the_selection_it_runs` fails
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
        router_b,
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
        infr_core::graph::MoeGating::SoftmaxWeight => 3u32,
    };
    let bias_buf: &dyn Buffer = match exp_probs_b {
        Some(epb) => r(*epb)?,
        None => be_.unused_binding()?,
    };
    let router_b = router_b.map(r).transpose()?;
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
    rec.moe_topk_biased(
        router_b,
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
    x: TensorId,
    router_x: TensorId,
    router: TensorId,
    gate_exps: TensorId,
    up_exps: TensorId,
    down_exps: TensorId,
    dst: TensorId,
    /// Absorbed residual `Add` operand and operand order, when the shared fusion plan folded the
    /// following `Op::Add` into this FFN's epilogue (`dst` above is then the final `Add` dst).
    residual: Option<(TensorId, bool)>,
    in_scale: Option<TensorId>,
    down_scale: Option<TensorId>,
    fused_gate_up: bool,
    ungated: bool,
    weight_before: bool,
    act: Activation,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
    scale: f32,
    norm_w: bool,
    n_expert_groups: u32,
    n_expert_groups_used: u32,
    ep_band: Option<(u32, u32)>,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
    ne: usize,
    r_ne: usize,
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
    router_b: Option<&'c dyn Buffer>,
    gate_exps_b: Option<&'c dyn Buffer>,
    up_exps_b: Option<&'c dyn Buffer>,
    down_exps_b: Option<&'c dyn Buffer>,
    hash_buf: &'c dyn Buffer,
    hash: bool,
    op_idx: usize,
    fused_add: &'c HashMap<usize, (TensorId, TensorId)>,
    memo_prev: Option<MmvMemo>,
}

/// Whether the batched and small-m MoE arms fuse the activation's output Q8 quantization into its
/// own dispatch (`silu_mul_q8` / `silu_mul_fused_q8` / `gelu_mul_fused_q8` / `gelu_mul_q8` /
/// `swiglu_oai_mul_q8` / `swiglu_oai_mul_fused_q8` / `relu_squared_q8`) instead of writing `ae`
/// for a separate `quant_q8` pass. Requires the down-projection on the plain quantizer
/// (`down_hi == false`, so no outlier remainder buffer), a 32-aligned FFN width whose
/// `n_pairs * nff` total fits in `u32` (the fused kernels' push-constant element count), and an
/// activation with a `-DQ8` build: ungated ReLU², or gated SiLU, GELU, or SwigluOai.
pub(in crate::adapter) fn fuses_act_q8(
    act: Activation,
    ungated: bool,
    down_hi: bool,
    n_pairs: usize,
    nff: usize,
) -> bool {
    !down_hi
        && nff > 0
        && nff.is_multiple_of(32)
        && n_pairs
            .checked_mul(nff)
            .and_then(|n| u32::try_from(n).ok())
            .is_some()
        && if ungated {
            matches!(
                act,
                Activation::ReluSquared | Activation::Gelu | Activation::GeluErf
            )
        } else {
            matches!(
                act,
                Activation::Silu
                    | Activation::Gelu
                    | Activation::GeluErf
                    | Activation::SwigluOai
                    | Activation::Situ { .. }
            )
        }
}

/// MoE FFN over any number of rows: router GEMV → GPU-resident top-k (gating-dependent weighting,
/// ×scale) → expert SwiGLU → weighted accumulate, in the batched (`batched_ffn`) or the small-m
/// (`small_m_ffn`) arm: batched only above `moe_small_m_threshold` rows, on a device with the int8
/// dot, with `moe.int8_experts` on, at expert widths the GEMMs' column tile divides. Mirrors the
/// CPU `Op::MoeFfn` interpreter. Expert banks must use an id-native quant format.
pub(in crate::adapter) fn moe_ffn(
    cx: LowerCtx<'_, '_>,
    op: &Op,
    memo_prev: Option<MmvMemo>,
) -> Result<()> {
    let r = cx.resolver();
    let LowerCtx {
        be_,
        graph,
        op_idx,
        rec,
        transient,
        scratch,
        bindings,
        aliases,
        fused_add,
        fused_moe_add,
        pool,
        mmv_memo,
        ..
    } = cx;
    let Op::MoeFfn {
        x,
        router_x,
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        down_scale,
        fused_gate_up,
        ungated,
        router_ne,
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
        router_b,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
    } = op
    else {
        unreachable!("`lower_op` sends only `Op::MoeFfn` here");
    };
    if *ungated && *fused_gate_up {
        return Err(be(
            "vulkan adapter: Op::MoeFfn ungated is incompatible with fused_gate_up",
        ));
    }
    crate::adapter::moe_fields::check_situ_params(*act, "MoeFfn")?;
    if matches!(act, Activation::Situ { .. })
        && (*ungated || *weight_before || swiglu_clamp.is_some())
    {
        return Err(be(
            "vulkan adapter: Op::MoeFfn Activation::Situ requires gated, output-weighted, unclamped experts",
        ));
    }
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
        infr_core::graph::MoeGating::SoftmaxWeight => 3u32,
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
    let bias = |id: &Option<TensorId>| id.map(r).transpose();
    let (router_b, gate_exps_b, up_exps_b, down_exps_b) = (
        bias(router_b)?,
        bias(gate_exps_b)?,
        bias(up_exps_b)?,
        bias(down_exps_b)?,
    );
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
    let swiglu_clamp =
        crate::adapter::moe_fields::check_swiglu_clamp(*swiglu_clamp, *act, "MoeFfn")?;
    if swiglu_clamp.is_some()
        && (*ungated
            || matches!(act, Activation::Sigmoid | Activation::ReluSquared)
            || *weight_before)
    {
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
    let r_ne = if *router_ne == 0 {
        ne
    } else {
        *router_ne as usize
    };
    if graph.desc(*router).numel() != r_ne * n_expert {
        return Err(be(format!(
            "vulkan adapter: Op::MoeFfn router numel {} != router_ne {r_ne} * n_expert {n_expert}",
            graph.desc(*router).numel()
        )));
    }
    // Expert-parallel (multi-GPU EP) band: under EP this rank's bound expert banks
    // (`gate_exps`/`up_exps`/`down_exps`) hold ONLY experts `[ep_lo, ep_lo+n_expert_local)`
    // of the global `n_expert`. Both arms' router GEMV + `moe_topk` still run over the FULL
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
    // `down_exps` is ALWAYS width-`nff` per expert (unaffected by a fused gate/up), so it has its
    // own stride: both arms walk gate/up at `stride` and down at `down_stride`.
    let stride = if *fused_gate_up { 2 * nff } else { nff } * ne;
    let down_stride = nff * ne;
    let (gdt, udt, ddt) = (
        graph
            .desc(if *ungated { *up_exps } else { *gate_exps })
            .dtype,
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
    if graph.desc(*router_x).numel() < rows * r_ne {
        return Err(be(format!(
            "vulkan adapter: Op::MoeFfn router_x holds {} elements, short of {} (rows={rows}, router_ne={r_ne})",
            graph.desc(*router_x).numel(),
            rows * r_ne
        )));
    }
    // ── The BATCHED arm (`batched_ffn`: the seam's prefill chunks and DiffusionGemma's canvas
    // denoise) routes on the GPU and runs the int8 expert GEMMs over per-expert buckets with no
    // host readback; see it for the pipeline. Its GEMMs take the
    // `infr_core::tensor::MOE_MMQ_DTYPES` formats, for gate, up and down alike, and it refuses
    // any other, so the seam batches prefill only for a model whose expert banks are all in that
    // set.
    //
    // Fused gate_up (diffusion-gemma): native block formats can't be split at an
    // arbitrary row offset without block-alignment gymnastics (Q4_K's superblocks straddle
    // 256-element runs), so instead of two GEMMs at different `w_off`s we run ONE GEMM
    // over the whole [ne, 2*nff] expert slice (`gu_width` below) and split gate/up in the
    // activation kernel — `gelu_mul_fused`/`silu_mul_fused` already implement exactly that
    // split (gate half first, up half second per row), reused unchanged from the small-m
    // arm (`small_m_ffn`). Split gate/up (qwen3moe): unchanged two-GEMM shape.
    //
    // Gated on `rows > moe_small_m_threshold()` (not `rows > 1`): tiny prefill chunks (e.g.
    // `pp4`) take `small_m_ffn` instead; the comment on its fast path says why.
    // ALSO gated on `caps.i8_dot`: the batched path's expert GEMM (`matmul_mmq_experts`, in
    // `batched`) is dp4a int8 ONLY — no coopmat, no scalar sibling. A device lacking packed
    // integer dot product goes to `small_m_ffn` unconditionally instead (its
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
    let fused = fused_moe_add.get(&op_idx).copied();
    let out_dst = fused.map_or(*dst, |f| f.dst);
    let ffn = MoeFfnCx {
        be_,
        graph,
        scratch,
        bindings,
        aliases,
        x: *x,
        router_x: *router_x,
        router: *router,
        gate_exps: *gate_exps,
        up_exps: *up_exps,
        down_exps: *down_exps,
        dst: out_dst,
        residual: fused.map(|f| (f.residual, f.dst_is_a)),
        in_scale: *in_scale,
        down_scale: *down_scale,
        fused_gate_up: *fused_gate_up,
        ungated: *ungated,
        weight_before: *weight_before,
        act: *act,
        swiglu_clamp,
        scale: *scale,
        norm_w: *norm_w,
        n_expert_groups: *n_expert_groups,
        n_expert_groups_used: *n_expert_groups_used,
        ep_band: *ep_band,
        gdt,
        udt,
        ddt,
        ne,
        r_ne,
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
        router_b,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        hash_buf,
        hash,
        op_idx,
        fused_add,
        memo_prev,
    };
    if batched_kq_fma_ok(
        be_.tuning(),
        be_.caps().max_shared_memory_bytes,
        gdt,
        udt,
        ddt,
        *act,
        *fused_gate_up,
        *ungated,
        ne,
        nff,
        gu_width,
        rows,
    ) {
        return batched_ffn_kq_fma(&ffn, rec, pool);
    }
    if rows > moe_small_m_threshold(be_)
        && be_.tuning().int8_dot_active(be_.caps())
        && be_.tuning().moe_int8_experts
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
    {
        return batched_ffn(&ffn, rec, pool);
    }
    small_m_ffn(&ffn, rec, transient, pool, mmv_memo)
}
