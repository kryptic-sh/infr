//! The small-m `Op::MoeFfn` arm: id-indexed expert GEMVs over every (token, expert) pair, and the
//! scratch handle they use.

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
            Self::Pool(k) => pool[k].as_ref(),
            Self::Own(b) => b.as_ref(),
        }
    }

    /// Move an owned (escape-path) buffer into `transient` so the recording can't reference a freed
    /// buffer. Pooled buffers are owned by `pool` (drained into `transient` at the end of the loop),
    /// so `Pool` is a no-op here.
    fn into_transient(self, transient: &mut Vec<Box<dyn Buffer>>) {
        if let Self::Own(b) = self {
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

/// The small-m arm of [`moe_ffn`]: id-indexed GEMVs over every (token, expert) pair.
pub(super) fn small_m_ffn(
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
    // AND tiny prefill chunks like `pp4`): the batched path (`batched`) pays a near-fixed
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
    // batched arm's packed scratch), resolved at each use site via `SmB::get(pool)`.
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
    let gubuf = if fused_gate_up {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_gu", n_slots * 2 * nff)?)
    } else {
        None
    };
    let gbuf = if fused_gate_up {
        None
    } else {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_g", n_slots * nff)?)
    };
    let ubuf = if fused_gate_up {
        None
    } else {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_u", n_slots * nff)?)
    };
    let abuf = sm_buf(pool, be_, no_pool, "moe_sm_a", n_slots * nff)?;
    let ybuf = sm_buf(pool, be_, no_pool, "moe_sm_y", n_slots * ne)?;
    // All `sm_buf` allocations are done — from here `pool` is only indexed immutably (via
    // `SmB::get`), so multiple pooled buffers can be resolved at once (the batched arm's
    // `pool[&k]` discipline).
    let xb = r(x)?;
    // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the experts
    // (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
    let rxb = r(router_x)?;

    // Router logits over all experts, all `rows` tokens in one dispatch.
    let rdt = graph.desc(router).dtype;
    let rw = r(router)?;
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
        scale,
        gating_u32,
        norm_w,
        has_bias,
        n_expert_groups,
        n_expert_groups_used,
        hash_buf,
        hash,
    )?;
    // EP: rewrite the global top-k ids into this rank's local shard indices (out-of-band →
    // id 0, weight 0). The id-indexed expert GEMVs then read the local bank; the weighted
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
        r(down_exps)?,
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
    let dstb = r(dst)?;
    rec.zero(dstb, rows * ne);
    match down_scale {
        Some(ds) => rec.moe_accumulate_scaled(
            ybuf.get(pool),
            wts.get(pool),
            ids.get(pool),
            r(ds)?,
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
            weight_before,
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
            r(gate_exps)?,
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
        // the activation — see `moe_weight_scale`'s doc. `moe_accumulate` in `small_m_ffn` is told
        // `prescaled` so it doesn't apply the weight a second time.
        if weight_before {
            rec.moe_weight_scale(gubuf.get(pool), wts.get(pool), n_slots, 2 * nff);
        }
        match act {
            Activation::Silu => {
                rec.silu_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff, swiglu_clamp)
            }
            Activation::Gelu => {
                rec.gelu_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff, swiglu_clamp)
            }
            Activation::Sigmoid => {
                return Err(be(
                    "vulkan adapter: fused_gate_up MoeFfn Sigmoid unsupported",
                ));
            }
            Activation::ReluSquared => return Err(be(super::MOE_RELU_SQUARED_REFUSAL)),
        }
    } else {
        // Split per-role expert GEMVs: gate/up read the shared row; down reads each slot's act.
        let (gbuf, ubuf) = gbuf
            .as_ref()
            .zip(ubuf.as_ref())
            .expect("a split gate/up pooled both outputs above");
        rec.linear_native_id_multi(
            gdt,
            r(gate_exps)?,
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
            r(up_exps)?,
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
        if weight_before {
            rec.moe_weight_scale(gbuf.get(pool), wts.get(pool), n_slots, nff);
            rec.moe_weight_scale(ubuf.get(pool), wts.get(pool), n_slots, nff);
        }
        match act {
            Activation::Silu => rec.silu_mul(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                n_act,
                swiglu_clamp,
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
            Activation::ReluSquared => return Err(be(super::MOE_RELU_SQUARED_REFUSAL)),
        }
    }
    Ok(())
}
