//! The small-m `Op::MoeFfn` arm: id-indexed expert GEMVs over every (token, expert) pair, and the
//! scratch handle they use.

use super::*;
use crate::recorder::{ActBias, DownBias, GateUp, Q8Out};

/// Small-m MoE scratch handle: a pooled `(tag, bytes)` key (the default — rides the per-execute
/// `pool`, so ALL MoE layers share one buffer per tag and the alloc happens at most once), or an
/// owned per-layer zero-filled `Backend::alloc` under the `INFR_MOE_SM_POOL=0` escape. Resolve
/// with [`SmB::get`] at each use site (immutable pool indexing, same discipline as the batched
/// arm's `pool[&k]`); the owned variant is drained into `transient` via [`SmB::into_transient`] so
/// it outlives `rec.finish()` (pooled buffers are moved into `transient` at the end of the loop).
enum SmB {
    Pool(ScratchKey),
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

    /// The pool key backing this buffer, when pooled (`None` under the `no_pool` escape).
    fn pool_key(&self) -> Option<ScratchKey> {
        match self {
            Self::Pool(k) => Some(*k),
            Self::Own(_) => None,
        }
    }
}

/// Whether a small-m MoE expert role of `dtype` runs the multi-row int8 `dp4a` id-GEMV
/// (`native_mmv_id_multi.comp`) at `rows > 1` when `caps.i8_dot && moe.int8_experts`.
///
/// Covers `Q4_K`, `Q5_K`, `MXFP4`, `NVFP4`, `Q6_K`, `Q8_0`, `Q4_0`, `IQ4_NL`, `Q2_0`, `PQ2_0`,
/// `Q1_0`, `PQ1_0`, `TQ1_0`, `PTQ1_0`, and `TQ2_0`; other dtypes stay on their wave32 f32
/// subgroup id-GEMV (`native_gemv_id_multi_sg.comp`, where `native_id_sg_choice` admits them) and
/// the tree id-GEMV otherwise.
pub(in crate::adapter) fn small_m_int8_dtype_ok(dt: infr_core::DType) -> bool {
    matches!(
        dt,
        infr_core::DType::Q4K
            | infr_core::DType::Q5K
            | infr_core::DType::Mxfp4
            | infr_core::DType::Nvfp4
            | infr_core::DType::Q6K
            | infr_core::DType::Q8_0
            | infr_core::DType::Q4_0
            | infr_core::DType::Iq4Nl
            | infr_core::DType::Q2_0
            | infr_core::DType::Pq2_0
            | infr_core::DType::Q1_0
            | infr_core::DType::Pq1_0
            | infr_core::DType::Tq1_0
            | infr_core::DType::Ptq1_0
            | infr_core::DType::Tq2_0
    )
}

/// Which small-m MoE expert roles run the multi-row int8 `dp4a` id-GEMV
/// (`native_mmv_id_multi.comp`) at `rows > 1` when `caps.i8_dot && moe.int8_experts`, returning
/// `(gate/up, down)`. `fused` says gate and up are one expert bank, so only `gdt` names it.
/// Shared by the resident and paged small-m arms, the arena scratch planner, and
/// `prefill_is_f32_only` so they cannot drift.
pub(in crate::adapter) fn small_m_int8_roles(
    rows: usize,
    caps: &infr_core::backend::Capabilities,
    tuning: &crate::tuning::Tuning,
    fused: bool,
    gdt: infr_core::DType,
    udt: infr_core::DType,
    ddt: infr_core::DType,
) -> (bool, bool) {
    let sm_i8 = rows > 1 && tuning.int8_dot_active(caps) && tuning.moe_int8_experts;
    let gu_int8 = sm_i8 && (small_m_int8_dtype_ok(gdt) || (!fused && small_m_int8_dtype_ok(udt)));
    let down_int8 = sm_i8 && small_m_int8_dtype_ok(ddt);
    (gu_int8, down_int8)
}

/// Allocate one small-m MoE scratch buffer of `bytes` bytes (4-byte floor): pooled uninit by
/// default, or a fresh calloc-contract `Backend::alloc` when `no_pool`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
fn sm_buf_bytes(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    no_pool: bool,
    tag: &'static str,
    bytes: usize,
) -> Result<SmB> {
    if no_pool {
        Ok(SmB::Own(be_.alloc(bytes.max(4), BufferUsage::Activations)?))
    } else {
        Ok(SmB::Pool(pooled(pool, be_, tag, bytes)?))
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
    sm_buf_bytes(pool, be_, no_pool, tag, elems * 4)
}

/// The small-m arm of [`moe_ffn`]: id-indexed GEMVs over every (token, expert) pair.
pub(super) fn small_m_ffn(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    transient: &mut Vec<Box<dyn Buffer>>,
    pool: &mut ScratchPool,
    mmv_memo: &mut Option<MmvMemo>,
) -> Result<()> {
    let &MoeFfnCx {
        be_,
        graph,
        scratch,
        bindings,
        aliases,
        op_idx,
        fused_add,
        memo_prev,
        x,
        router_x,
        router,
        down_exps,
        dst,
        residual,
        in_scale: _,
        down_scale,
        fused_gate_up,
        ungated,
        weight_before,
        scale,
        act,
        norm_w,
        n_expert_groups,
        n_expert_groups_used,
        ep_band,
        gdt,
        udt,
        ddt,
        ne,
        r_ne,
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
        router_b,
        down_exps_b,
        hash_buf,
        hash,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    // ── SMALL-m fast path (`rows` ≤ `moe_small_m_threshold()`, covering decode's rows==1
    // AND tiny prefill chunks like `pp4`): the batched path (`batched`) pays a near-fixed
    // per-ACTIVE-expert cost — its tiled GEMM streams that expert's FULL weight bank no
    // matter how few rows use it (inherent to any approach — the weight has to be read
    // once if the expert is used at all), but ALSO pays the Q8 row quantize + gather + bucket
    // count/scan/scatter and a 64-row-tile GEMM that computes 60+ garbage rows when only
    // 1-8 are real. For a handful of tokens that overhead dominates. Instead: one dispatch
    // per stage computes ALL `rows*n_used` (token, expert) pairs' id-indexed GEMVs
    // directly against the native block format (no bucket sort; decode `rows == 1` also
    // skips the int8 quant pass, while `rows > 1` banks on covered formats run `quant_q8` +
    // `native_mmv_id_multi` when `caps.i8_dot && moe.int8_experts`) —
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
    // Every pooled buffer (`logits`, `ids`, `wts`, gate/up, act, `y`, and the optional Q8
    // buffers `moe_sm_qa/qda/qsa` and `moe_sm_dqa/dda/dsa` when allocated) is FULLY WRITTEN
    // before it is read within this op, so `pooled`'s alloc_uninit is safe (no zero-init
    // needed): the router GEMV writes all `rows*n_expert` logits; `moe_topk` writes all
    // `n_slots = rows*n_used` ids/wts (n_slots is EXACT — every top-k slot is a real
    // assignment, no padding/unrouted rows like the batched path's `npad`); `quant_q8` writes
    // every row of the Q8 buffers it is given; the id-GEMVs write every `n_slots` row of
    // gate/up, act, and y; and `dst` (a separate scratch tensor, not one of these) is
    // explicitly `rec.zero`'d before the accumulate. The previous shape alloc'd 7 FRESH
    // zero-filled buffers per MoE layer per execute — `Backend::alloc`'s calloc contract fills
    // each device-local buffer through a one-shot submit + queue_wait_idle (~27us each), and at
    // qwen3moe's 48 MoE layers that was ~340 fence-waited submits of pure host stall (decode
    // never sees this — record-once replay allocs the pool once).
    // `INFR_MOE_SM_POOL=0` restores the per-layer zeroed allocs (A/B correctness oracle).
    let no_pool = !be_.cfg().kernels.vulkan.moe_sm_pool;
    let n_slots = rows * n_used;
    let logits = sm_buf(pool, be_, no_pool, "moe_sm_logits", rows * n_expert)?;
    let ids = sm_buf(pool, be_, no_pool, "moe_sm_ids", n_slots)?;
    let wts = sm_buf(pool, be_, no_pool, "moe_sm_wts", n_slots)?;
    // Fused: one [n_slots, 2*nff] gate|up buffer (gate half first, up half second per row —
    // `Op::GatedActFused`'s convention); ungated: only [n_slots, nff] up buffer; split: separate
    // [n_slots, nff] gate/up buffers.
    let gubuf = if fused_gate_up {
        Some(sm_buf(pool, be_, no_pool, "moe_sm_gu", n_slots * 2 * nff)?)
    } else {
        None
    };
    let gbuf = if fused_gate_up || ungated {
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
    // Multi-row int8 `dp4a` id-GEMV (`rows > 1` only — decode `rows == 1` stays on the f32
    // id-GEMVs so `mmv_mw.moe_float` and decode parity remain untouched). Quantizing `xb` once
    // into `(qa, qda, qsa)` shares the Q8 activation across both gate and up.
    let (gu_int8, down_int8) = small_m_int8_roles(
        rows,
        be_.caps(),
        be_.tuning(),
        fused_gate_up || ungated,
        gdt,
        udt,
        ddt,
    );
    let gu_consumer = if gu_int8 && dst != x {
        next_linear_q8_consumer(be_, bindings, graph, fused_add, op_idx, x, rows, ne)
            .filter(|c| c.lo_tags.is_none())
    } else {
        None
    };
    let (gu_tags, gu_rows, gu_memo_tag) = match gu_consumer {
        Some(c) => (c.tags, c.alloc_rows, c.memo_tag),
        None => (("moe_sm_qa", "moe_sm_qda", "moe_sm_qsa"), rows, "moe_sm"),
    };
    let gu_q8 = if gu_int8 {
        Some((
            sm_buf_bytes(pool, be_, no_pool, gu_tags.0, gu_rows * ne)?,
            sm_buf_bytes(pool, be_, no_pool, gu_tags.1, gu_rows * (ne / 32) * 2)?,
            sm_buf_bytes(pool, be_, no_pool, gu_tags.2, gu_rows * (ne / 32) * 2)?,
        ))
    } else {
        None
    };
    let gu_q8_keys = gu_q8.as_ref().and_then(|(qa, da, sa)| {
        Some(Q8Act {
            qa: qa.pool_key()?,
            dact: da.pool_key()?,
            sact: sa.pool_key()?,
        })
    });
    let down_q8 = if down_int8 {
        Some((
            sm_buf_bytes(pool, be_, no_pool, "moe_sm_dqa", n_slots * nff)?,
            sm_buf_bytes(pool, be_, no_pool, "moe_sm_dda", n_slots * (nff / 32) * 2)?,
            sm_buf_bytes(pool, be_, no_pool, "moe_sm_dsa", n_slots * (nff / 32) * 2)?,
        ))
    } else {
        None
    };
    let fuse_act_q8 = down_q8.is_some() && fuses_act_q8(act, ungated, false, n_slots, nff);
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
        rec.linear_native(rdt, rw, 0, rxb, logits.get(pool), rows, r_ne, n_expert);
    } else if matches!(rdt, infr_core::DType::F32) {
        // qwen3moe ships the router (ffn_gate_inp) as F32 — the f16 GEMV would read its
        // bytes as f16 garbage and route to arbitrary experts.
        rec.linear_f32(rw, rxb, logits.get(pool), rows, r_ne, n_expert);
    } else {
        rec.linear(rw, rxb, logits.get(pool), rows, r_ne, n_expert);
    }
    rec.op_part(Part::ExpertsGateUp);
    // Top-`n_used` per token (gating-dependent weighting), weights pre-scaled by `scale`.
    rec.moe_topk_biased(
        router_b,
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
    if let Some((qa, qda, qsa)) = &gu_q8 {
        let reused = gu_q8_keys.as_ref().is_some_and(|keys| {
            MmvMemo::can_reuse(memo_prev, MmvMemo::q8(x, rows, ne, gu_memo_tag, keys))
        });
        if !reused {
            rec.quant_q8(xb, qa.get(pool), qda.get(pool), qsa.get(pool), rows, ne);
        }
        if dst != x
            && let Some(keys) = &gu_q8_keys
        {
            *mmv_memo = Some(MmvMemo::q8(x, rows, ne, gu_memo_tag, keys));
        }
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
        gu_q8: gu_q8.as_ref(),
        down_q8: down_q8.as_ref(),
        fuse_act_q8,
    };
    small_m_gate_up(ffn, &pass, rec, pool)?;
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa)) = &down_q8 {
        if !fuse_act_q8 {
            rec.quant_q8(
                abuf.get(pool),
                dqa.get(pool),
                dda.get(pool),
                dsa.get(pool),
                n_slots,
                nff,
            );
        }
        rec.linear_mmv_id_multi(
            ddt,
            r(down_exps)?,
            dqa.get(pool),
            dda.get(pool),
            dsa.get(pool),
            ids.get(pool),
            n_used,
            down_stride,
            true,
            ybuf.get(pool),
            nff,
            ne,
            rows,
        );
    } else {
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
    }
    // `moe_accumulate(_scaled)` writes every element of `dst` (overwriting the old zero-init
    // requirement; with a fused residual `Add` it writes `residual + acc` instead).
    let dstb = r(dst)?;
    if let Some(bias) = down_exps_b {
        let residual = match residual {
            Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
            None => None,
        };
        rec.moe_accumulate_bias(
            ybuf.get(pool),
            wts.get(pool),
            DownBias {
                bias,
                ids: ids.get(pool),
            },
            residual,
            dstb,
            ne,
            n_used,
            rows,
        );
    } else {
        match (down_scale, residual) {
            (Some(ds), Some((res, dst_is_a))) => rec.moe_accumulate_scaled_res(
                ybuf.get(pool),
                wts.get(pool),
                ids.get(pool),
                r(ds)?,
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                dst_is_a,
            ),
            (Some(ds), None) => rec.moe_accumulate_scaled(
                ybuf.get(pool),
                wts.get(pool),
                ids.get(pool),
                r(ds)?,
                dstb,
                ne,
                n_used,
                rows,
            ),
            (None, Some((res, dst_is_a))) => rec.moe_accumulate_res(
                ybuf.get(pool),
                wts.get(pool),
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
                dst_is_a,
            ),
            (None, None) => rec.moe_accumulate(
                ybuf.get(pool),
                wts.get(pool),
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
            ),
        }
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
    for (qa, da, sa) in [gu_q8, down_q8].into_iter().flatten() {
        qa.into_transient(transient);
        da.into_transient(transient);
        sa.into_transient(transient);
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
    gu_q8: Option<&'s (SmB, SmB, SmB)>,
    down_q8: Option<&'s (SmB, SmB, SmB)>,
    fuse_act_q8: bool,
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
        in_scale,
        ungated,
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
        gate_exps_b,
        up_exps_b,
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
        gu_q8,
        down_q8,
        fuse_act_q8,
    } = pass;
    let n_act = n_slots * nff;
    let down_q8 = if fuse_act_q8 {
        down_q8.map(|(qa, da, sa)| (qa.get(pool), da.get(pool), sa.get(pool)))
    } else {
        None
    };
    // `Activation::SwigluOai`, over either gate/up layout: a row is a (token, slot) pair, so its
    // expert is the router's id of that pair.
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: Some(ids.get(pool)),
            },
            abuf.get(pool),
            down_q8.map(|(qa, dact, sact)| Q8Out { qa, dact, sact }),
            n_slots,
            nff,
        )
    };
    if ungated {
        // Ungated per-role expert GEMV: ONE `up_exps` projection followed by unary activation.
        let ubuf = ubuf
            .as_ref()
            .expect("ungated small-m pooled the up buffer above");
        if let Some((qa, qda, qsa)) = gu_q8
            && small_m_int8_dtype_ok(udt)
        {
            rec.linear_mmv_id_multi(
                udt,
                r(up_exps)?,
                qa.get(pool),
                qda.get(pool),
                qsa.get(pool),
                ids.get(pool),
                n_used,
                stride,
                false,
                ubuf.get(pool),
                ne,
                nff,
                rows,
            );
        } else {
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
        }
        if let Some(ins) = in_scale {
            rec.moe_id_scale(ubuf.get(pool), r(ins)?, ids.get(pool), n_slots, nff);
        }
        if weight_before {
            rec.moe_weight_scale(ubuf.get(pool), wts.get(pool), n_slots, nff);
        }
        match (act, down_q8) {
            (Activation::ReluSquared, Some((dqa, dda, dsa))) => {
                rec.relu_squared_q8(ubuf.get(pool), abuf.get(pool), dqa, dda, dsa, n_act)
            }
            (Activation::ReluSquared, None) => {
                rec.relu_squared(ubuf.get(pool), abuf.get(pool), n_act as u32)
            }
            (Activation::Silu, None) => rec.silu(ubuf.get(pool), abuf.get(pool), n_act as u32),
            (Activation::Gelu, Some((dqa, dda, dsa))) => {
                rec.gelu_q8(ubuf.get(pool), abuf.get(pool), dqa, dda, dsa, n_act)
            }
            (Activation::Gelu, None) => rec.gelu(ubuf.get(pool), abuf.get(pool), n_act as u32),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => {
                rec.gelu_erf_q8(ubuf.get(pool), abuf.get(pool), dqa, dda, dsa, n_act)
            }
            (Activation::GeluErf, None) => {
                rec.gelu_erf(ubuf.get(pool), abuf.get(pool), n_act as u32)
            }
            (act, _) => {
                return Err(be(format!(
                    "vulkan adapter: ungated small-m MoeFfn does not implement {act:?}"
                )));
            }
        }
    } else if let Some(gubuf) = &gubuf {
        // Fused per-role expert GEMV: ONE dispatch over all rows' [ne, 2*nff] expert slices.
        if let Some((qa, qda, qsa)) = gu_q8
            && small_m_int8_dtype_ok(gdt)
        {
            rec.linear_mmv_id_multi(
                gdt,
                r(gate_exps)?,
                qa.get(pool),
                qda.get(pool),
                qsa.get(pool),
                ids.get(pool),
                n_used,
                stride,
                false,
                gubuf.get(pool),
                ne,
                2 * nff,
                rows,
            );
        } else {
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
        }
        if let Some(ins) = in_scale {
            rec.moe_id_scale(gubuf.get(pool), r(ins)?, ids.get(pool), n_slots, 2 * nff);
        }
        // llama4 weight-before-FFN: fold the fused gate|up GEMV output's per-slot routing
        // weight (`wts`, one weight per (token,slot) = one row of `gubuf`) into the SiLU
        // activation dispatch itself (`silu_mul*_weight_before`); a non-Silu weight_before keeps
        // the standalone `moe_weight_scale` pre-pass (see its doc). `moe_accumulate` in
        // `small_m_ffn` is told `prescaled` so it doesn't apply the weight a second time.
        if weight_before && act != Activation::Silu {
            rec.moe_weight_scale(gubuf.get(pool), wts.get(pool), n_slots, 2 * nff);
        }
        match (act, down_q8) {
            (Activation::Silu, Some((dqa, dda, dsa))) => {
                if weight_before {
                    rec.silu_mul_fused_q8_weight_before(
                        gubuf.get(pool),
                        wts.get(pool),
                        abuf.get(pool),
                        dqa,
                        dda,
                        dsa,
                        n_slots,
                        nff,
                        swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                    )
                } else {
                    rec.silu_mul_fused_q8(
                        gubuf.get(pool),
                        abuf.get(pool),
                        dqa,
                        dda,
                        dsa,
                        n_slots,
                        nff,
                        swiglu_clamp,
                    )
                }
            }
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_fused_q8(
                gubuf.get(pool),
                abuf.get(pool),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Silu, None) => {
                if weight_before {
                    rec.silu_mul_fused_weight_before(
                        gubuf.get(pool),
                        wts.get(pool),
                        abuf.get(pool),
                        n_slots,
                        nff,
                        swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                    )
                } else {
                    rec.silu_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff, swiglu_clamp)
                }
            }
            (Activation::Gelu, None) => rec.gelu_mul_fused(
                gubuf.get(pool),
                abuf.get(pool),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Sigmoid, _) => {
                return Err(be(
                    "vulkan adapter: fused_gate_up MoeFfn Sigmoid unsupported",
                ));
            }
            (Activation::SwigluOai, _) => swiglu_oai(GateUp::Fused(gubuf.get(pool)))?,
            (Activation::ReluSquared, _) => {
                rec.relu2_mul_fused(gubuf.get(pool), abuf.get(pool), n_slots, nff)
            }
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec
                .situ_mul_fused_q8(
                    gubuf.get(pool),
                    abuf.get(pool),
                    dqa,
                    dda,
                    dsa,
                    n_slots,
                    nff,
                    beta,
                    linear_beta,
                ),
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul_fused(
                gubuf.get(pool),
                abuf.get(pool),
                n_slots,
                nff,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_fused_q8(
                gubuf.get(pool),
                abuf.get(pool),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_fused(
                gubuf.get(pool),
                abuf.get(pool),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        }
    } else {
        // Split per-role expert GEMVs: gate/up read the shared row; down reads each slot's act.
        let (gbuf, ubuf) = gbuf
            .as_ref()
            .zip(ubuf.as_ref())
            .expect("a split gate/up pooled both outputs above");
        if let Some((qa, qda, qsa)) = gu_q8
            && small_m_int8_dtype_ok(gdt)
        {
            rec.linear_mmv_id_multi(
                gdt,
                r(gate_exps)?,
                qa.get(pool),
                qda.get(pool),
                qsa.get(pool),
                ids.get(pool),
                n_used,
                stride,
                false,
                gbuf.get(pool),
                ne,
                nff,
                rows,
            );
        } else {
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
        }
        if let Some((qa, qda, qsa)) = gu_q8
            && small_m_int8_dtype_ok(udt)
        {
            rec.linear_mmv_id_multi(
                udt,
                r(up_exps)?,
                qa.get(pool),
                qda.get(pool),
                qsa.get(pool),
                ids.get(pool),
                n_used,
                stride,
                false,
                ubuf.get(pool),
                ne,
                nff,
                rows,
            );
        } else {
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
        }
        if let Some(ins) = in_scale {
            let insb = r(ins)?;
            rec.moe_id_scale(gbuf.get(pool), insb, ids.get(pool), n_slots, nff);
            rec.moe_id_scale(ubuf.get(pool), insb, ids.get(pool), n_slots, nff);
        }
        // The SiLU weight_before path folds the per-slot routing weight into the activation
        // dispatch; a non-Silu weight_before keeps the standalone pre-pass.
        if weight_before && act != Activation::Silu {
            rec.moe_weight_scale(gbuf.get(pool), wts.get(pool), n_slots, nff);
            rec.moe_weight_scale(ubuf.get(pool), wts.get(pool), n_slots, nff);
        }
        match (act, down_q8) {
            (Activation::Silu, Some((dqa, dda, dsa))) => {
                if weight_before {
                    rec.silu_mul_q8_weight_before(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        wts.get(pool),
                        abuf.get(pool),
                        dqa,
                        dda,
                        dsa,
                        n_act,
                        nff,
                        swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                    )
                } else {
                    rec.silu_mul_q8(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        abuf.get(pool),
                        dqa,
                        dda,
                        dsa,
                        n_act,
                        swiglu_clamp,
                    )
                }
            }
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_q8(
                gbuf.get(pool),
                ubuf.get(pool),
                0,
                0,
                nff,
                0,
                nff,
                0,
                abuf.get(pool),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::Silu, None) => {
                if weight_before {
                    rec.silu_mul_weight_before(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        wts.get(pool),
                        abuf.get(pool),
                        n_act,
                        nff,
                        swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                    )
                } else {
                    rec.silu_mul(
                        gbuf.get(pool),
                        ubuf.get(pool),
                        abuf.get(pool),
                        n_act,
                        swiglu_clamp,
                    )
                }
            }
            (Activation::Sigmoid, None) => rec.mul_sigmoid(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                n_act,
                0,
                0,
                0,
            ),
            (Activation::Gelu, None) => rec.gelu_mul_off(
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
            (Activation::Sigmoid, Some(_)) => {
                unreachable!("fuses_act_q8 excludes Sigmoid")
            }
            (Activation::SwigluOai, _) => {
                swiglu_oai(GateUp::Split(gbuf.get(pool), ubuf.get(pool)))?
            }
            (Activation::ReluSquared, _) => {
                rec.relu2_mul(gbuf.get(pool), ubuf.get(pool), abuf.get(pool), n_act)
            }
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec.situ_mul_q8(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                dqa,
                dda,
                dsa,
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul(
                gbuf.get(pool),
                ubuf.get(pool),
                abuf.get(pool),
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_q8(
                gbuf.get(pool),
                ubuf.get(pool),
                0,
                0,
                0,
                0,
                0,
                0,
                abuf.get(pool),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_off(
                gbuf.get(pool),
                ubuf.get(pool),
                0,
                0,
                0,
                0,
                0,
                0,
                abuf.get(pool),
                n_act,
            ),
        }
    }
    Ok(())
}
