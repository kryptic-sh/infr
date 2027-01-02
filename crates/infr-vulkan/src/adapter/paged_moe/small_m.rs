//! The small-m paged arm: expert id-GEMVs over the pager arena.

use super::*;
use crate::recorder::{ActBias, DownBias, GateUp, Q8Out};

/// The id-GEMV arm of [`execute_paged_moe`]: the expert GEMVs over the pager arena, activation,
/// down-projection and weighted accumulate.
pub(super) fn paged_small_m_ffn(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    pool: &mut ScratchPool,
    rec: &Recorder<'_>,
    spec: Option<(SpecTarget<'_>, SpecHit)>,
) -> Result<()> {
    let &PagedFfn {
        be_,
        scratch,
        bindings,
        x,
        dst,
        in_scale,
        down_scale,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        fused_gate_up,
        ungated,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_used,
        nff,
        gu_width,
        rows,
        n_slots,
        ids_key,
        wts,
        residual,
        ..
    } = cx;
    let r = |id: TensorId| resolve(scratch, bindings, None, id);
    let gbuf = pooled(pool, be_, "moe_paged_g", n_slots * gu_width * 4)?;
    let ubuf = if fused_gate_up || ungated {
        None
    } else {
        Some(pooled(pool, be_, "moe_paged_u", n_slots * nff * 4)?)
    };
    let abuf = pooled(pool, be_, "moe_paged_a", n_slots * nff * 4)?;
    let ybuf = pooled(pool, be_, "moe_paged_y", n_slots * ne * 4)?;
    let (gu_int8, down_int8) = lower::moe::small_m_int8_roles(
        rows,
        be_.caps(),
        be_.tuning(),
        fused_gate_up || ungated,
        gdt,
        udt,
        ddt,
    );
    let gu_q8 = if gu_int8 {
        Some((
            pooled(pool, be_, "moe_paged_qa", rows * ne)?,
            pooled(pool, be_, "moe_paged_qda", rows * (ne / 32) * 2)?,
            pooled(pool, be_, "moe_paged_qsa", rows * (ne / 32) * 2)?,
        ))
    } else {
        None
    };
    let down_q8 = if down_int8 {
        Some((
            pooled(pool, be_, "moe_paged_dqa", n_slots * nff)?,
            pooled(pool, be_, "moe_paged_dda", n_slots * (nff / 32) * 2)?,
            pooled(pool, be_, "moe_paged_dsa", n_slots * (nff / 32) * 2)?,
        ))
    } else {
        None
    };
    let fuse_act_q8 =
        down_q8.is_some() && lower::moe::fuses_act_q8(act, ungated, false, n_slots, nff);
    let n_act = n_slots * nff;
    let xb = r(x)?;
    if let Some((qa, qda, qsa)) = &gu_q8 {
        rec.quant_q8(
            xb,
            pool[qa].as_ref(),
            pool[qda].as_ref(),
            pool[qsa].as_ref(),
            rows,
            ne,
        );
    }
    let indirect = |dispatch: u32| spec.map(|(t, _)| (t.args, spec_args_off(t.slot, dispatch)));
    match placement {
        ExpertPlacement::WholeLayer(bank) => {
            if let Some((qa, qda, qsa)) = &gu_q8
                && lower::moe::small_m_int8_dtype_ok(gdt)
            {
                rec.linear_mmv_id_multi_at(
                    gdt,
                    bank.gate.addr,
                    bank.gate.stride_bytes,
                    pool[qa].as_ref(),
                    pool[qda].as_ref(),
                    pool[qsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                );
            } else {
                rec.linear_native_id_multi_at(
                    gdt,
                    bank.gate.addr,
                    bank.gate.stride_bytes,
                    pool[&ids_key].as_ref(),
                    n_used,
                    xb,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                );
            }
            if let Some(ubuf) = &ubuf {
                let up = bank.up.ok_or_else(|| {
                    be("vulkan adapter: split paged MoeFfn has no whole-layer up role")
                })?;
                if let Some((qa, qda, qsa)) = &gu_q8
                    && lower::moe::small_m_int8_dtype_ok(udt)
                {
                    rec.linear_mmv_id_multi_at(
                        udt,
                        up.addr,
                        up.stride_bytes,
                        pool[qa].as_ref(),
                        pool[qda].as_ref(),
                        pool[qsa].as_ref(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                    );
                } else {
                    rec.linear_native_id_multi_at(
                        udt,
                        up.addr,
                        up.stride_bytes,
                        pool[&ids_key].as_ref(),
                        n_used,
                        xb,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                    );
                }
            }
        }
        ExpertPlacement::Luts(at) => {
            let guard = be_.moe_pager().lock().expect("moe pager poisoned");
            let sess = guard.as_ref().expect("paged execution requires a session");
            if let Some((qa, qda, qsa)) = &gu_q8
                && lower::moe::small_m_int8_dtype_ok(gdt)
            {
                mmv_idm_multi_paged(
                    rec,
                    gdt,
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    pool[qa].as_ref(),
                    pool[qda].as_ref(),
                    pool[qsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.gate_w as usize,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                    indirect(0),
                );
            } else {
                idm_multi_paged(
                    rec,
                    gdt,
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.gate_w as usize,
                    xb,
                    false,
                    pool[&gbuf].as_ref(),
                    ne,
                    gu_width,
                    rows,
                    indirect(0),
                );
            }
            if let Some(ubuf) = &ubuf {
                if let Some((qa, qda, qsa)) = &gu_q8
                    && lower::moe::small_m_int8_dtype_ok(udt)
                {
                    mmv_idm_multi_paged(
                        rec,
                        udt,
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        pool[qa].as_ref(),
                        pool[qda].as_ref(),
                        pool[qsa].as_ref(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        at.up_w as usize,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                        indirect(1),
                    );
                } else {
                    idm_multi_paged(
                        rec,
                        udt,
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        pool[&ids_key].as_ref(),
                        n_used,
                        at.up_w as usize,
                        xb,
                        false,
                        pool[ubuf].as_ref(),
                        ne,
                        nff,
                        rows,
                        indirect(1),
                    );
                }
            }
        }
    }
    if let Some(ins) = in_scale {
        let insb = r(ins)?;
        rec.moe_id_scale(
            pool[&gbuf].as_ref(),
            insb,
            pool[&ids_key].as_ref(),
            n_slots,
            gu_width,
        );
        if let Some(ubuf) = &ubuf {
            rec.moe_id_scale(
                pool[ubuf].as_ref(),
                insb,
                pool[&ids_key].as_ref(),
                n_slots,
                nff,
            );
        }
    }
    if weight_before && act != Activation::Silu {
        rec.moe_weight_scale(pool[&gbuf].as_ref(), pool[&wts].as_ref(), n_slots, gu_width);
        if let Some(ubuf) = &ubuf {
            rec.moe_weight_scale(pool[ubuf].as_ref(), pool[&wts].as_ref(), n_slots, nff);
        }
    }
    let down_q8_bufs = if fuse_act_q8 {
        down_q8
            .as_ref()
            .map(|(qa, da, sa)| (pool[qa].as_ref(), pool[da].as_ref(), pool[sa].as_ref()))
    } else {
        None
    };
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: Some(pool[&ids_key].as_ref()),
            },
            pool[&abuf].as_ref(),
            down_q8_bufs.map(|(qa, dact, sact)| Q8Out { qa, dact, sact }),
            n_slots,
            nff,
        )
    };
    match &ubuf {
        Some(ubuf) => match (act, down_q8_bufs) {
            (Activation::SwigluOai, _) => {
                swiglu_oai(GateUp::Split(pool[&gbuf].as_ref(), pool[ubuf].as_ref()))?
            }
            (Activation::Silu, Some((dqa, dda, dsa))) if weight_before => rec
                .silu_mul_q8_weight_before(
                    pool[&gbuf].as_ref(),
                    pool[ubuf].as_ref(),
                    pool[&wts].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_act,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
            (Activation::Silu, Some((dqa, dda, dsa))) => rec.silu_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
                swiglu_clamp,
            ),
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                nff,
                0,
                nff,
                0,
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec.situ_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::Silu, None) if weight_before => rec.silu_mul_weight_before(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&wts].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Silu, None) => rec.silu_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                swiglu_clamp,
            ),
            (Activation::Sigmoid, _) => rec.mul_sigmoid(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                0,
                0,
                0,
            ),
            (Activation::Gelu, None) => rec.gelu_mul_off(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                nff,
                0,
                nff,
                0,
                pool[&abuf].as_ref(),
                n_act,
            ),
            (Activation::ReluSquared, _) => rec.relu2_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
            ),
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                pool[&abuf].as_ref(),
                n_act,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_q8(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                0,
                0,
                0,
                0,
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_off(
                pool[&gbuf].as_ref(),
                pool[ubuf].as_ref(),
                0,
                0,
                0,
                0,
                0,
                0,
                pool[&abuf].as_ref(),
                n_act,
            ),
        },
        None if ungated => match (act, down_q8_bufs) {
            (Activation::ReluSquared, Some((dqa, dda, dsa))) => rec.relu_squared_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::ReluSquared, None) => {
                rec.relu_squared(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::Silu, None) => {
                rec.silu(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::Gelu, None) => {
                rec.gelu(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_act,
            ),
            (Activation::GeluErf, None) => {
                rec.gelu_erf(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_act as u32)
            }
            _ => {
                return Err(be(format!(
                    "vulkan adapter: ungated paged MoeFfn does not implement {act:?}"
                )));
            }
        },
        // Fused: `gbuf` is [n_slots, 2*nff] gate|up rows; the fused activation kernels split it
        // (gate half first, up half second per row — `Op::GatedActFused`'s convention), exactly
        // like the resident small-m fused arm.
        None => match (act, down_q8_bufs) {
            (Activation::SwigluOai, _) => swiglu_oai(GateUp::Fused(pool[&gbuf].as_ref()))?,
            (Activation::Silu, Some((dqa, dda, dsa))) if weight_before => rec
                .silu_mul_fused_q8_weight_before(
                    pool[&gbuf].as_ref(),
                    pool[&wts].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_slots,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
            (Activation::Silu, Some((dqa, dda, dsa))) => rec.silu_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp,
            ),
            (Activation::Gelu, Some((dqa, dda, dsa))) => rec.gelu_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Situ { beta, linear_beta }, Some((dqa, dda, dsa))) => rec
                .situ_mul_fused_q8(
                    pool[&gbuf].as_ref(),
                    pool[&abuf].as_ref(),
                    dqa,
                    dda,
                    dsa,
                    n_slots,
                    nff,
                    beta,
                    linear_beta,
                ),
            (Activation::Silu, None) if weight_before => rec.silu_mul_fused_weight_before(
                pool[&gbuf].as_ref(),
                pool[&wts].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Silu, None) => rec.silu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp,
            ),
            (Activation::Gelu, None) => rec.gelu_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::Sigmoid, _) => {
                return Err(be(
                    "vulkan adapter: fused_gate_up paged MoeFfn Sigmoid unsupported",
                ));
            }
            (Activation::ReluSquared, _) => {
                rec.relu2_mul_fused(pool[&gbuf].as_ref(), pool[&abuf].as_ref(), n_slots, nff)
            }
            (Activation::Situ { beta, linear_beta }, None) => rec.situ_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                beta,
                linear_beta,
            ),
            (Activation::GeluErf, Some((dqa, dda, dsa))) => rec.gelu_erf_mul_fused_q8(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                dqa,
                dda,
                dsa,
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            (Activation::GeluErf, None) => rec.gelu_erf_mul_fused(
                pool[&gbuf].as_ref(),
                pool[&abuf].as_ref(),
                n_slots,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        },
    }
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa)) = &down_q8 {
        if !fuse_act_q8 {
            rec.quant_q8(
                pool[&abuf].as_ref(),
                pool[dqa].as_ref(),
                pool[dda].as_ref(),
                pool[dsa].as_ref(),
                n_slots,
                nff,
            );
        }
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.linear_mmv_id_multi_at(
                    ddt,
                    bank.down.addr,
                    bank.down.stride_bytes,
                    pool[dqa].as_ref(),
                    pool[dda].as_ref(),
                    pool[dsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                mmv_idm_multi_paged(
                    rec,
                    ddt,
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    pool[dqa].as_ref(),
                    pool[dda].as_ref(),
                    pool[dsa].as_ref(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.down_w as usize,
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                    indirect(2),
                );
            }
        }
    } else {
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.linear_native_id_multi_at(
                    ddt,
                    bank.down.addr,
                    bank.down.stride_bytes,
                    pool[&ids_key].as_ref(),
                    n_used,
                    pool[&abuf].as_ref(),
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                idm_multi_paged(
                    rec,
                    ddt,
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    pool[&ids_key].as_ref(),
                    n_used,
                    at.down_w as usize,
                    pool[&abuf].as_ref(),
                    true,
                    pool[&ybuf].as_ref(),
                    nff,
                    ne,
                    rows,
                    indirect(2),
                );
            }
        }
    }
    let dstb = r(dst)?;
    if let Some(bias) = down_exps_b {
        let residual = match residual {
            Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
            None => None,
        };
        rec.moe_accumulate_bias(
            pool[&ybuf].as_ref(),
            pool[&wts].as_ref(),
            DownBias {
                bias,
                ids: pool[&ids_key].as_ref(),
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
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                // `down_scale[expert_id]` indexes by the LOCAL id (the layer's own [n_expert] scale
                // array) — the same local-ids buffer the windowed GEMVs read.
                pool[&ids_key].as_ref(),
                r(ds)?,
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                dst_is_a,
            ),
            (Some(ds), None) => rec.moe_accumulate_scaled(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                // `down_scale[expert_id]` indexes by the LOCAL id (the layer's own [n_expert] scale
                // array) — the same local-ids buffer the windowed GEMVs read.
                pool[&ids_key].as_ref(),
                r(ds)?,
                dstb,
                ne,
                n_used,
                rows,
            ),
            (None, Some((res, dst_is_a))) => rec.moe_accumulate_res(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                r(res)?,
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
                dst_is_a,
            ),
            (None, None) => rec.moe_accumulate(
                pool[&ybuf].as_ref(),
                pool[&wts].as_ref(),
                dstb,
                ne,
                n_used,
                rows,
                weight_before,
            ),
        }
    }
    Ok(()) // recorded inline — the ambient segment stays open
}

/// Record one paged int8 `dp4a` id-GEMV through the direct recorder method or, for a speculative
/// handoff layer, through the indirect twin reading the hit-check's args window.
#[expect(
    clippy::too_many_arguments,
    reason = "forwards the paged int8 id-GEMV operands unchanged to one of its two recorder forms"
)]
fn mmv_idm_multi_paged(
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    arena_addr: u64,
    slot_bytes: u32,
    lut: &dyn Buffer,
    qa: &dyn Buffer,
    dact: &dyn Buffer,
    sact: &dyn Buffer,
    ids: &dyn Buffer,
    n_used: usize,
    lut_base: usize,
    x_per_slot: bool,
    y: &dyn Buffer,
    in_f: usize,
    out_f: usize,
    rows: usize,
    indirect: Option<(&dyn Buffer, u64)>,
) {
    match indirect {
        Some((args, args_off)) => {
            // SAFETY: the layer's `moe_paged_hit` was recorded earlier in this same recording and
            // wrote this layer slot's args triple (at the offset `spec_args_off` produced from
            // the same slot/dispatch indices) with grid dimensions derived from this call's shape;
            // the args buffer lives through the attempt's submissions.
            unsafe {
                rec.linear_mmv_id_multi_paged_indirect(
                    dtype, arena_addr, slot_bytes, lut, qa, dact, sact, ids, n_used, lut_base,
                    x_per_slot, y, in_f, out_f, rows, args, args_off,
                )
            }
        }
        None => rec.linear_mmv_id_multi_paged(
            dtype, arena_addr, slot_bytes, lut, qa, dact, sact, ids, n_used, lut_base, x_per_slot,
            y, in_f, out_f, rows,
        ),
    }
}

/// Record one paged id-GEMV through the direct recorder method or, for a speculative handoff
/// layer, through the indirect twin reading the hit-check's args window (`indirect` is the args
/// buffer and byte offset when the layer's ids are hit-check gated; `None` on the ordinary path).
#[expect(
    clippy::too_many_arguments,
    reason = "forwards the paged id-GEMV operands unchanged to one of its two recorder forms"
)]
fn idm_multi_paged(
    rec: &Recorder<'_>,
    dtype: infr_core::DType,
    arena_addr: u64,
    slot_bytes: u32,
    lut: &dyn Buffer,
    ids: &dyn Buffer,
    n_used: usize,
    lut_base: usize,
    x: &dyn Buffer,
    x_per_slot: bool,
    y: &dyn Buffer,
    in_f: usize,
    out_f: usize,
    rows: usize,
    indirect: Option<(&dyn Buffer, u64)>,
) {
    match indirect {
        Some((args, args_off)) => {
            // SAFETY: the layer's `moe_paged_hit` was recorded earlier in this same recording and
            // wrote this layer slot's args triple (at the offset `spec_args_off` produced from
            // the same slot/dispatch indices) with grid dimensions derived from this call's shape;
            // the args buffer lives through the attempt's submissions.
            unsafe {
                rec.linear_native_id_multi_paged_indirect(
                    dtype, arena_addr, slot_bytes, lut, ids, n_used, lut_base, x, x_per_slot, y,
                    in_f, out_f, rows, args, args_off,
                )
            }
        }
        None => rec.linear_native_id_multi_paged(
            dtype, arena_addr, slot_bytes, lut, ids, n_used, lut_base, x, x_per_slot, y, in_f,
            out_f, rows,
        ),
    }
}
