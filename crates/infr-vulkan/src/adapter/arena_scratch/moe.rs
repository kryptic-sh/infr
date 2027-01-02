//! The scratch of one routed-expert FFN, paged or resident.

use super::*;

#[expect(
    clippy::too_many_arguments,
    reason = "scratch builder, environment, graph, fusion map, op identity, paging/residency predicates and prior memo state"
)]
pub(super) fn collect_moe_ffn(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    op: &Op,
    memo_prev: Option<ActiveMemo>,
    is_paged_moe: &impl Fn(TensorId) -> bool,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) {
    let Op::MoeFfn {
        x,
        dst,
        gate_exps,
        up_exps,
        down_exps,
        fused_gate_up,
        ungated,
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        act,
        ep_band,
        in_scale,
        gate_exps_b,
        up_exps_b,
        ..
    } = op
    else {
        return;
    };
    let (ne, n_expert, n_used, nff) = (
        *ne as usize,
        *n_expert as usize,
        *n_used as usize,
        *n_ff_exp as usize,
    );
    let n_expert_local = ep_band.map_or(n_expert, |(_, nl)| nl as usize);
    let rows = graph.desc(*x).numel() / ne.max(1);
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let primary_gate_exps = if *ungated { *up_exps } else { *gate_exps };
    let (gdt, udt, ddt) = (
        graph.desc(primary_gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    let n_slots = rows * n_used;
    let single_gu = *fused_gate_up || *ungated;

    if is_paged_moe(primary_gate_exps) {
        // Note: `"moe_paged_ids"` is host-visible `BufferUsage::Staging` and intentionally
        // stays in `ScratchPool::fallback` (never placed in the device-local arena).
        b.add_op_local(op_idx, "moe_paged_logits", rows * n_expert * 4);
        b.add_op_local(op_idx, "moe_paged_wts", n_slots * 4);
        let float_batched = super::lower::moe::batched_kq_fma_ok(
            env.tuning,
            env.max_shared,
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
        );
        let act_ok = super::lower::moe::batched_act_ok(*act, *fused_gate_up, *ungated);
        let int8_batched = !float_batched
            && rows > env.tuning.moe_small_m
            && env.tuning.int8_dot_active(env.caps)
            && env.tuning.moe_int8_experts
            && act_ok
            && infr_core::tensor::moe_paged_mmq_ok(gdt)
            && infr_core::tensor::moe_paged_mmq_ok(udt)
            && infr_core::tensor::moe_paged_mmq_ok(ddt)
            && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne);
        if float_batched || int8_batched {
            let n_pairs = n_slots;
            let npad = n_pairs.div_ceil(64) * 64 + 64;
            b.add_op_local(op_idx, "moe_pgb_counts", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_offsets", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_fill", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_brows", n_pairs * 4);
            b.add_op_local(op_idx, "moe_pgb_bwts", n_pairs * 4);
            b.add_op_local(op_idx, "moe_pgb_ipos", n_pairs * 4);
            if in_scale.is_some() || gate_exps_b.is_some() || up_exps_b.is_some() {
                b.add_op_local(op_idx, "moe_pgb_bids", n_pairs * 4);
            }
            if float_batched {
                b.add_op_local(op_idx, "moe_pgb_xa", n_pairs * ne * 4);
            } else {
                b.add_op_local(op_idx, "moe_pgb_qa", npad * ne);
                b.add_op_local(op_idx, "moe_pgb_qda", npad * (ne / 32) * 2);
                b.add_op_local(op_idx, "moe_pgb_qsa", npad * (ne / 32) * 2);
                b.add_op_local(op_idx, "moe_pgb_qa_row", rows * ne);
                b.add_op_local(op_idx, "moe_pgb_qda_row", rows * (ne / 32) * 2);
                b.add_op_local(op_idx, "moe_pgb_qsa_row", rows * (ne / 32) * 2);
            }
            b.add_op_local(op_idx, "moe_pgb_ge", npad * gu_width * 4);
            if !single_gu {
                b.add_op_local(op_idx, "moe_pgb_ue", npad * nff * 4);
            }
            b.add_op_local(op_idx, "moe_pgb_ae", npad * nff * 4);
            if !float_batched {
                b.add_op_local(op_idx, "moe_pgb_dqa", npad * nff);
                b.add_op_local(op_idx, "moe_pgb_dda", npad * (nff / 32) * 2);
                b.add_op_local(op_idx, "moe_pgb_dsa", npad * (nff / 32) * 2);
            }
            b.add_op_local(op_idx, "moe_pgb_ye", npad * ne * 4);
        } else {
            b.add_op_local(op_idx, "moe_paged_g", n_slots * gu_width * 4);
            if !single_gu {
                b.add_op_local(op_idx, "moe_paged_u", n_slots * nff * 4);
            }
            b.add_op_local(op_idx, "moe_paged_a", n_slots * nff * 4);
            b.add_op_local(op_idx, "moe_paged_y", n_slots * ne * 4);
            let (gu_int8, down_int8) = super::lower::moe::small_m_int8_roles(
                rows, env.caps, env.tuning, single_gu, gdt, udt, ddt,
            );
            if gu_int8 {
                b.add_op_local(op_idx, "moe_paged_qa", rows * ne);
                b.add_op_local(op_idx, "moe_paged_qda", rows * (ne / 32) * 2);
                b.add_op_local(op_idx, "moe_paged_qsa", rows * (ne / 32) * 2);
            }
            if down_int8 {
                b.add_op_local(op_idx, "moe_paged_dqa", n_slots * nff);
                b.add_op_local(op_idx, "moe_paged_dda", n_slots * (nff / 32) * 2);
                b.add_op_local(op_idx, "moe_paged_dsa", n_slots * (nff / 32) * 2);
            }
        }
        return;
    }

    // Resident `Op::MoeFfn`: batched (fp32 or int8) vs small_m.
    let float_batched = super::lower::moe::batched_kq_fma_ok(
        env.tuning,
        env.max_shared,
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
    );
    let int8_batched = !float_batched
        && rows > env.tuning.moe_small_m
        && env.tuning.int8_dot_active(env.caps)
        && env.tuning.moe_int8_experts
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne);
    if float_batched || int8_batched {
        let n_pairs = n_slots;
        let npad = n_pairs.div_ceil(64) * 64 + 64;
        b.add_op_local(op_idx, "moe_logits", rows * n_expert * 4);
        b.add_op_local(op_idx, "moe_ids", n_pairs * 4);
        b.add_op_local(op_idx, "moe_wts", n_pairs * 4);
        b.add_op_local(op_idx, "moe_counts", n_expert_local * 4);
        b.add_op_local(op_idx, "moe_offsets", n_expert_local * 4);
        b.add_op_local(op_idx, "moe_fill", n_expert_local * 4);
        b.add_op_local(op_idx, "moe_bucket_rows", n_pairs * 4);
        b.add_op_local(op_idx, "moe_bucket_wts", n_pairs * 4);
        b.add_op_local(op_idx, "moe_inv_pos", n_pairs * 4);
        if in_scale.is_some() || gate_exps_b.is_some() || up_exps_b.is_some() {
            b.add_op_local(op_idx, "moe_bucket_ids", n_pairs * 4);
        }
        if float_batched {
            b.add_op_local(op_idx, "moe_xa", n_pairs * ne * 4);
        } else {
            b.add_op_local(op_idx, "moe_qa", npad * ne);
            b.add_op_local(op_idx, "moe_qda", npad * (ne / 32) * 2);
            b.add_op_local(op_idx, "moe_qsa", npad * (ne / 32) * 2);
            b.add_op_local(op_idx, "moe_qa_row", rows * ne);
            b.add_op_local(op_idx, "moe_qda_row", rows * (ne / 32) * 2);
            b.add_op_local(op_idx, "moe_qsa_row", rows * (ne / 32) * 2);
        }
        b.add_op_local(op_idx, "moe_ge", npad * gu_width * 4);
        if !single_gu {
            b.add_op_local(op_idx, "moe_ue", npad * nff * 4);
        }
        b.add_op_local(op_idx, "moe_ae", npad * nff * 4);
        if !float_batched {
            b.add_op_local(op_idx, "moe_dqa", npad * nff);
            b.add_op_local(op_idx, "moe_dda", npad * (nff / 32) * 2);
            b.add_op_local(op_idx, "moe_dsa", npad * (nff / 32) * 2);
        }
        b.add_op_local(op_idx, "moe_ye", npad * ne * 4);
        if !float_batched {
            let hi = env.tuning.quant_q8_experts_hi;
            if hi
                && crate::recorder::moe_mmq_hi_ok(gdt)
                && (single_gu || crate::recorder::moe_mmq_hi_ok(udt))
            {
                b.add_op_local(op_idx, "moe_qha", npad * (ne / 32) * 8);
                b.add_op_local(op_idx, "moe_qha_row", rows * (ne / 32) * 8);
            }
            if hi && crate::recorder::moe_mmq_hi_ok(ddt) {
                b.add_op_local(op_idx, "moe_dha", npad * (nff / 32) * 8);
            }
        }
    } else if env.vk.moe_sm_pool {
        b.add_op_local(op_idx, "moe_sm_logits", rows * n_expert * 4);
        b.add_op_local(op_idx, "moe_sm_ids", n_slots * 4);
        b.add_op_local(op_idx, "moe_sm_wts", n_slots * 4);
        if *fused_gate_up {
            b.add_op_local(op_idx, "moe_sm_gu", n_slots * 2 * nff * 4);
        } else if *ungated {
            b.add_op_local(op_idx, "moe_sm_u", n_slots * nff * 4);
        } else {
            b.add_op_local(op_idx, "moe_sm_g", n_slots * nff * 4);
            b.add_op_local(op_idx, "moe_sm_u", n_slots * nff * 4);
        }
        b.add_op_local(op_idx, "moe_sm_a", n_slots * nff * 4);
        b.add_op_local(op_idx, "moe_sm_y", n_slots * ne * 4);
        let (gu_int8, down_int8) = super::lower::moe::small_m_int8_roles(
            rows, env.caps, env.tuning, single_gu, gdt, udt, ddt,
        );
        if gu_int8 {
            let consumer = if *dst != *x {
                next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *x,
                    rows,
                    ne,
                    is_streamed_linear,
                )
                .filter(|c| c.lo_tags.is_none())
            } else {
                None
            };
            let (tags, alloc_rows, memo_tag) = match consumer {
                Some(c) => (c.tags, c.alloc_rows, c.memo_tag),
                None => (("moe_sm_qa", "moe_sm_qda", "moe_sm_qsa"), rows, "moe_sm"),
            };
            if *dst == *x {
                b.add_q8_unmemoized(op_idx, alloc_rows, ne, tags);
            } else {
                let specs = [
                    (tags.0, alloc_rows * ne),
                    (tags.1, alloc_rows * (ne / 32) * 2),
                    (tags.2, alloc_rows * (ne / 32) * 2),
                ];
                b.use_memo(op_idx, memo_prev, (*x, rows, ne, memo_tag), &specs);
            }
        }
        if down_int8 {
            b.add_op_local(op_idx, "moe_sm_dqa", n_slots * nff);
            b.add_op_local(op_idx, "moe_sm_dda", n_slots * (nff / 32) * 2);
            b.add_op_local(op_idx, "moe_sm_dsa", n_slots * (nff / 32) * 2);
        }
    }
}
