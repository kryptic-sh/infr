//! The batched paged arm: expert ids bucketed on the GPU, then the expert GEMMs.

use super::*;
use crate::recorder::{ActBias, DownBias, GateUp, Q8Out};
use infr_core::precision::Rounds;

/// Whether the batched paged expert GEMM arm serves this layer, and whether it runs on the fp32
/// tile (`Some(true)`) or the int8 mmq tile (`Some(false)`). Factored so the handoff's
/// speculative path can omit its hit-check for layers that never take the small-m id-GEMV arm.
#[expect(
    clippy::too_many_arguments,
    reason = "the layer's dtype, activation and shape facts the arm gate reads"
)]
pub(super) fn paged_batched_arm(
    be_: &VulkanBackend,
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
) -> Option<bool> {
    if lower::moe::batched_kq_fma_ok(
        be_.tuning(),
        be_.caps().max_shared_memory_bytes,
        gdt,
        udt,
        ddt,
        act,
        fused_gate_up,
        ungated,
        ne,
        nff,
        gu_width,
        rows,
    ) {
        return Some(true);
    }
    let paged_mmq_ok = infr_core::tensor::moe_paged_mmq_ok;
    let act_ok = lower::moe::batched_act_ok(act, fused_gate_up, ungated);
    let int8_ok = rows > moe_small_m_threshold(be_)
        && be_.tuning().int8_dot_active(be_.caps())
        && be_.tuning().moe_int8_experts
        && act_ok
        && paged_mmq_ok(gdt)
        && paged_mmq_ok(udt)
        && paged_mmq_ok(ddt)
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne);
    int8_ok.then_some(false)
}

/// The batched arm of [`execute_paged_moe`]: the expert ids bucketed on the GPU, then the expert
/// GEMMs (fp32 tiles when `float_tiles`, else int8 mmq) over the pager arena.
pub(super) fn paged_batched_ffn(
    cx: &PagedFfn<'_, '_>,
    placement: &ExpertPlacement,
    float_tiles: bool,
    pool: &mut ScratchPool,
    rec: &Recorder<'_>,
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
        n_expert,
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
    let n_pairs = n_slots;
    // The GEMM As stage reads up to 63 rows past a segment end — pad the packed row
    // dimension so the LAST expert's overread stays in-bounds (the resident arm's npad).
    let npad = n_pairs.div_ceil(64) * 64 + 64;
    let counts = pooled(pool, be_, "moe_pgb_counts", n_expert * 4)?;
    let offsets = pooled(pool, be_, "moe_pgb_offsets", n_expert * 4)?;
    let fill = pooled(pool, be_, "moe_pgb_fill", n_expert * 4)?;
    let bucket_rows = pooled(pool, be_, "moe_pgb_brows", n_pairs * 4)?;
    let bucket_wts = pooled(pool, be_, "moe_pgb_bwts", n_pairs * 4)?;
    let inv_pos = pooled(pool, be_, "moe_pgb_ipos", n_pairs * 4)?;
    let bucket_ids = if in_scale.is_some() || gate_exps_b.is_some() || up_exps_b.is_some() {
        Some(pooled(pool, be_, "moe_pgb_bids", n_pairs * 4)?)
    } else {
        None
    };
    let xa = if float_tiles {
        Some(pooled(pool, be_, "moe_pgb_xa", n_pairs * ne * 4)?)
    } else {
        None
    };
    let qa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qa", npad * ne)?)
    };
    let qda = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qda", npad * (ne / 32) * 2)?)
    };
    let qsa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qsa", npad * (ne / 32) * 2)?)
    };
    // The gate/up input rows quantized once each (`rows`), then gathered into the packed
    // `n_pairs` slots: the same Q8 codes a per-slot quantize would write, at `rows` rows of work
    // instead of `n_pairs`.
    let qa_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qa_row", rows * ne)?)
    };
    let qda_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qda_row", rows * (ne / 32) * 2)?)
    };
    let qsa_row = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_qsa_row", rows * (ne / 32) * 2)?)
    };
    // Fused: `ge` holds the single wide [n_pairs, 2*nff] gate|up GEMM output (the
    // resident batched fused arm's shape); `ue` is unused/unallocated.
    let ge = pooled(pool, be_, "moe_pgb_ge", npad * gu_width * 4)?;
    let ue = if fused_gate_up || ungated {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_ue", npad * nff * 4)?)
    };
    let ae = pooled(pool, be_, "moe_pgb_ae", npad * nff * 4)?;
    let dqa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dqa", npad * nff)?)
    };
    let dda = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dda", npad * (nff / 32) * 2)?)
    };
    let dsa = if float_tiles {
        None
    } else {
        Some(pooled(pool, be_, "moe_pgb_dsa", npad * (nff / 32) * 2)?)
    };
    let ye = pooled(pool, be_, "moe_pgb_ye", npad * ne * 4)?;
    // `ae` stays allocated as an unread sink: the `-DQ8` shaders unconditionally write `y[i] = v`.
    let fuse_act_q8 = !float_tiles && lower::moe::fuses_act_q8(act, ungated, false, n_pairs, nff);

    let xb = r(x)?;
    rec.zero(pool[&counts].as_ref(), n_expert);
    // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
    // clear overlaps the count/scan rather than riding the 1-lane serial scan.
    rec.zero(pool[&fill].as_ref(), n_expert);
    rec.moe_bucket_count(pool[&ids_key].as_ref(), pool[&counts].as_ref(), n_pairs);
    rec.moe_bucket_scan(pool[&counts].as_ref(), pool[&offsets].as_ref(), n_expert);
    let dsb: Option<&dyn Buffer> = match down_scale {
        Some(ds) => Some(r(ds)?),
        None => None,
    };
    match &bucket_ids {
        Some(bids) => rec.moe_bucket_scatter_ids(
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            pool[&offsets].as_ref(),
            pool[&fill].as_ref(),
            pool[&bucket_rows].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            pool[bids].as_ref(),
            dsb,
            n_pairs,
            n_used,
        ),
        None => rec.moe_bucket_scatter(
            pool[&ids_key].as_ref(),
            pool[&wts].as_ref(),
            pool[&offsets].as_ref(),
            pool[&fill].as_ref(),
            pool[&bucket_rows].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            dsb,
            n_pairs,
            n_used,
        ),
    }
    if let Some(xa) = xa {
        kq_fma::record_gate_up(
            cx,
            placement,
            pool,
            rec,
            xb,
            &bucket_rows,
            &xa,
            &counts,
            &offsets,
            &ge,
            ue.as_ref(),
            n_pairs,
        )?;
    } else {
        let (qa, qda, qsa) = (
            qa.expect("int8 paged batched qa"),
            qda.expect("int8 paged batched qda"),
            qsa.expect("int8 paged batched qsa"),
        );
        let (qa_row, qda_row, qsa_row) = (
            qa_row.expect("int8 paged batched qa_row"),
            qda_row.expect("int8 paged batched qda_row"),
            qsa_row.expect("int8 paged batched qsa_row"),
        );
        // Quantize every input row ONCE (`rows`, not the `n_pairs` slot rows), then gather the
        // codes and scales into the packed layout by `bucket_rows`: a row's Q8 codes do not depend
        // on which expert reads it, so each packed row gets the bits the per-slot
        // `quant_q8_gather` wrote, at a fraction of the rows (the resident batched arm's hoist).
        rec.quant_q8(
            xb,
            pool[&qa_row].as_ref(),
            pool[&qda_row].as_ref(),
            pool[&qsa_row].as_ref(),
            rows,
            ne,
        );
        let gather = lower::moe::QuantRowGather {
            rec,
            bucket_rows: pool[&bucket_rows].as_ref(),
            n_slots: n_pairs,
            n_tokens: rows,
            q: Rounds::ActInt8(crate::precision::Q8_PLAIN),
        };
        gather.copy(pool[&qa_row].as_ref(), pool[&qa].as_ref(), ne / 4);
        gather.copy(pool[&qda_row].as_ref(), pool[&qda].as_ref(), ne / 64);
        gather.copy(pool[&qsa_row].as_ref(), pool[&qsa].as_ref(), ne / 64);
        // Same `MOE_MMQ_SACT_DTYPES` split as the resident arm (gate/up can each independently be
        // any `paged_mmq_ok` member).
        let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.matmul_mmq_experts_at(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    bank.gate.addr,
                    0,
                    bank.gate.stride_bytes,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert,
                    n_used,
                );
                if let Some(ue) = &ue {
                    let up = bank.up.ok_or_else(|| {
                        be("vulkan adapter: split paged MoeFfn has no whole-layer up role")
                    })?;
                    // The up GEMM reads the same quantized activations and writes its own buffer —
                    // disjoint from the gate GEMM, no barrier needed (resident arm's pattern).
                    rec.suppress_sync(true);
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec.matmul_mmq_experts_at(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        up.addr,
                        0,
                        up.stride_bytes,
                        pool[&counts].as_ref(),
                        pool[&offsets].as_ref(),
                        pool[ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert,
                        n_used,
                    );
                    rec.suppress_sync(false);
                }
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                rec.matmul_mmq_experts_paged(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    sess.arena_addr(at.gate_id)?,
                    sess.slot_bytes(at.gate_id)? as u32,
                    sess.tape(),
                    at.gate_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ge].as_ref(),
                    rows,
                    ne,
                    gu_width,
                    n_expert,
                    n_used,
                );
                if let Some(ue) = &ue {
                    // The up GEMM reads the same quantized activations and writes its own buffer —
                    // disjoint from the gate GEMM, no barrier needed (resident arm's pattern).
                    rec.suppress_sync(true);
                    let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                    rec.matmul_mmq_experts_paged(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        sess.arena_addr(at.up_id)?,
                        sess.slot_bytes(at.up_id)? as u32,
                        sess.tape(),
                        at.up_w as usize,
                        pool[&counts].as_ref(),
                        pool[&offsets].as_ref(),
                        pool[ue].as_ref(),
                        rows,
                        ne,
                        nff,
                        n_expert,
                        n_used,
                    );
                    rec.suppress_sync(false);
                }
            }
        }
    }
    if let Some(ins) = in_scale {
        let insb = r(ins)?;
        let bids = pool[bucket_ids
            .as_ref()
            .expect("paged batched: bucket_ids allocated when in_scale is Some")]
        .as_ref();
        rec.moe_id_scale(pool[&ge].as_ref(), insb, bids, n_pairs, gu_width);
        if let Some(ue) = &ue {
            rec.moe_id_scale(pool[ue].as_ref(), insb, bids, n_pairs, nff);
        }
    }
    if weight_before && act != Activation::Silu {
        rec.moe_weight_scale(
            pool[&ge].as_ref(),
            pool[&bucket_wts].as_ref(),
            n_pairs,
            gu_width,
        );
        if let Some(ue) = &ue {
            rec.moe_weight_scale(pool[ue].as_ref(), pool[&bucket_wts].as_ref(), n_pairs, nff);
        }
    }
    let q8_down = dqa.zip(dda).zip(dsa).map(|((a, d), s)| (a, d, s));
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: bucket_ids.as_ref().map(|k| pool[k].as_ref()),
            },
            pool[&ae].as_ref(),
            if fuse_act_q8 {
                q8_down.map(|(dqa, dda, dsa)| Q8Out {
                    qa: pool[&dqa].as_ref(),
                    dact: pool[&dda].as_ref(),
                    sact: pool[&dsa].as_ref(),
                })
            } else {
                None
            },
            n_pairs,
            nff,
        )
    };
    match &ue {
        // Split: gate and up are separate [n_pairs, nff] buffers.
        Some(ue) if act == Activation::SwigluOai => {
            swiglu_oai(GateUp::Split(pool[&ge].as_ref(), pool[ue].as_ref()))?
        }
        Some(ue) if fuse_act_q8 => {
            let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
            match act {
                Activation::Silu if weight_before => rec.silu_mul_q8_weight_before(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&bucket_wts].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
                Activation::Silu => rec.silu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    swiglu_clamp,
                ),
                Activation::Gelu => rec.gelu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    0,
                    0,
                    nff,
                    0,
                    nff,
                    0,
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                ),
                Activation::Situ { beta, linear_beta } => rec.situ_mul_q8(
                    pool[&ge].as_ref(),
                    pool[ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    beta,
                    linear_beta,
                ),
                _ => unreachable!("fuses_act_q8 excludes non-SiLU/GELU/Situ activations"),
            }
        }
        Some(ue) if weight_before && act == Activation::Silu => rec.silu_mul_weight_before(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
            nff,
            swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
        ),
        Some(ue) if act == Activation::ReluSquared => rec.relu2_mul(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
        ),
        Some(ue) if matches!(act, Activation::Situ { .. }) => {
            let Activation::Situ { beta, linear_beta } = act else {
                unreachable!()
            };
            rec.situ_mul(
                pool[&ge].as_ref(),
                pool[ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
                beta,
                linear_beta,
            )
        }
        Some(ue) => rec.silu_mul(
            pool[&ge].as_ref(),
            pool[ue].as_ref(),
            pool[&ae].as_ref(),
            n_pairs * nff,
            swiglu_clamp,
        ),
        None if ungated => match act {
            Activation::ReluSquared if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.relu_squared_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::ReluSquared => rec.relu_squared(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Silu => rec.silu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::Gelu => rec.gelu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::GeluErf => rec.gelu_erf(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            _ => {
                return Err(be(format!(
                    "vulkan adapter: ungated paged batched MoeFfn does not implement {act:?}"
                )));
            }
        },
        // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second per
        // row) from the single wide GEMM above — the resident batched fused arm's shape.
        None => match act {
            Activation::Silu if weight_before && fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8_weight_before(
                    pool[&ge].as_ref(),
                    pool[&bucket_wts].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp,
                );
            }
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if weight_before => rec.silu_mul_fused_weight_before(
                pool[&ge].as_ref(),
                pool[&bucket_wts].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Silu => rec.silu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp,
            ),
            Activation::Gelu => rec.gelu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Sigmoid => unreachable!("`execute_paged_moe` sends no Sigmoid here"),
            Activation::ReluSquared => {
                rec.relu2_mul_fused(pool[&ge].as_ref(), pool[&ae].as_ref(), n_pairs, nff)
            }
            Activation::SwigluOai => swiglu_oai(GateUp::Fused(pool[&ge].as_ref()))?,
            Activation::Situ { beta, linear_beta } if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.situ_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    beta,
                    linear_beta,
                );
            }
            Activation::Situ { beta, linear_beta } => rec.situ_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                beta,
                linear_beta,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::GeluErf => rec.gelu_erf_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        },
    }
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa)) = q8_down {
        if !fuse_act_q8 {
            rec.quant_q8(
                pool[&ae].as_ref(),
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                n_pairs,
                nff,
            );
        }
        let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
        match placement {
            ExpertPlacement::WholeLayer(bank) => {
                rec.matmul_mmq_experts_at(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    bank.down.addr,
                    0,
                    bank.down.stride_bytes,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert,
                    n_used,
                );
            }
            ExpertPlacement::Luts(at) => {
                let guard = be_.moe_pager().lock().expect("moe pager poisoned");
                let sess = guard.as_ref().expect("paged execution requires a session");
                rec.matmul_mmq_experts_paged(
                    ddt,
                    "expert_down",
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    down_needs_sact.then(|| pool[&dsa].as_ref()),
                    sess.arena_addr(at.down_id)?,
                    sess.slot_bytes(at.down_id)? as u32,
                    sess.tape(),
                    at.down_w as usize,
                    pool[&counts].as_ref(),
                    pool[&offsets].as_ref(),
                    pool[&ye].as_ref(),
                    rows,
                    nff,
                    ne,
                    n_expert,
                    n_used,
                );
            }
        }
    } else {
        kq_fma::record_down(cx, placement, pool, rec, &ae, &counts, &offsets, &ye)?;
    }
    let residual_in = match residual {
        Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
        None => None,
    };
    if let Some(bias) = down_exps_b {
        rec.moe_scatter_reduce_bias(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            DownBias {
                bias,
                ids: pool[&ids_key].as_ref(),
            },
            residual_in,
            r(dst)?,
            rows,
            ne,
            n_used,
        );
        return Ok(());
    }
    match residual_in {
        Some((res, dst_is_a)) => rec.moe_scatter_reduce_res(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            res,
            r(dst)?,
            rows,
            ne,
            n_used,
            weight_before,
            dst_is_a,
        ),
        None => rec.moe_scatter_reduce(
            pool[&ye].as_ref(),
            pool[&bucket_wts].as_ref(),
            pool[&inv_pos].as_ref(),
            r(dst)?,
            rows,
            ne,
            n_used,
            weight_before,
        ),
    }
    Ok(()) // recorded inline — the ambient segment stays open
}
