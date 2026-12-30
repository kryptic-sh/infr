//! Whether a graph's whole prefill runs f32, which the fp32 K-quant tile needs.

use super::kq_fma::kq_fma_covers;
use super::mrow::{MrowArm, mrow_arm, untiled_int8_chunk};
use super::nc_tier::{NcTier, nc_mmq_dtype_ok};
use super::*;

/// Whether a routed-expert FFN of `rows` rows can run its expert GEMMs on int8 activations: past
/// the small-batch threshold (`moe.small_m`), on a device with the packed int8 dot and with
/// `moe.int8_experts` on, the resident and paged batched arms dot int8-quantized activations
/// against the raw weight blocks. At or below the threshold the resident small-batch arm runs
/// the int8 Q4_K id-GEMV for `rows > 1` (`small_m_int8_roles`), while decode (`rows == 1`) and
/// the paged small-batch arm itself stay on the f32 id-GEMV; [`prefill_is_f32_only`] still
/// refuses every `rows > 1` Q4_K `Op::MoeFfn` even when a pager is present, because a layer
/// promoted to resident (`is_paged_moe == false`) runs the resident int8 arm. Conservative: the
/// batched arms' own shape and activation gates only narrow where this says yes, so a graph they
/// would decline keeps the fp32 tile off too — the safe side.
pub(in crate::adapter) fn moe_prefill_runs_int8(t: NcTier<'_>, rows: usize) -> bool {
    rows > t.tuning.moe_small_m && t.tuning.int8_dot_active(t.caps) && t.tuning.moe_int8_experts
}

/// Whether every prefill computation in `graph` runs on a float arm with the fp32 K-quant tile
/// available: no `Linear` of more than one row takes an int8-activation kernel ([`MrowArm::Int8`],
/// or the dp4a `mmq` tile for a weight [`nc_mmq_dtype_ok`] covers that [`kq_fma_covers`] cannot
/// serve), and no routed-expert FFN
/// runs int8 expert GEMMs or the small-batch int8 id-GEMV ([`moe_prefill_runs_int8`], or a
/// `rows > 1` Q4_K expert bank with `caps.i8_dot && moe.int8_experts` on, refused even when a
/// pager is present because the pager is backend-wide and a promoted layer runs the resident
/// int8 arm).
///
/// The fp32 K-quant tile is chosen only there. Mixing f32 prefill Linears with int8-activation ones
/// in one phase measured further from the CPU reference than all-int8 (gemma-3-1b: prefill KL
/// 0.7447 against the Int8 row's 0.52 bound — `docs/testing/gpu-tolerance/findings.md`, "Mixing f32 and int8 prefill
/// Linears", which says the cause is not established beyond that model); the tolerance gate calls such a
/// phase a defect, never a looser class. Decode rows (`m == 1`) are not part of the phase and do
/// not count.
///
/// A PART of a routed forward (a multi-GPU segment, a layer span) can hold the Linears and not the
/// `MoeFfn`; it is judged by [`Graph::has_routed_experts`] and its own token rows. A part carries
/// no expert dtype, so any `rows > 1` part is refused whenever `caps.i8_dot && moe.int8_experts`:
/// its experts may be a Q4_K small-m int8 bank (`native_mmv_id_multi`) or run the batched int8
/// GEMMs.
pub(in crate::adapter) fn prefill_is_f32_only(t: NcTier<'_>, graph: &Graph) -> bool {
    let flat = graph.ops.iter().all(|op| match op {
        Op::Linear {
            weight,
            m,
            in_f,
            out_f,
            w_off,
            ..
        } => {
            let (m, in_f, out_f, w_off) = (
                *m as usize,
                *in_f as usize,
                *out_f as usize,
                *w_off as usize,
            );
            if m <= 1 {
                return true;
            }
            let dt = graph.desc(*weight).dtype;
            // `quant_linear` dispatches the int8 `native_mmv_q2_warp_mrow` verify twin ahead of
            // `mrow_arm`, including shapes where `mrow_arm` returns `F32` (e.g. `m = 2 < min_m`) or
            // `None` (e.g. `m = 9..=16` past `m16_wide_out_f_max`).
            let moe_float = t.tuning.mmv_mw_moe_float && graph.has_routed_experts();
            let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, t.vk);
            if q2_warp_choice(
                t.caps,
                t.vk,
                t.tuning,
                dt,
                m,
                in_f,
                out_f,
                w_off,
                graph.mtp_verify,
                moe_float,
                breaches,
            )
            .is_some()
            {
                return false;
            }
            // The same holds for the int8 `exp_native_gemv_kq_warp_mrow_i8_*` verify twin
            // (`gemv.kq_warp_act = exp_int8`), also dispatched ahead of `mrow_arm`. Its f32 build
            // is an f32 Linear, which the fall-through below judges like any other f32 Linear (it
            // can only decline the tile, never admit it wrongly).
            let kq_act = kq_warp_act_for(t.caps, t.vk, t.tuning, dt, moe_float);
            if kq_act == crate::kernels::KqWarpAct::ExpInt8
                && kq_warp_choice(
                    t.tuning.gemv_kq_warp,
                    t.tuning.gemv_kq_warp_rows,
                    kq_act,
                    dt,
                    m,
                    in_f,
                    w_off,
                    graph.mtp_verify,
                    breaches,
                )
                .is_some()
            {
                return false;
            }
            match mrow_arm(t, graph, dt, m, in_f, out_f) {
                // The routing sends this row to the int8 multi-row GEMV: the phase is not f32.
                Some(MrowArm::Int8) => return false,
                // …and to the f32 dequant multi-row GEMV when it goes the other way, which the
                // mmq test below would otherwise re-judge (a weight the tile cannot cover, or one
                // under the int8 floor, is f32 here and must not refuse the tile).
                Some(MrowArm::F32) => return true,
                None => {}
            }
            // …and one past the bands the tiled tier cannot take runs the int8 multi-row GEMV in
            // chunks (`untiled_int8_chunk`).
            if untiled_int8_chunk(t, graph, dt, m, in_f, out_f).is_some() {
                return false;
            }
            let gemm_ok = out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
            !(gemm_ok
                && t.tuning.gemm_mmq_fallback
                && !t.caps.f16_coopmat()
                && t.tuning.int8_dot_active(t.caps)
                && t.tuning.gemm_mmq
                && nc_mmq_dtype_ok(dt)
                && !kq_fma_covers(t, dt, m, in_f, out_f, w_off))
        }
        // `x` is a flat `[batch * ne]` activation (the seam's `hn`), so the token rows are its
        // numel over `ne` — the same division the lowering makes below. `shape.first()` would read
        // `batch * ne` and call every real routed prefill an int8 one.
        Op::MoeFfn {
            x,
            gate_exps,
            up_exps,
            down_exps,
            fused_gate_up,
            ne,
            ..
        } => {
            let rows = graph.desc(*x).numel() / (*ne as usize).max(1);
            let gdt = graph.desc(*gate_exps).dtype;
            let udt = graph.desc(*up_exps).dtype;
            let ddt = graph.desc(*down_exps).dtype;
            let (gu_int8, down_int8) = super::super::lower::moe::small_m_int8_roles(
                rows,
                t.caps,
                t.tuning,
                *fused_gate_up,
                gdt,
                udt,
                ddt,
            );
            // The paged small-batch arm itself runs the f32 id-GEMV, but the refusal is
            // unconditional (independent of whether a pager is attached): a layer promoted to
            // resident (`is_paged_moe == false`) runs the resident int8 arm, and such a layer can
            // live on a paged backend too — only `rows <= 1` or non-int8 banks may answer
            // f32-only.
            let small_m_int8 = gu_int8 || down_int8;
            !moe_prefill_runs_int8(t, rows) && !small_m_int8
        }
        _ => true,
    });
    if !flat {
        return false;
    }
    // A PART of a routed forward can hold the Linears and not the `MoeFfn` (a multi-GPU segment, a
    // layer span), yet the model's experts still run the batched int8 GEMMs or the small-m Q4_K
    // int8 id-GEMV beside it. Such a graph carries `part_of_routed` and no expert dtype, so judge
    // it by its own token rows — every op of a part shares the batch — and conservatively refuse
    // any `rows > 1` part whenever `caps.i8_dot && moe.int8_experts`; `rows == 1` stays f32-only.
    if graph.has_routed_experts() && !graph.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. })) {
        let rows = graph.ops.iter().find_map(|op| match op {
            Op::Linear { m, .. } if *m > 1 => Some(*m as usize),
            _ => None,
        });
        if rows.is_some_and(|rows| {
            rows > 1 && t.tuning.int8_dot_active(t.caps) && t.tuning.moe_int8_experts
        }) {
            return false;
        }
    }
    true
}

/// Whether `gemm.kq_fma` makes `graph`'s whole prefill run f32 on `t`'s device: the parameter is
/// on, the non-coopmat tier owns the Linears, and the graph is f32 once [`mrow_arm`] gives up the
/// int8 multi-row GEMV ([`NcTier::demoting_int8_mrow`]). The decision is the graph's, never one
/// Linear's: any Linear still on an int8 arm after the demotion keeps every Linear on today's
/// routes. That is a weight the tile cannot cover that goes to the `mmq` tile (outside the
/// multi-row bands, or one with no f32 multi-row build) or int8 routed experts
/// ([`moe_prefill_runs_int8`]).
///
/// An MTP verify graph is never demoted: its int8 multi-row GEMV is the arm the m = 1 decode runs
/// on the same weights ([`mrow_int8_dtype_ok`]), and verify must stay bit-identical to it, so it
/// keeps today's routes whole. `quant_linear` takes the demotion through [`mrow_tier_of`] and
/// `nc_gemm_choice` reads this same rule.
pub(in crate::adapter) fn kq_f32_prefill(t: NcTier<'_>, graph: &Graph) -> bool {
    t.tuning.gemm_kq_fma
        && !t.caps.f16_coopmat()
        && t.tuning.gemm_mmq_fallback
        && prefill_is_f32_only(
            if graph.mtp_verify {
                t
            } else {
                t.demoting_int8_mrow()
            },
            graph,
        )
}

/// `t`, or `t` with [`mrow_arm`] giving up its int8 arm where [`kq_f32_prefill`] makes the whole
/// prefill f32: the tier `quant_linear` asks for a `Linear`'s multi-row arm, which keeps
/// `nc_gemm_choice`'s f32-only test true to what runs. Decode (`m == 1`) and verify graphs keep
/// `t`; decode takes no multi-row arm, so it never scans the graph.
pub(in crate::adapter) fn mrow_tier_of<'a>(t: NcTier<'a>, graph: &Graph, m: usize) -> NcTier<'a> {
    if m > 1 && !graph.mtp_verify && kq_f32_prefill(t, graph) {
        t.demoting_int8_mrow()
    } else {
        t
    }
}
