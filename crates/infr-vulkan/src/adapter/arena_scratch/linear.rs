//! The scratch of one `Linear`, by the GEMV or GEMM tier its route takes.

use super::*;

#[expect(
    clippy::too_many_arguments,
    reason = "op context plus memo state and streamed-weight predicate"
)]
pub(super) fn collect_linear(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    folds: &exl3_linear::Exl3Folds,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    op: &Op,
    memo_prev: Option<ActiveMemo>,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) {
    let Op::Linear {
        x,
        weight,
        dst,
        m,
        in_f,
        out_f,
        w_off,
    } = op
    else {
        return;
    };
    let written_dst = fused_add
        .get(&op_idx)
        .map_or(*dst, |&(_, final_dst)| final_dst);
    let (m, in_f, out_f, w_off) = (
        *m as usize,
        *in_f as usize,
        *out_f as usize,
        *w_off as usize,
    );
    let dt = graph.desc(*weight).dtype;
    let streamed = is_streamed_linear(*weight);

    if dt == infr_core::DType::Exl3 {
        if streamed || w_off != 0 {
            return;
        }
        if (1..=crate::recorder::EXL3_MROW_MAX).contains(&m) {
            let splits = env
                .tuning
                .exl3_mmv_split_k
                .min(in_f / infr_gguf::exl3::TILE)
                .max(1);
            let bytes = splits * m * out_f * 4;
            if let Some(exl3_linear::Fold::Linear(f)) = folds.fold(op_idx) {
                // The fused kernels write their planes here while they read the forward rotation's
                // `x`, last read one op earlier in the graph, and then write the `dst` of the last
                // op they absorb. Booked from the one to the other, the planes overlap neither.
                let last = op_idx + 1 + usize::from(f.res.is_some());
                b.add_op_span_for(op_idx, op_idx - 1, last, "exl3_part", bytes);
            } else if splits > 1 {
                b.add_op_local(op_idx, "exl3_part", bytes);
            }
        } else {
            collect_float_linear(
                b,
                env,
                graph,
                op_idx,
                infr_core::DType::F16,
                true,
                0,
                *x,
                written_dst,
                m,
                in_f,
                out_f,
                env.tuning.exl3_prefill_coopmat,
                memo_prev,
            );
        }
        return;
    }

    if m == 1 && w_off == 0 && fused_add.contains_key(&op_idx) {
        if native_dense_supported(dt)
            && decode_linear_uses_q8_memo_for(
                env.caps, env.vk, env.tuning, graph, dt, in_f, out_f, 0, true,
            )
        {
            b.use_q8_memo(op_idx, memo_prev, *x, 1, in_f, Q8_TAGS_DECODE, "mmv");
        }
        return;
    }

    if matches!(dt, infr_core::DType::F16 | infr_core::DType::F32) {
        collect_float_linear(
            b,
            env,
            graph,
            op_idx,
            dt,
            !streamed,
            w_off,
            *x,
            written_dst,
            m,
            in_f,
            out_f,
            true,
            memo_prev,
        );
        return;
    }

    collect_quant_linear(
        b,
        env,
        graph,
        op_idx,
        dt,
        !streamed,
        *x,
        written_dst,
        m,
        in_f,
        out_f,
        w_off,
        memo_prev,
    );
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors `float_linear` shape and coopmat flag"
)]
fn collect_float_linear(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    op_idx: usize,
    dt: infr_core::DType,
    resident_buf: bool,
    w_off: usize,
    x: TensorId,
    written_dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    coopmat: bool,
    memo_prev: Option<ActiveMemo>,
) {
    let is_f16 = dt == infr_core::DType::F16;
    if is_f16 && w_off != 0 {
        return;
    }
    if is_f16 && f16_native_gemv_choice(env.caps, env.vk, env.tuning, m, in_f, out_f, 0).is_some() {
        return;
    }
    let f32_small_mrow = !is_f16 && f32_small_mrow_ok(env.vk, m, in_f, w_off);
    let gemm_ok = m > 1 && !f32_small_mrow && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let route_caps = gemm_route_caps(
        env.caps,
        dt,
        env.tuning.gemm_float_coopmat,
        env.tuning.gemm_quant_coopmat,
        coopmat,
    );
    if float_cm8_ok(
        env.caps,
        env.vk,
        env.tuning,
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    ) {
        return; // `matmul_float_cm8_at` pools nothing
    }
    if is_f16
        && cm8_gemm_ok(
            env.caps,
            env.tuning,
            &route_caps,
            dt,
            gemm_ok,
            resident_buf,
            in_f,
            out_f,
        )
    {
        return;
    }
    let is_gemm = is_f16 && gemm_ok && route_caps.is_none() && env.caps.f16_coopmat();
    if is_gemm && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, env.vk) {
        if env.tuning.gemm_act_scale.is_row() {
            b.use_memo(
                op_idx,
                memo_prev,
                (x, m, in_f, "lin_srow"),
                &[("lin_srow", m * 4)],
            );
            if written_dst == x {
                b.active_memo = None;
            }
        }
        let splits = split_k_plan_for(env.tuning, env.caps.compute_units, m, in_f, out_f);
        if splits > 1
            && in_f.is_multiple_of(64)
            && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some()
            && env.tuning.gemm_warp_enabled
        {
            let mpad = m.div_ceil(64) * 64;
            b.add_op_local(op_idx, "splitk_part", splits * mpad * out_f * 4);
        }
    } else if !is_gemm {
        let nc = nc_gemm_choice(
            env.nc_tier(&route_caps),
            graph,
            dt,
            gemm_ok,
            m,
            in_f,
            out_f,
            w_off,
        );
        if let Some(NcGemm::KqFma { splits, .. } | NcGemm::FmaWide { splits, .. }) = nc
            && splits > 1
            && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, env.vk)
        {
            let mpad = m.div_ceil(64) * 64;
            b.add_op_local(op_idx, "kq_splitk_part", splits * mpad * out_f * 4);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors `quant_linear` routing inputs and memo state"
)]
fn collect_quant_linear(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    op_idx: usize,
    dt: infr_core::DType,
    resident_buf: bool,
    x: TensorId,
    written_dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    memo_prev: Option<ActiveMemo>,
) {
    let breaches = crate::recorder::bda_weight_breaches(dt, in_f, out_f, env.vk);
    let moe_float = env.tuning.mmv_mw_moe_float && graph.has_routed_experts();

    // 1. K-quant GEMVs (`kq_gemv_route`).
    let kq_act = kq_warp_act_for(env.caps, env.vk, env.tuning, dt, moe_float);
    if let Some(mode) = kq_warp_choice(
        env.tuning.gemv_kq_warp,
        env.tuning.gemv_kq_warp_rows,
        kq_act,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    ) {
        if kq_act == crate::kernels::KqWarpAct::ExpInt8 {
            let (tags, memo_tag) = if mode == KqFma::Decode {
                (Q8_TAGS_DECODE, "mmv")
            } else {
                (Q8_TAGS_VERIFY, "mmvr")
            };
            b.use_q8_memo(op_idx, memo_prev, x, m, in_f, tags, memo_tag);
        }
        return;
    }
    if kq_fma_choice(
        env.tuning.gemv_kq_fma,
        dt,
        m,
        in_f,
        w_off,
        graph.mtp_verify,
        breaches,
    )
    .is_some()
    {
        return;
    }

    // 2. Q2 warp GEMVs (`q2_warp_route`).
    if let Some(q2) = q2_warp_choice(
        env.caps,
        env.vk,
        env.tuning,
        dt,
        m,
        in_f,
        out_f,
        w_off,
        graph.mtp_verify,
        moe_float,
        breaches,
    ) {
        match q2 {
            Q2Warp::Decode(_) => {
                b.use_q8_memo(op_idx, memo_prev, x, 1, in_f, Q8_TAGS_DECODE, "mmv");
            }
            Q2Warp::Verify(_) => {
                b.use_q8_memo(op_idx, memo_prev, x, m, in_f, Q8_TAGS_VERIFY, "mmvr");
            }
        }
        return;
    }

    // 3. Multi-row GEMVs (`mrow_route`).
    let route_caps = gemm_route_caps(
        env.caps,
        dt,
        env.tuning.gemm_float_coopmat,
        env.tuning.gemm_quant_coopmat,
        true,
    );
    let nc_tier = env.nc_tier(&route_caps);
    let mrow_tier = mrow_tier_of(nc_tier, graph, m);
    if let Some(arm) = mrow_arm(mrow_tier, graph, dt, m, in_f, out_f) {
        if arm == MrowArm::Int8 {
            b.use_q8_memo(op_idx, memo_prev, x, m, in_f, Q8_TAGS_VERIFY, "mmvr");
        }
        return;
    }
    if untiled_int8_chunk(mrow_tier, graph, dt, m, in_f, out_f).is_some() {
        if untiled_int8_two_code(env.tuning, dt) {
            let nblk = in_f / 32;
            let specs = [
                (Q8_TAGS_VERIFY.0, m * in_f),
                (Q8_TAGS_VERIFY.1, m * nblk * 2),
                (Q8_TAGS_VERIFY.2, m * nblk * 2),
                (Q8_LO_TAGS_VERIFY.0, m * in_f),
                (Q8_LO_TAGS_VERIFY.1, m * nblk * 4),
            ];
            b.use_memo(op_idx, memo_prev, (x, m, in_f, "mmvr_lo"), &specs);
            return;
        }
        b.use_q8_memo(op_idx, memo_prev, x, m, in_f, Q8_TAGS_VERIFY, "mmvr");
        return;
    }

    let gemm_ok = m > 1
        && !moe_verify_keep_float(env.tuning, graph, m)
        && out_f.is_multiple_of(64)
        && in_f.is_multiple_of(32);
    let cm8_ok = cm8_gemm_ok(
        env.caps,
        env.tuning,
        &route_caps,
        dt,
        gemm_ok,
        resident_buf,
        in_f,
        out_f,
    );
    let bf16_cm8_ok = float_cm8_ok(
        env.caps,
        env.vk,
        env.tuning,
        graph,
        route_caps.as_ref(),
        dt,
        (m, in_f, out_f),
    );
    let is_gemm = cm8_ok
        || (gemm_ok
            && route_caps.is_none()
            && env.caps.f16_coopmat()
            && native_dense_supported(dt));
    let nc = nc_gemm_choice(nc_tier, graph, dt, gemm_ok, m, in_f, out_f, w_off);
    let tiled = is_gemm || nc.is_some();
    if tiled && breaches {
        return;
    }

    // 4. Coopmat tiled GEMM (`coopmat_gemm`); its bf16 8x8x16 arm pools nothing.
    if bf16_cm8_ok {
        return;
    }
    if is_gemm {
        collect_coopmat_gemm(
            b,
            env,
            op_idx,
            dt,
            resident_buf,
            cm8_ok,
            x,
            written_dst,
            m,
            in_f,
            out_f,
            w_off,
            memo_prev,
        );
        return;
    }

    // 5. Non-coopmat tiled GEMM (`nc_prefill_gemm`).
    if let Some(kind) = nc {
        collect_nc_gemm(
            b, env, op_idx, dt, kind, x, m, in_f, out_f, w_off, memo_prev,
        );
        return;
    }

    // 6. Per-row decode GEMV (`per_row_gemv`).
    if native_dense_supported(dt) && m == 1 && !breaches {
        let mw = !moe_float && mmv_mw_choice(env.caps, env.tuning, dt, in_f, out_f, false);
        if mw {
            let fuseq = env.tuning.mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    dt,
                    in_f,
                    false,
                    crate::recorder::MmvO4::of(env.tuning),
                )
                .is_some();
            if !fuseq {
                b.use_q8_memo(op_idx, memo_prev, x, 1, in_f, Q8_TAGS_DECODE, "mmv");
            }
        } else if mmv_decode_admits(env.vk, env.caps, env.tuning, dt, in_f, out_f, false) {
            b.add_q8_unmemoized(op_idx, 1, in_f, Q8_TAGS_DECODE);
        }
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors `coopmat_gemm` routing inputs and memo state"
)]
fn collect_coopmat_gemm(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    op_idx: usize,
    dt: infr_core::DType,
    resident_buf: bool,
    cm8_ok: bool,
    x: TensorId,
    written_dst: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    memo_prev: Option<ActiveMemo>,
) {
    let warp_ok = ((out_f.is_multiple_of(128)
        && crate::kernels::native_gemm_warp_kernel_name(dt).is_some())
        || (out_f.is_multiple_of(64)
            && crate::kernels::native_gemm_warp_n64_kernel_name(dt).is_some()))
        && env.tuning.gemm_warp_enabled;
    let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
    let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
    let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
        && env.caps.f8_coopmat()
        && (f8_wide || f8_narrow)
        && env.tuning.gemm_f8cm_enabled;
    let i8cm_ok = matches!(dt, infr_core::DType::Q8_0)
        && env.tuning.int8_coopmat_allowed()
        && env.i8_coopmat_ready;
    let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
    let bf16cm_narrow = !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
    let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
        && env.caps.bf16_coopmat()
        && (bf16cm_wide || bf16cm_narrow)
        && env.tuning.gemm_bf16cm_enabled;
    let i8cm_kq_tile = if env.tuning.int8_coopmat_allowed() && env.i8cm_kq_ready {
        i8cm_kq_choice(
            dt,
            m,
            in_f,
            out_f,
            w_off,
            env.caps.compute_units,
            env.tuning.i8cm_kq_l_fill_per_cu,
        )
    } else {
        None
    };

    if resident_buf && cm8_ok {
        return;
    }
    if resident_buf && f8cm_ok {
        b.add_op_local(op_idx, "f8cm_qa", m * in_f);
        b.add_op_local(op_idx, "f8cm_srow", m * 4);
        if env.vk.f8_prepack {
            b.add_op_local(op_idx, "f8_w8", out_f * in_f);
        }
        return;
    }
    if resident_buf && i8cm_ok {
        if env.vk.i8_row_scale {
            b.add_op_local(op_idx, "i8cm_qa_row", m * in_f);
            b.add_op_local(op_idx, "i8cm_dact_row", m * 2);
        } else {
            b.add_q8_unmemoized(op_idx, m, in_f, Q8_TAGS_MMQ);
        }
        return;
    }
    if resident_buf && bf16cm_ok {
        return;
    }
    if i8cm_kq_tile.is_some() {
        b.use_q8_memo(op_idx, memo_prev, x, m, in_f, Q8_TAGS_MMQ, "mmq");
        return;
    }
    if matches!(dt, infr_core::DType::Q4K)
        && !warp_ok
        && env.tuning.int8_dot_active(env.caps)
        && env.tuning.gemm_mmq
    {
        let nblk = in_f / 32;
        let mpad = m.div_ceil(64) * 64;
        let specs = [
            ("mmq_qa", mpad * in_f),
            ("mmq_dact", mpad * nblk * 2),
            ("mmq_sact", mpad * nblk * 2),
        ];
        b.use_memo(op_idx, memo_prev, (x, m, in_f, "mmq_nc"), &specs);
        return;
    }

    // `native_warp_gemm`: optional `lin_a16` and `splitk_part`.
    let k64 = in_f.is_multiple_of(64);
    let use_direct = env.tuning.gemm_warp_direct_a
        && out_f.is_multiple_of(128)
        && k64
        && crate::kernels::native_gemm_warp_n128_direct_kernel_name(dt).is_some();
    let use_ag = !use_direct
        && crate::kernels::native_gemm_warp_on(env.tuning, dt)
        && crate::kernels::native_gemm_warp_ag_on(env.tuning, dt)
        && k64
        && ((out_f.is_multiple_of(128)
            && crate::kernels::native_gemm_warp_ag_kernel_name(dt).is_some())
            || (out_f.is_multiple_of(64)
                && crate::kernels::native_gemm_warp_n64_ag_kernel_name(dt).is_some()))
        && env.tuning.gemm_warp_enabled;
    let mpad = m.div_ceil(64) * 64;
    if use_ag {
        if env.tuning.gemm_act_scale.is_row() {
            b.use_memo(
                op_idx,
                memo_prev,
                (x, m, in_f, "lin_a16_row"),
                &[("lin_a16", mpad * in_f * 2), ("lin_a16_srow", m * 4)],
            );
        } else {
            b.use_memo(
                op_idx,
                memo_prev,
                (x, m, in_f, "lin_a16"),
                &[("lin_a16", mpad * in_f * 2)],
            );
        }
        if written_dst == x {
            b.active_memo = None;
        }
    } else if !use_direct && env.tuning.gemm_act_scale.is_row() {
        b.use_memo(
            op_idx,
            memo_prev,
            (x, m, in_f, "lin_srow"),
            &[("lin_srow", m * 4)],
        );
        if written_dst == x {
            b.active_memo = None;
        }
    }
    let splits = split_k_plan_for(env.tuning, env.caps.compute_units, m, in_f, out_f);
    let split_tile = if use_ag {
        crate::kernels::native_gemm_warp_sk_ag_kernel_name(dt)
    } else {
        crate::kernels::native_gemm_warp_sk_kernel_name(dt)
    };
    if splits > 1 && k64 && split_tile.is_some() {
        b.add_op_local(op_idx, "splitk_part", splits * mpad * out_f * 4);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors `nc_prefill_gemm` routing inputs and memo state"
)]
fn collect_nc_gemm(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    op_idx: usize,
    dt: infr_core::DType,
    kind: NcGemm,
    x: TensorId,
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    memo_prev: Option<ActiveMemo>,
) {
    match kind {
        NcGemm::Mmq => {
            let nblk = in_f / 32;
            let mpad = m.div_ceil(64) * 64;
            let kq = dp4a_kq_ok(env.tuning, dt, m, in_f, out_f, w_off);
            let kq_lo = kq
                && crate::kernels::native_gemm_dp4a_kq_lo_spv(dt).is_some()
                && crate::kernels::dp4a_kq_lo_shared_bytes(dt)
                    <= env.caps.max_shared_memory_bytes as usize;
            let mmq_lo =
                crate::kernels::native_gemm_mmq_lo_spv(dt, crate::kernels::LoForm::Split).is_some();
            let lo = env.tuning.gemm_mmq_lo(dt)
                && (kq_lo || mmq_lo || !infr_core::tensor::moe_mmq_needs_sact(dt));
            let kq = if lo && !kq_lo && mmq_lo { false } else { kq };
            let wide = !kq
                && mmq_wide_ok(
                    env.tuning,
                    env.caps.max_shared_memory_bytes as usize,
                    dt,
                    lo,
                    m,
                    in_f,
                    out_f,
                    w_off,
                );
            let fused = lo
                && if kq {
                    kq_lo
                } else if wide {
                    true
                } else {
                    mmq_lo
                };
            if lo {
                let specs = [
                    ("mmq_qa", mpad * in_f),
                    ("mmq_dact", mpad * nblk * 2),
                    ("mmq_sact", mpad * nblk * 2),
                    ("mmq_qlo", mpad * in_f),
                    ("mmq_slo", mpad * nblk * 4),
                ];
                b.use_memo(op_idx, memo_prev, (x, m, in_f, "mmq_nc_lo"), &specs);
                if !fused {
                    b.add_op_local(op_idx, "mmq_lo_out", mpad * out_f * 4);
                }
            } else {
                let specs = [
                    ("mmq_qa", mpad * in_f),
                    ("mmq_dact", mpad * nblk * 2),
                    ("mmq_sact", mpad * nblk * 2),
                ];
                b.use_memo(op_idx, memo_prev, (x, m, in_f, "mmq_nc"), &specs);
            }
        }
        NcGemm::Fma => {}
        NcGemm::FmaWide { splits, .. } | NcGemm::KqFma { splits, .. } => {
            if splits > 1 {
                let mpad = m.div_ceil(64) * 64;
                b.add_op_local(op_idx, "kq_splitk_part", splits * mpad * out_f * 4);
            }
        }
    }
}
