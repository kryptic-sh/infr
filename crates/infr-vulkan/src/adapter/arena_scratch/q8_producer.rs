//! The int8 activations an op quantizes for the `Linear` after it.

use super::*;

pub(super) fn next_linear_uses_decode_q8(
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    dst: TensorId,
    dim: usize,
) -> bool {
    let next_idx = op_idx + 1;
    let Some(Op::Linear {
        x,
        weight,
        m,
        in_f,
        out_f,
        w_off,
        ..
    }) = graph.ops.get(next_idx)
    else {
        return false;
    };
    if *x != dst || *m != 1 || *in_f as usize != dim {
        return false;
    }
    let is_fused_add = fused_add.contains_key(&next_idx);
    if is_fused_add && *w_off != 0 {
        return false;
    }
    let dt = graph.desc(*weight).dtype;
    decode_linear_uses_q8_memo_for(
        env.caps,
        env.vk,
        env.tuning,
        graph,
        dt,
        *in_f as usize,
        *out_f as usize,
        *w_off as usize,
        is_fused_add,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "environment, graph, fusion map, producer op identity/shape, and residency predicate"
)]
pub(super) fn next_linear_q8_consumer(
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    dst: TensorId,
    rows: usize,
    dim: usize,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) -> Option<Q8Consumer> {
    next_linear_q8_consumer_at(
        env,
        graph,
        fused_add,
        op_idx + 1,
        dst,
        rows,
        dim,
        is_streamed_linear,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "environment, graph, fusion map, consumer op index/identity/shape, and residency predicate"
)]
fn next_linear_q8_consumer_at(
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    next_idx: usize,
    dst: TensorId,
    rows: usize,
    dim: usize,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) -> Option<Q8Consumer> {
    let Op::Linear {
        x,
        weight,
        m,
        in_f,
        out_f,
        w_off,
        ..
    } = graph.ops.get(next_idx)?
    else {
        return None;
    };
    if *x != dst || *m as usize != rows || *in_f as usize != dim {
        return None;
    }
    let is_fused_add = fused_add.contains_key(&next_idx);
    linear_q8_consumer_for(
        env.caps,
        env.vk,
        env.tuning,
        env.max_x,
        env.i8_coopmat_ready,
        env.i8cm_kq_ready,
        graph,
        graph.desc(*weight).dtype,
        !is_streamed_linear(*weight),
        rows,
        dim,
        *out_f as usize,
        *w_off as usize,
        is_fused_add,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "scratch builder, environment, graph, EXL3 fold table, both fusion maps, op identity, and residency predicate"
)]
pub(super) fn collect_q8_producer(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    folds: &exl3_linear::Exl3Folds,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    fused_add_rms_norm: &HashMap<usize, usize>,
    op_idx: usize,
    op: &Op,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) {
    match op {
        Op::Add {
            a,
            b: b_in,
            dst: residual,
            ..
        } => {
            let Some(&norm_idx) = fused_add_rms_norm.get(&op_idx) else {
                return;
            };
            let Some(Op::RmsNorm {
                weight,
                dst,
                rows,
                dim,
                ..
            }) = graph.ops.get(norm_idx)
            else {
                return;
            };
            let (rows_n, dim_n) = (*rows as usize, *dim as usize);
            let shard_ok = q8_shard_ok(
                rows_n,
                dim_n,
                *residual == *a || *residual == *b_in || *dst == *a || *dst == *b_in,
            );
            let width_fuses = env.tuning.rmsnorm_q8_width_fuses(rows_n, dim_n);
            let kernel_ok = if rows_n == 1 {
                // At one row, only a build that quantizes the row without looping: the narrow
                // one up to 256 elements, the wide one above that.
                (dim_n <= 256 && env.add_rmsnorm_q8_ok)
                    || (env.tuning.rmsnorm_wide && env.add_rmsnorm_wide_q8_ok)
            } else {
                env.add_rmsnorm_q8_ok
            };
            if rows_n > 0
                && dim_n > 0
                && dim_n.is_multiple_of(32)
                && env.tuning.rmsnorm_fuse_q8
                && width_fuses
                && kernel_ok
                && shard_ok
                && graph.desc(*a).dtype == infr_core::DType::F32
                && graph.desc(*b_in).dtype == infr_core::DType::F32
                && graph.desc(*weight).dtype == infr_core::DType::F32
                && graph.desc(*residual).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer_at(
                    env,
                    graph,
                    fused_add,
                    norm_idx + 1,
                    *dst,
                    rows_n,
                    dim_n,
                    is_streamed_linear,
                )
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, dim_n, consumer);
            }
        }
        Op::RmsNorm {
            x, dst, rows, dim, ..
        } => {
            let (rows_n, dim_n) = (*rows as usize, *dim as usize);
            let shard_ok = q8_shard_ok(rows_n, dim_n, *x == *dst);
            let width_fuses = env.tuning.rmsnorm_q8_width_fuses(rows_n, dim_n);
            let kernel_ok = if rows_n == 1 {
                // At one row, only a build that quantizes the row without looping: the narrow
                // one up to 256 elements, the wide one above that.
                dim_n <= 256 || (env.tuning.rmsnorm_wide && env.rmsnorm_wide_q8_ok)
            } else {
                env.rmsnorm_q8_ok
            };
            if rows_n > 0
                && dim_n > 0
                && dim_n.is_multiple_of(32)
                && env.tuning.rmsnorm_fuse_q8
                && width_fuses
                && kernel_ok
                && shard_ok
                && graph.desc(*x).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    dim_n,
                    is_streamed_linear,
                )
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, dim_n, consumer);
            }
        }
        Op::GatedRmsNorm {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
            ..
        } => {
            let (rows_n, n_head_n, head_dim_n) =
                (*rows as usize, *n_head as usize, *head_dim as usize);
            let flat_dim = n_head_n * head_dim_n;
            if rows_n > 0
                && n_head_n > 0
                && head_dim_n > 0
                && head_dim_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(n_head_n)
                    .is_some_and(|r| u32::try_from(r).is_ok())
                && env.tuning.rmsnorm_fuse_q8
                && env.tuning.rmsnorm_q8_width_fuses(rows_n, head_dim_n)
                && env.rmsnorm_gate_q8_ok
                && graph.desc(*x).dtype == infr_core::DType::F32
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    flat_dim,
                    is_streamed_linear,
                )
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, flat_dim, consumer);
            }
        }
        Op::GatedAct {
            gate,
            up,
            dst,
            rows,
            nff,
            act,
            up_off,
            up_stride,
            gate_stride,
            gate_block_width,
            swiglu_clamp,
        } => {
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            let act_ok = match act {
                Activation::Silu | Activation::SwigluOai => {
                    *up_off == 0 && *up_stride == 0 && *gate_stride == 0 && *gate_block_width == 0
                }
                Activation::Sigmoid => swiglu_clamp.is_none() && *up_off == 0 && *up_stride == 0,
                Activation::Gelu | Activation::GeluErf => swiglu_clamp.is_none(),
                Activation::Situ { .. } => {
                    swiglu_clamp.is_none() && *up_off == 0 && *up_stride == 0
                }
                Activation::ReluSquared => false,
            };
            if act_ok
                && rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|n| u32::try_from(n).is_ok())
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*up).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    nff_n,
                    is_streamed_linear,
                )
                .filter(|c| !matches!(act, Activation::Sigmoid) || c.lo_tags.is_none())
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, nff_n, consumer);
            }
        }
        Op::GatedActFused {
            gu,
            dst,
            rows,
            nff,
            act,
            ..
        } => {
            let (rows_n, nff_n) = (*rows as usize, *nff as usize);
            if matches!(
                act,
                Activation::Silu
                    | Activation::Gelu
                    | Activation::GeluErf
                    | Activation::SwigluOai
                    | Activation::Situ { .. }
            ) && rows_n > 0
                && nff_n > 0
                && nff_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(nff_n)
                    .is_some_and(|n| u32::try_from(n).is_ok())
                && graph.desc(*gu).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    nff_n,
                    is_streamed_linear,
                )
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, nff_n, consumer);
            }
        }
        Op::Hadamard {
            x,
            dst,
            rows,
            n,
            block,
            ..
        }
        | Op::HadamardPerm {
            x,
            dst,
            rows,
            n,
            block,
            ..
        } => {
            if matches!(folds.fold(op_idx), Some(exl3_linear::Fold::Skip)) {
                return;
            }
            let (rows_n, n_n, block_n) = (*rows as usize, *n as usize, *block as usize);
            let spv_ok = if block_n <= crate::recorder::HADAMARD_NARROW_BLOCK {
                env.hadamard_narrow_q8_ok
            } else if (block_n == crate::recorder::HADAMARD_S512_BLOCK && env.hadamard_s512_q8_ok)
                || (block_n == crate::recorder::HADAMARD_S1024_BLOCK && env.hadamard_s1024_q8_ok)
            {
                true
            } else {
                env.hadamard_q8_ok
            };
            if rows_n > 0
                && block_n >= 32
                && n_n > 0
                && n_n.is_multiple_of(32)
                && rows_n
                    .checked_mul(n_n)
                    .is_some_and(|t| u32::try_from(t).is_ok())
                && spv_ok
                && graph.desc(*x).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    n_n,
                    is_streamed_linear,
                )
                .filter(|c| c.lo_tags.is_none())
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, n_n, consumer);
            }
        }
        Op::HeadGate {
            x,
            gate,
            dst,
            rows,
            n_head,
            head_dim,
        } => {
            let (rows_n, nh, hd) = (*rows as usize, *n_head as usize, *head_dim as usize);
            let dim = nh * hd;
            if rows_n > 0
                && hd > 0
                && dim > 0
                && dim.is_multiple_of(32)
                && rows_n
                    .checked_mul(dim)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*x).dtype == infr_core::DType::F32
                && graph.desc(*gate).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    dim,
                    is_streamed_linear,
                )
                .filter(|c| c.lo_tags.is_none())
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, dim, consumer);
            }
        }
        Op::ShortConv {
            bcx,
            weight,
            state,
            dst,
            rows,
            channels,
            ..
        } => {
            let (rows_n, cc) = (*rows as usize, *channels as usize);
            if rows_n > 0
                && cc > 0
                && cc.is_multiple_of(32)
                && rows_n
                    .checked_mul(cc)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && graph.desc(*bcx).dtype == infr_core::DType::F32
                && graph.desc(*weight).dtype == infr_core::DType::F32
                && graph.desc(*state).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    cc,
                    is_streamed_linear,
                )
                .filter(|c| c.lo_tags.is_none())
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, cc, consumer);
            }
        }
        Op::DeltaNet {
            q,
            k,
            v,
            b: blog,
            a,
            a_coef,
            dt_bias,
            state,
            dst,
            rows,
            n_vhead,
            n_khead,
            head_k,
            head_v,
            ..
        } => {
            let (rows_n, nv, nk, kd, vd) = (
                *rows as usize,
                *n_vhead as usize,
                *n_khead as usize,
                *head_k as usize,
                *head_v as usize,
            );
            let dim = nv.saturating_mul(vd);
            let route = deltanet_route(env.tuning.deltanet_prefill, rows_n, kd, vd);
            if rows_n > 0
                && nv > 0
                && nk > 0
                && nv.is_multiple_of(nk)
                && kd <= super::lower::recurrent::DN_MAX_KD
                && vd > 0
                && vd.is_multiple_of(32)
                && rows_n
                    .checked_mul(dim)
                    .is_some_and(|total| u32::try_from(total).is_ok())
                && deltanet_q8_kernel_ok(
                    route,
                    rows_n,
                    kd,
                    vd,
                    env.max_shared,
                    env.deltanet_q8_ok,
                    env.deltanet_q8_512_ok,
                )
                && graph.desc(*q).dtype == infr_core::DType::F32
                && graph.desc(*k).dtype == infr_core::DType::F32
                && graph.desc(*v).dtype == infr_core::DType::F32
                && graph.desc(*blog).dtype == infr_core::DType::F32
                && graph.desc(*a).dtype == infr_core::DType::F32
                && graph.desc(*a_coef).dtype == infr_core::DType::F32
                && graph.desc(*dt_bias).dtype == infr_core::DType::F32
                && graph.desc(*state).dtype == infr_core::DType::F32
                && graph.desc(*dst).dtype == infr_core::DType::F32
                && let Some(consumer) = next_linear_q8_consumer(
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    *dst,
                    rows_n,
                    dim,
                    is_streamed_linear,
                )
                .filter(|c| c.lo_tags.is_none())
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, dim, consumer);
            }
        }
        Op::Xielu { x, dst, n, .. } | Op::Gelu { x, dst, n } | Op::GeluErf { x, dst, n } => {
            if let Some(Op::Linear { x: lx, m, in_f, .. }) = graph.ops.get(op_idx + 1) {
                let (rows_n, dim_n) = (*m as usize, *in_f as usize);
                if *lx == *dst
                    && rows_n > 0
                    && dim_n > 0
                    && dim_n.is_multiple_of(32)
                    && rows_n.checked_mul(dim_n) == Some(*n as usize)
                    && graph.desc(*x).dtype == infr_core::DType::F32
                    && graph.desc(*dst).dtype == infr_core::DType::F32
                    && let Some(consumer) = next_linear_q8_consumer(
                        env,
                        graph,
                        fused_add,
                        op_idx,
                        *dst,
                        rows_n,
                        dim_n,
                        is_streamed_linear,
                    )
                    .filter(|c| c.lo_tags.is_none())
                {
                    b.use_q8_consumer_memo(op_idx, *dst, rows_n, dim_n, consumer);
                }
            }
        }
        _ => {}
    }
}
