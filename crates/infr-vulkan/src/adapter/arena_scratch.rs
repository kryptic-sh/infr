//! Op-internal scratch collector for the planned activation arena.
//!
//! Walks the live ops of a [`Graph`] before arena planning, predicts the `ScratchPool`
//! allocations each op will make (mirroring `mmv_memo` + `preserves_mmv_memo` chains so a
//! memoized activation buffer spans `[producer_op, last_consumer_op]` in one slot), and returns
//! the [`ExtraScratch`] intervals plus the `(op_idx, tag, aligned_bytes) -> slot_idx` lookup
//! table that [`ScratchPool`] consults during lowering. Any request omitted or whose route later
//! diverges falls back cleanly to [`ScratchPool`]'s on-demand `fallback` map.

use super::lower::attention::{AttnCall, route as attn_route};
use super::*;
use infr_core::graph::ExtraScratch;
use std::collections::HashSet;

/// Collected op-internal scratch intervals and their `(op_idx, tag, aligned_bytes) -> slot_idx`
/// lookup table for one static forward.
pub(super) struct ExtraScratchPlan {
    pub(super) extra: Vec<ExtraScratch>,
    pub(super) planned: HashMap<(usize, &'static str, usize), usize>,
}

/// Device, config, and tuning facts read by [`collect_extra_scratch_with`], decoupled from a live
/// [`VulkanBackend`] so CPU unit tests can exercise scratch collection without a GPU.
#[derive(Clone, Copy)]
pub(super) struct ArenaScratchEnv<'a> {
    pub(super) caps: &'a infr_core::backend::Capabilities,
    pub(super) vk: &'a infr_core::config::VulkanCfg,
    pub(super) kv_inline_decode: bool,
    pub(super) tuning: &'a crate::tuning::Tuning,
    pub(super) max_shared: u32,
    pub(super) max_x: u32,
    pub(super) i8_coopmat_ready: bool,
    pub(super) i8cm_kq_ready: bool,
    pub(super) rmsnorm_q8_ok: bool,
    pub(super) rmsnorm_wide_q8_ok: bool,
    pub(super) rmsnorm_gate_q8_ok: bool,
    pub(super) add_rmsnorm_q8_ok: bool,
    pub(super) add_rmsnorm_wide_q8_ok: bool,
    pub(super) hadamard_q8_ok: bool,
    pub(super) hadamard_narrow_q8_ok: bool,
    pub(super) hadamard_s512_q8_ok: bool,
    pub(super) hadamard_s1024_q8_ok: bool,
}

impl<'a> ArenaScratchEnv<'a> {
    pub(super) fn of(be_: &'a VulkanBackend) -> Self {
        let limits = be_.kernel_limits();
        let wave64 = be_.shared.wave64;
        let pinned32 = crate::spec::Shape::Pinned(32);
        let max_x = limits.workgroup_count[0];
        #[cfg(test)]
        let max_x = crate::TEST_PLAN_MAX_X
            .with(std::cell::Cell::get)
            .unwrap_or(max_x);
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            kv_inline_decode: be_.cfg().kv.inline_decode,
            tuning: be_.tuning(),
            max_shared: be_.max_shared_memory_bytes(),
            max_x,
            i8_coopmat_ready: be_.i8_coopmat_ready(),
            i8cm_kq_ready: be_.i8cm_kq_ready(),
            rmsnorm_q8_ok: limits.admits(crate::kernels::rmsnorm_q8_spv(), pinned32, wave64),
            rmsnorm_wide_q8_ok: limits.admits(
                crate::kernels::rmsnorm_wide_q8_spv(),
                pinned32,
                wave64,
            ),
            rmsnorm_gate_q8_ok: limits.admits(
                crate::kernels::rmsnorm_gate_q8_spv(),
                pinned32,
                wave64,
            ),
            add_rmsnorm_q8_ok: limits.admits(
                crate::kernels::add_rmsnorm_q8_spv(),
                pinned32,
                wave64,
            ),
            add_rmsnorm_wide_q8_ok: limits.admits(
                crate::kernels::add_rmsnorm_wide_q8_spv(),
                pinned32,
                wave64,
            ),
            hadamard_q8_ok: limits.admits(crate::kernels::hadamard_q8_spv(), pinned32, wave64),
            hadamard_narrow_q8_ok: limits.admits(
                crate::kernels::hadamard_narrow_q8_spv(),
                pinned32,
                wave64,
            ),
            hadamard_s512_q8_ok: be_.shared.subgroup_shuffle
                && limits.admits(crate::kernels::hadamard_s512_q8_spv(), pinned32, wave64),
            hadamard_s1024_q8_ok: be_.shared.subgroup_shuffle
                && limits.admits(crate::kernels::hadamard_s1024_q8_spv(), pinned32, wave64),
        }
    }

    fn attn_env(self) -> attn_route::AttnRouteEnv<'a> {
        attn_route::AttnRouteEnv {
            caps: self.caps,
            vk: self.vk,
            kv_inline_decode: self.kv_inline_decode,
            tuning: self.tuning,
            max_shared: self.max_shared,
        }
    }

    fn nc_tier(self, route_caps: &'a Option<infr_core::backend::Capabilities>) -> NcTier<'a> {
        NcTier {
            caps: route_caps.as_ref().unwrap_or(self.caps),
            vk: self.vk,
            tuning: self.tuning,
            max_x: self.max_x,
            demote_int8_mrow: false,
        }
    }
}

/// Whether a fused Q8 norm launch may take the sharded `-DWIDE -DQ8` build: pass 2 is split into
/// one workgroup per 1024-element shard and every shard recomputes pass 1 while writing its own
/// shard, so an output aliasing an input races past `dim = 1024` at `rows == 1`. `rows > 1` always
/// takes the unsharded 256-thread kernel, and `dim <= 1024` has `split == 1`.
pub(in crate::adapter) fn q8_shard_ok(rows: usize, dim: usize, aliased: bool) -> bool {
    rows > 1 || dim <= 1024 || !aliased
}

/// Collect op-internal scratch intervals for `graph` under `be_`'s active configuration, fusion
/// plan, and pager state.
#[expect(
    clippy::too_many_arguments,
    reason = "forward context needed before arena allocation"
)]
pub(super) fn collect_extra_scratch(
    be_: &VulkanBackend,
    graph: &Graph,
    folds: &exl3_linear::Exl3Folds,
    bindings: &Bindings,
    aliases: Option<&crate::pager::WeightAliases>,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    fused_add_rms_norm: &HashMap<usize, usize>,
    fused_indexer_mask: &HashMap<usize, usize>,
    skip_op: &HashSet<usize>,
    is_dynamic: bool,
    dense_paged: bool,
) -> ExtraScratchPlan {
    let env = ArenaScratchEnv::of(be_);
    let moe_paged = be_.moe_paged();
    let is_streamed_linear = |weight: TensorId| -> bool {
        if !dense_paged {
            return false;
        }
        let Some(w) = bindings.get(weight) else {
            return false;
        };
        let wid = crate::pager::buffer_identity(w);
        be_.dense_pager()
            .lock()
            .expect("dense pager poisoned")
            .as_ref()
            .is_some_and(|s| s.is_streamed(wid))
    };
    let is_paged_moe = |gate_exps: TensorId| -> bool {
        if !moe_paged {
            return false;
        }
        let Some(gbuf) = bindings.get(gate_exps) else {
            return false;
        };
        let gate_id = crate::pager::buffer_identity(gbuf);
        let aliased = aliases.is_some_and(|a| a.get(gate_id).is_some());
        !aliased
            && be_
                .moe_pager()
                .lock()
                .expect("moe pager poisoned")
                .as_ref()
                .is_some_and(|s| s.is_paged(crate::pager::Role::Gate, gate_id))
    };
    collect_extra_scratch_with(
        env,
        graph,
        folds,
        fused_add,
        fused_add_rms_norm,
        fused_indexer_mask,
        skip_op,
        is_dynamic,
        is_streamed_linear,
        is_paged_moe,
    )
}

/// Pure core of [`collect_extra_scratch`] parameterized by [`ArenaScratchEnv`] and pager
/// predicates so CPU unit tests can verify scratch lifetimes and `mmv_memo` chaining.
#[expect(
    clippy::too_many_arguments,
    reason = "graph, fold table, fusion maps, skip set, dynamic flag, and the two pager predicates"
)]
pub(super) fn collect_extra_scratch_with(
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    folds: &exl3_linear::Exl3Folds,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    fused_add_rms_norm: &HashMap<usize, usize>,
    fused_indexer_mask: &HashMap<usize, usize>,
    skip_op: &HashSet<usize>,
    is_dynamic: bool,
    is_streamed_linear: impl Fn(TensorId) -> bool,
    is_paged_moe: impl Fn(TensorId) -> bool,
) -> ExtraScratchPlan {
    let mut b = ScratchBuilder::new();
    let mut fused_away: Option<usize> = None;

    for (op_idx, op) in infr_core::exec::live_ops(&graph.ops, skip_op) {
        if fused_away == Some(op_idx) {
            continue;
        }
        // Mirror `lower_e2b_gate` in `StaticLowering::record_op`: in Dynamic mode an f32 Linear
        // of at most 4 rows followed by strided Gelu GatedAct folds both ops into one dispatch
        // with no pooled scratch.
        if is_dynamic && folds_e2b_gate(graph, op_idx, op, &is_streamed_linear) {
            b.active_memo = None;
            fused_away = Some(op_idx + 1);
            continue;
        }

        let memo_prev = b.active_memo.take();
        if let Some(m) = memo_prev.as_ref()
            && preserves_mmv_memo(op, m.key.0)
        {
            b.active_memo = Some(m.clone());
        }

        match op {
            Op::Add { .. }
            | Op::RmsNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::GatedAct { .. }
            | Op::GatedActFused { .. }
            | Op::Hadamard { .. }
            | Op::HadamardPerm { .. }
            | Op::HeadGate { .. }
            | Op::ShortConv { .. } => {
                collect_q8_producer(
                    &mut b,
                    env,
                    graph,
                    folds,
                    fused_add,
                    fused_add_rms_norm,
                    op_idx,
                    op,
                    &is_streamed_linear,
                );
            }
            Op::Linear { .. } => {
                collect_linear(
                    &mut b,
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    op,
                    memo_prev,
                    &is_streamed_linear,
                );
            }
            Op::Attention { .. } => {
                collect_attention(&mut b, env, graph, fused_add, is_dynamic, op_idx, op);
            }
            Op::LightningIndexer {
                rows,
                kv_len,
                head_dim,
                top_k,
                ..
            } => {
                if *kv_len > 0 && *top_k > 0 && top_k <= kv_len && head_dim.is_multiple_of(2) {
                    // A fused `LightningIndexer -> TopkMask` writes the mask at `op_idx`, so the
                    // score scratch stays live through the absorbed `TopkMask` op.
                    let last_op = if fused_indexer_mask.contains_key(&op_idx) {
                        op_idx + 1
                    } else {
                        op_idx
                    };
                    b.add_op_span(
                        op_idx,
                        last_op,
                        "lidx_scores",
                        (*rows as usize) * (*kv_len as usize) * 4,
                    );
                }
            }
            Op::Sample { top_k, .. } => {
                let k = *top_k as usize;
                if k == 0 {
                    b.add_op_local(
                        op_idx,
                        "sample_cand",
                        (2 * 256 * crate::kernels::SAMPLE_KMAX + 512) * 4,
                    );
                } else if (2..=crate::kernels::SAMPLE_KMAX).contains(&k) {
                    b.add_op_local(op_idx, "sample_cand", 2 * 256 * k * 4);
                }
            }
            Op::Argmax { .. } => {
                b.add_op_local(op_idx, "argmax_part", 512 * 4);
            }
            Op::ArgmaxProb { .. } => {
                b.add_op_local(op_idx, "argmax_prob_part", 768 * 4);
            }
            Op::MoeRoute {
                router_x,
                ne,
                n_expert,
                n_used,
                dst_scores,
                ..
            } => {
                if dst_scores.is_none() {
                    let (ne, n_expert, n_used) =
                        (*ne as usize, *n_expert as usize, *n_used as usize);
                    let rows = graph.desc(*router_x).numel() / ne.max(1);
                    b.add_op_local(op_idx, "moe_route_logits", rows * n_expert * 4);
                    b.add_op_local(op_idx, "moe_route_wts", rows * n_used * 4);
                }
            }
            Op::MoeFfn { .. } => {
                collect_moe_ffn(
                    &mut b,
                    env,
                    graph,
                    fused_add,
                    op_idx,
                    op,
                    memo_prev,
                    &is_paged_moe,
                    &is_streamed_linear,
                );
            }
            Op::DeltaNet {
                rows,
                n_vhead,
                n_khead,
                head_k,
                head_v,
                ..
            } => {
                let (rows, nv, nk, kd, vd) = (
                    *rows as usize,
                    *n_vhead as usize,
                    *n_khead as usize,
                    *head_k as usize,
                    *head_v as usize,
                );
                if kd <= super::lower::recurrent::DN_MAX_KD {
                    let route = deltanet_route(
                        env.tuning.deltanet_prefill,
                        rows,
                        kd,
                        vd,
                        env.caps.f16_coopmat(),
                    );
                    match route {
                        DeltaNetRoute::Seq => {
                            b.add_op_local(op_idx, "deltanet_kn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_qn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_bet", rows * nv * 4);
                            b.add_op_local(op_idx, "deltanet_dec", rows * nv * 4);
                        }
                        DeltaNetRoute::ChunkedSplit
                            if kd.is_multiple_of(super::lower::recurrent::DN_PREP_KSTEP) =>
                        {
                            let nchunk = rows.div_ceil(32);
                            b.add_op_local(op_idx, "deltanet_kn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_qn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_dk", nchunk * nk * 1024 * 4);
                            b.add_op_local(op_idx, "deltanet_dq", nchunk * nk * 1024 * 4);
                            b.add_op_local(op_idx, "deltanet_bg", nchunk * nv * 32 * 4);
                            b.add_op_local(op_idx, "deltanet_gg", nchunk * nv * 32 * 4);
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }

    ExtraScratchPlan {
        extra: b.extra,
        planned: b.planned,
    }
}

#[derive(Clone)]
struct ActiveMemo {
    key: (TensorId, usize, usize, &'static str),
    slots: Vec<(&'static str, usize, usize)>,
}

struct ScratchBuilder {
    extra: Vec<ExtraScratch>,
    planned: HashMap<(usize, &'static str, usize), usize>,
    active_memo: Option<ActiveMemo>,
}

impl ScratchBuilder {
    fn new() -> Self {
        Self {
            extra: Vec::new(),
            planned: HashMap::new(),
            active_memo: None,
        }
    }

    fn add_op_local(&mut self, op_idx: usize, tag: &'static str, bytes: usize) {
        self.add_op_span(op_idx, op_idx, tag, bytes);
    }

    fn add_op_span(&mut self, first_op: usize, last_op: usize, tag: &'static str, bytes: usize) {
        let aligned = bytes.max(4).next_multiple_of(4);
        if crate::buffer::check_bindable_size(aligned).is_err() {
            return;
        }
        if self.planned.contains_key(&(first_op, tag, aligned)) {
            return;
        }
        let id = self.extra.len();
        self.extra.push(ExtraScratch {
            id: id as u32,
            size: aligned,
            first_op,
            last_op,
        });
        self.planned.insert((first_op, tag, aligned), id);
    }

    fn add_q8_unmemoized(
        &mut self,
        op_idx: usize,
        m: usize,
        in_f: usize,
        tags: (&'static str, &'static str, &'static str),
    ) {
        let nblk = in_f / 32;
        self.add_op_local(op_idx, tags.0, m * in_f);
        self.add_op_local(op_idx, tags.1, m * nblk * 2);
        self.add_op_local(op_idx, tags.2, m * nblk * 2);
    }

    fn use_memo(
        &mut self,
        op_idx: usize,
        memo_prev: Option<ActiveMemo>,
        key: (TensorId, usize, usize, &'static str),
        specs: &[(&'static str, usize)],
    ) {
        if let Some(prev) = memo_prev
            && prev.key == key
        {
            for &(tag, aligned, extra_idx) in &prev.slots {
                self.extra[extra_idx].last_op = self.extra[extra_idx].last_op.max(op_idx);
                self.planned.insert((op_idx, tag, aligned), extra_idx);
            }
            self.active_memo = Some(prev);
            return;
        }
        let mut slots = Vec::with_capacity(specs.len());
        for &(tag, bytes) in specs {
            let aligned = bytes.max(4).next_multiple_of(4);
            if crate::buffer::check_bindable_size(aligned).is_err() {
                continue;
            }
            let id = self.extra.len();
            self.extra.push(ExtraScratch {
                id: id as u32,
                size: aligned,
                first_op: op_idx,
                last_op: op_idx,
            });
            self.planned.insert((op_idx, tag, aligned), id);
            slots.push((tag, aligned, id));
        }
        self.active_memo = Some(ActiveMemo { key, slots });
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "op index, prior memo state, activation key, and pool/memo tags"
    )]
    fn use_q8_memo(
        &mut self,
        op_idx: usize,
        memo_prev: Option<ActiveMemo>,
        tid: TensorId,
        m: usize,
        in_f: usize,
        tags: (&'static str, &'static str, &'static str),
        memo_tag: &'static str,
    ) {
        let nblk = in_f / 32;
        let specs = [
            (tags.0, m * in_f),
            (tags.1, m * nblk * 2),
            (tags.2, m * nblk * 2),
        ];
        self.use_memo(op_idx, memo_prev, (tid, m, in_f, memo_tag), &specs);
    }

    fn use_q8_consumer_memo(
        &mut self,
        op_idx: usize,
        tid: TensorId,
        m: usize,
        in_f: usize,
        consumer: Q8Consumer,
    ) {
        let nblk = in_f / 32;
        let r = consumer.alloc_rows;
        let specs = [
            (consumer.tags.0, r * in_f),
            (consumer.tags.1, r * nblk * 2),
            (consumer.tags.2, r * nblk * 2),
        ];
        self.use_memo(op_idx, None, (tid, m, in_f, consumer.memo_tag), &specs);
    }
}

fn folds_e2b_gate(
    graph: &Graph,
    op_idx: usize,
    op: &Op,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) -> bool {
    let Op::Linear { weight, dst, m, .. } = op else {
        return false;
    };
    if is_streamed_linear(*weight)
        || graph.desc(*weight).dtype != infr_core::DType::F32
        || *m > 4
        || op_idx + 1 >= graph.ops.len()
    {
        return false;
    }
    matches!(
        &graph.ops[op_idx + 1],
        Op::GatedAct {
            gate,
            dst: g_dst,
            act: Activation::Gelu,
            up_stride,
            ..
        } if gate == dst && g_dst == dst && *up_stride != 0
    )
}

fn next_linear_uses_decode_q8(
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
fn next_linear_q8_consumer(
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
fn collect_q8_producer(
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
            let width_ok = if rows_n == 1 {
                let single_pass_wg = (dim_n <= 256 && env.add_rmsnorm_q8_ok)
                    || (env.tuning.rmsnorm_wide && env.add_rmsnorm_wide_q8_ok);
                dim_n <= env.tuning.rmsnorm_fuse_q8_max_dim && single_pass_wg
            } else {
                env.add_rmsnorm_q8_ok
            };
            if rows_n > 0
                && dim_n > 0
                && dim_n.is_multiple_of(32)
                && env.tuning.rmsnorm_fuse_q8
                && width_ok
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
            let width_ok = if rows_n == 1 {
                let single_pass_wg =
                    dim_n <= 256 || (env.tuning.rmsnorm_wide && env.rmsnorm_wide_q8_ok);
                dim_n <= env.tuning.rmsnorm_fuse_q8_max_dim && single_pass_wg
            } else {
                env.rmsnorm_q8_ok
            };
            if rows_n > 0
                && dim_n > 0
                && dim_n.is_multiple_of(32)
                && env.tuning.rmsnorm_fuse_q8
                && width_ok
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
                && (rows_n > 1 || head_dim_n <= env.tuning.rmsnorm_fuse_q8_max_dim)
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
                Activation::Silu => {
                    *up_off == 0 && *up_stride == 0 && *gate_stride == 0 && *gate_block_width == 0
                }
                Activation::Sigmoid => swiglu_clamp.is_none() && *up_off == 0 && *up_stride == 0,
                Activation::Gelu => swiglu_clamp.is_none(),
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
            if matches!(act, Activation::Silu | Activation::Gelu)
                && rows_n > 0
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
            {
                b.use_q8_consumer_memo(op_idx, *dst, rows_n, cc, consumer);
            }
        }
        _ => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "op context plus memo state and streamed-weight predicate"
)]
fn collect_linear(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    op_idx: usize,
    op: &Op,
    memo_prev: Option<ActiveMemo>,
    is_streamed_linear: &impl Fn(TensorId) -> bool,
) {
    let Op::Linear {
        x,
        weight,
        m,
        in_f,
        out_f,
        w_off,
        ..
    } = op
    else {
        return;
    };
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
            if splits > 1 {
                b.add_op_local(op_idx, "exl3_part", splits * m * out_f * 4);
            }
        } else {
            collect_float_linear(
                b,
                env,
                graph,
                op_idx,
                infr_core::DType::F16,
                0,
                m,
                in_f,
                out_f,
                env.tuning.exl3_prefill_coopmat,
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
        collect_float_linear(b, env, graph, op_idx, dt, w_off, m, in_f, out_f, true);
        return;
    }

    collect_quant_linear(
        b, env, graph, op_idx, dt, !streamed, *x, m, in_f, out_f, w_off, memo_prev,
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
    w_off: usize,
    m: usize,
    in_f: usize,
    out_f: usize,
    coopmat: bool,
) {
    let is_f16 = dt == infr_core::DType::F16;
    if is_f16 && w_off != 0 {
        return;
    }
    if is_f16 && f16_native_gemv_choice(env.caps, env.vk, env.tuning, m, in_f, out_f, 0).is_some() {
        return;
    }
    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let route_caps = gemm_route_caps(
        env.caps,
        dt,
        env.tuning.gemm_float_coopmat,
        env.tuning.gemm_quant_coopmat,
        coopmat,
    );
    let is_gemm = is_f16 && gemm_ok && route_caps.is_none() && env.caps.f16_coopmat();
    if is_gemm && !crate::recorder::bda_weight_breaches(dt, in_f, out_f, env.vk) {
        let splits = split_k_plan_for(env.tuning, env.caps.compute_units, m, in_f, out_f);
        if splits > 1
            && in_f.is_multiple_of(64)
            && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some()
            && env.vk.gemm_warp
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
        b.use_q8_memo(op_idx, memo_prev, x, m, in_f, Q8_TAGS_VERIFY, "mmvr");
        return;
    }

    let gemm_ok = m > 1 && out_f.is_multiple_of(64) && in_f.is_multiple_of(32);
    let cm8_ok = gemm_ok
        && resident_buf
        && env.caps.f16_coopmat_8x8()
        && out_f.is_multiple_of(128)
        && in_f.is_multiple_of(64)
        && crate::kernels::native_gemm_warp_cm8_build_spv(dt).is_some();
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

    // 4. Coopmat tiled GEMM (`coopmat_gemm`).
    if is_gemm {
        collect_coopmat_gemm(
            b,
            env,
            op_idx,
            dt,
            resident_buf,
            cm8_ok,
            x,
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
        let mw = !moe_float && mmv_mw_choice(env.caps, env.vk, env.tuning, dt, in_f, out_f, false);
        if mw {
            let fuseq = env.tuning.mmv_mw_fuse_quant
                && crate::recorder::mmv_mrow_fuseq_variant(
                    env.vk,
                    dt,
                    in_f,
                    false,
                    crate::recorder::MmvO4::of(env.tuning),
                )
                .is_some();
            if !fuseq {
                b.use_q8_memo(op_idx, memo_prev, x, 1, in_f, Q8_TAGS_DECODE, "mmv");
            }
        } else if mmv_decode_enabled(env.vk)
            && env.tuning.mmv_decode_enabled
            && env.caps.i8_dot
            && in_f.is_multiple_of(32)
            && in_f * out_f >= MMV_MIN_ELEMS
            && crate::kernels::native_mmv_kernel_name(dt, false).is_some()
        {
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
    m: usize,
    in_f: usize,
    out_f: usize,
    w_off: usize,
    memo_prev: Option<ActiveMemo>,
) {
    let warp_ok = out_f.is_multiple_of(128)
        && crate::kernels::native_gemm_warp_kernel_name(dt).is_some()
        && env.vk.gemm_warp;
    let f8_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
    let f8_narrow = !f8_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
    let f8cm_ok = matches!(dt, infr_core::DType::Q8_0)
        && env.caps.f8_coopmat()
        && (f8_wide || f8_narrow)
        && env.tuning.gemm_f8cm_enabled;
    let i8cm_ok = matches!(dt, infr_core::DType::Q8_0) && env.i8_coopmat_ready;
    let bf16cm_wide = out_f.is_multiple_of(256) && in_f.is_multiple_of(32);
    let bf16cm_narrow = !bf16cm_wide && out_f.is_multiple_of(128) && in_f.is_multiple_of(64);
    let bf16cm_ok = matches!(dt, infr_core::DType::Bf16)
        && env.caps.bf16_coopmat()
        && (bf16cm_wide || bf16cm_narrow)
        && env.tuning.gemm_bf16cm_enabled;
    let i8cm_kq_tile = if env.i8cm_kq_ready {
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
    if matches!(dt, infr_core::DType::Q4K) && !warp_ok && env.caps.i8_dot && env.tuning.gemm_mmq {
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
        && out_f.is_multiple_of(128)
        && k64
        && crate::kernels::native_gemm_warp_ag_kernel_name(dt).is_some()
        && env.vk.gemm_warp;
    let mpad = m.div_ceil(64) * 64;
    if use_ag {
        b.add_op_local(op_idx, "lin_a16", mpad * in_f * 2);
    }
    let splits = split_k_plan_for(env.tuning, env.caps.compute_units, m, in_f, out_f);
    if splits > 1 && k64 && crate::kernels::native_gemm_warp_sk_kernel_name(dt).is_some() {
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
            let mmq_lo = crate::kernels::native_gemm_mmq_lo_spv(dt).is_some();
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

fn collect_attention(
    b: &mut ScratchBuilder,
    env: ArenaScratchEnv<'_>,
    graph: &Graph,
    fused_add: &HashMap<usize, (TensorId, TensorId)>,
    is_dynamic: bool,
    op_idx: usize,
    op: &Op,
) {
    let Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        scale,
        mask,
        pos,
        sinks,
        key_bias,
        comp,
    } = op
    else {
        return;
    };
    let (rows, kv_len, nh, nkv, hd, pos) = (
        *rows as usize,
        *kv_len as usize,
        *n_head as usize,
        *n_kv as usize,
        *head_dim as usize,
        *pos as usize,
    );
    if hd > crate::recorder::ATTN_KV_MAX_HD
        || comp.is_some()
        || sinks.is_some()
        || key_bias.is_some()
    {
        return;
    }
    let k_q8 = matches!(graph.desc(*k_cache).dtype, infr_core::DType::Q8_0);
    let v_q8 = matches!(graph.desc(*v_cache).dtype, infr_core::DType::Q8_0);
    let cap = graph.desc(*k_cache).numel();
    let att_cap_rows = cap / (nkv * hd).max(1);
    let fuse_q8 = rows == 1
        && hd > 0
        && hd.is_multiple_of(32)
        && graph.desc(*dst).dtype == infr_core::DType::F32
        && next_linear_uses_decode_q8(env, graph, fused_add, op_idx, *dst, nh * hd);
    let a = AttnCall {
        q,
        k_cache,
        v_cache,
        dst,
        rows,
        kv_len,
        nh,
        nkv,
        hd,
        pos,
        scale,
        mask,
        k_q8,
        v_q8,
        cap,
        att_cap_rows,
        fuse_q8,
    };
    let aenv = env.attn_env();
    if is_dynamic {
        let route = attn_route::replay_with(aenv, graph, &a);
        if route.split && fuse_q8 {
            b.use_q8_memo(op_idx, None, *dst, 1, nh * hd, Q8_TAGS_DECODE, "mmv");
        }
        return;
    }
    let route = attn_route::static_route_with(aenv, graph, &a);
    if route.deq_k {
        b.add_op_local(op_idx, "kvdeq_k", route.ne * 2);
    }
    if route.deq_v && !(k_cache == v_cache && route.deq_k) {
        b.add_op_local(op_idx, "kvdeq_v", route.ne * 2);
    }
    match route.tier {
        attn_route::Tier::Flash(flash) => {
            let mpad = rows.div_ceil(64) * 64;
            let kv_bda_active = flash.kv_coopmat_bda && !route.deq_k && !route.deq_v;
            let partials = flash
                .flash_fold
                .filter(|_| {
                    matches!(flash.flash_stage, crate::recorder::FlashStage::Off) && !kv_bda_active
                })
                .map_or(
                    crate::tuning::ATTN_PREFILL_MAX_SPLITS as usize,
                    |(_, n_splits)| n_splits as usize,
                );
            b.add_op_local(op_idx, "flash_po", partials * mpad * nh * hd * 4);
            b.add_op_local(op_idx, "flash_pm", partials * mpad * nh * 4);
            b.add_op_local(op_idx, "flash_pl", partials * mpad * nh * 4);
        }
        attn_route::Tier::Nonfa { nonfa_f16 } => {
            let score_bytes = if nonfa_f16 { 2 } else { 4 };
            let (s_bytes, pv_bytes) = nonfa_scratch_bytes(nh, rows, kv_len, hd, score_bytes);
            b.add_op_local(op_idx, "nonfa_s", s_bytes);
            b.add_op_local(op_idx, "nonfa_pv", pv_bytes);
        }
        attn_route::Tier::SplitK(split) => {
            let n_chunks = split.span.div_ceil(split.chunk);
            b.add_op_local(op_idx, "split_pm", rows * nh * n_chunks * 4);
            b.add_op_local(op_idx, "split_pl", rows * nh * n_chunks * 4);
            b.add_op_local(op_idx, "split_pacc", rows * nh * n_chunks * hd * 4);
            if fuse_q8 {
                b.use_q8_memo(op_idx, None, *dst, 1, nh * hd, Q8_TAGS_DECODE, "mmv");
            }
        }
        attn_route::Tier::Unserved | attn_route::Tier::NcFa | attn_route::Tier::Scalar => {}
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "scratch builder, environment, graph, fusion map, op identity, paging/residency predicates and prior memo state"
)]
fn collect_moe_ffn(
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
        ne,
        n_expert,
        n_used,
        n_ff_exp,
        act,
        ep_band,
        ..
    } = op
    else {
        return;
    };
    if *act == Activation::ReluSquared {
        return;
    }
    let (ne, n_expert, n_used, nff) = (
        *ne as usize,
        *n_expert as usize,
        *n_used as usize,
        *n_ff_exp as usize,
    );
    let n_expert_local = ep_band.map_or(n_expert, |(_, nl)| nl as usize);
    let rows = graph.desc(*x).numel() / ne.max(1);
    let gu_width = if *fused_gate_up { 2 * nff } else { nff };
    let (gdt, udt, ddt) = (
        graph.desc(*gate_exps).dtype,
        graph.desc(*up_exps).dtype,
        graph.desc(*down_exps).dtype,
    );
    let n_slots = rows * n_used;

    if is_paged_moe(*gate_exps) {
        // Note: `"moe_paged_ids"` is host-visible `BufferUsage::Staging` and intentionally
        // stays in `ScratchPool::fallback` (never placed in the device-local arena).
        b.add_op_local(op_idx, "moe_paged_logits", rows * n_expert * 4);
        b.add_op_local(op_idx, "moe_paged_wts", n_slots * 4);
        let act_ok = if *fused_gate_up {
            matches!(act, Activation::Silu | Activation::Gelu)
        } else {
            matches!(act, Activation::Silu)
        };
        if rows > env.tuning.moe_small_m
            && env.caps.i8_dot
            && env.tuning.moe_int8_experts
            && act_ok
            && infr_core::tensor::moe_paged_mmq_ok(gdt)
            && infr_core::tensor::moe_paged_mmq_ok(udt)
            && infr_core::tensor::moe_paged_mmq_ok(ddt)
            && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
        {
            let n_pairs = n_slots;
            let npad = n_pairs.div_ceil(64) * 64 + 64;
            b.add_op_local(op_idx, "moe_pgb_counts", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_offsets", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_fill", n_expert * 4);
            b.add_op_local(op_idx, "moe_pgb_brows", n_pairs * 4);
            b.add_op_local(op_idx, "moe_pgb_bwts", n_pairs * 4);
            b.add_op_local(op_idx, "moe_pgb_ipos", n_pairs * 4);
            b.add_op_local(op_idx, "moe_pgb_qa", npad * ne);
            b.add_op_local(op_idx, "moe_pgb_qda", npad * (ne / 32) * 2);
            b.add_op_local(op_idx, "moe_pgb_qsa", npad * (ne / 32) * 2);
            b.add_op_local(op_idx, "moe_pgb_ge", npad * gu_width * 4);
            if !*fused_gate_up {
                b.add_op_local(op_idx, "moe_pgb_ue", npad * nff * 4);
            }
            b.add_op_local(op_idx, "moe_pgb_ae", npad * nff * 4);
            b.add_op_local(op_idx, "moe_pgb_dqa", npad * nff);
            b.add_op_local(op_idx, "moe_pgb_dda", npad * (nff / 32) * 2);
            b.add_op_local(op_idx, "moe_pgb_dsa", npad * (nff / 32) * 2);
            b.add_op_local(op_idx, "moe_pgb_ye", npad * ne * 4);
        } else {
            b.add_op_local(op_idx, "moe_paged_g", n_slots * gu_width * 4);
            if !*fused_gate_up {
                b.add_op_local(op_idx, "moe_paged_u", n_slots * nff * 4);
            }
            b.add_op_local(op_idx, "moe_paged_a", n_slots * nff * 4);
            b.add_op_local(op_idx, "moe_paged_y", n_slots * ne * 4);
        }
        return;
    }

    // Resident `Op::MoeFfn`: batched vs small_m.
    if rows > env.tuning.moe_small_m
        && env.caps.i8_dot
        && env.tuning.moe_int8_experts
        && infr_core::tensor::moe_expert_gemm_widths_ok(gu_width, ne)
    {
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
        b.add_op_local(op_idx, "moe_qa", npad * ne);
        b.add_op_local(op_idx, "moe_qda", npad * (ne / 32) * 2);
        b.add_op_local(op_idx, "moe_qsa", npad * (ne / 32) * 2);
        b.add_op_local(op_idx, "moe_ge", npad * gu_width * 4);
        if !*fused_gate_up {
            b.add_op_local(op_idx, "moe_ue", npad * nff * 4);
        }
        b.add_op_local(op_idx, "moe_ae", npad * nff * 4);
        b.add_op_local(op_idx, "moe_dqa", npad * nff);
        b.add_op_local(op_idx, "moe_dda", npad * (nff / 32) * 2);
        b.add_op_local(op_idx, "moe_dsa", npad * (nff / 32) * 2);
        b.add_op_local(op_idx, "moe_ye", npad * ne * 4);
        let hi = env.tuning.quant_q8_experts_hi;
        if hi
            && crate::recorder::moe_mmq_hi_ok(gdt)
            && (*fused_gate_up || crate::recorder::moe_mmq_hi_ok(udt))
        {
            b.add_op_local(op_idx, "moe_qha", npad * (ne / 32) * 8);
        }
        if hi && crate::recorder::moe_mmq_hi_ok(ddt) {
            b.add_op_local(op_idx, "moe_dha", npad * (nff / 32) * 8);
        }
    } else if env.vk.moe_sm_pool {
        b.add_op_local(op_idx, "moe_sm_logits", rows * n_expert * 4);
        b.add_op_local(op_idx, "moe_sm_ids", n_slots * 4);
        b.add_op_local(op_idx, "moe_sm_wts", n_slots * 4);
        if *fused_gate_up {
            b.add_op_local(op_idx, "moe_sm_gu", n_slots * 2 * nff * 4);
        } else {
            b.add_op_local(op_idx, "moe_sm_g", n_slots * nff * 4);
            b.add_op_local(op_idx, "moe_sm_u", n_slots * nff * 4);
        }
        b.add_op_local(op_idx, "moe_sm_a", n_slots * nff * 4);
        b.add_op_local(op_idx, "moe_sm_y", n_slots * ne * 4);
        let (gu_int8, down_int8) = super::lower::moe::small_m_int8_roles(
            rows,
            env.caps,
            env.tuning.moe_int8_experts,
            *fused_gate_up,
            gdt,
            udt,
            ddt,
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
