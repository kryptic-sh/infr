//! Op-internal scratch collector for the planned activation arena.
//!
//! Walks the live ops of a [`Graph`] before arena planning, predicts the `ScratchPool`
//! allocations each op will make (mirroring `mmv_memo` + `preserves_mmv_memo` chains so a
//! memoized activation buffer spans `[producer_op, last_consumer_op]` in one slot), and returns
//! the [`ExtraScratch`] intervals plus the `(op_idx, tag, aligned_bytes) -> slot_idx` lookup
//! table that [`ScratchPool`] consults during lowering. Any request omitted or whose route later
//! diverges falls back cleanly to [`ScratchPool`]'s on-demand `fallback` map.

mod attention;
mod builder;
mod linear;
mod moe;
mod q8_producer;

use super::lower::attention::route as attn_route;
use super::*;
use attention::collect_attention;
use builder::{ActiveMemo, ScratchBuilder};
use infr_core::graph::ExtraScratch;
use linear::collect_linear;
use moe::collect_moe_ffn;
use q8_producer::{collect_q8_producer, next_linear_q8_consumer, next_linear_uses_decode_q8};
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
    pub(super) deltanet_q8_ok: bool,
    pub(super) deltanet_q8_512_ok: bool,
}

impl<'a> ArenaScratchEnv<'a> {
    pub(super) fn of(be_: &'a VulkanBackend) -> Self {
        let pinned32 = crate::spec::Shape::Pinned(32);
        let max_x = be_.kernel_limits().workgroup_count[0];
        #[cfg(test)]
        let max_x = crate::TEST_PLAN_MAX_X
            .with(std::cell::Cell::get)
            .unwrap_or(max_x);
        Self {
            caps: be_.caps(),
            vk: &be_.cfg().kernels.vulkan,
            tuning: be_.tuning(),
            max_shared: be_.max_shared_memory_bytes(),
            max_x,
            i8_coopmat_ready: be_.i8_coopmat_ready(),
            i8cm_kq_ready: be_.i8cm_kq_ready(),
            rmsnorm_q8_ok: be_.admits(crate::kernels::rmsnorm_q8_spv(), pinned32),
            rmsnorm_wide_q8_ok: be_.admits(crate::kernels::rmsnorm_wide_q8_spv(), pinned32),
            rmsnorm_gate_q8_ok: be_.admits(crate::kernels::rmsnorm_gate_q8_spv(), pinned32),
            add_rmsnorm_q8_ok: be_.admits(crate::kernels::add_rmsnorm_q8_spv(), pinned32),
            add_rmsnorm_wide_q8_ok: be_.admits(crate::kernels::add_rmsnorm_wide_q8_spv(), pinned32),
            hadamard_q8_ok: be_.admits(crate::kernels::hadamard_q8_spv(), pinned32),
            hadamard_narrow_q8_ok: be_.admits(crate::kernels::hadamard_narrow_q8_spv(), pinned32),
            hadamard_s512_q8_ok: be_.shared.subgroup_shuffle
                && be_.admits(crate::kernels::hadamard_s512_q8_spv(), pinned32),
            hadamard_s1024_q8_ok: be_.shared.subgroup_shuffle
                && be_.admits(crate::kernels::hadamard_s1024_q8_spv(), pinned32),
            deltanet_q8_ok: be_.admits(crate::kernels::deltanet_q8_spv(), pinned32),
            deltanet_q8_512_ok: be_.admits(crate::kernels::deltanet_decode_q8_spv(), pinned32),
        }
    }

    fn attn_env(self) -> attn_route::AttnRouteEnv<'a> {
        attn_route::AttnRouteEnv {
            caps: self.caps,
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

/// Whether a fused Q8 norm (`rmsnorm_q8` or `add_rmsnorm_q8`) has a non-looping kernel build
/// admitted for `(rows, dim)`: multi-row batches take the 256-thread build; at `rows == 1`,
/// `Recorder::rmsnorm_q8` / `Recorder::add_rmsnorm_q8` select the 1024-thread wide build only when
/// `rmsnorm.wide` is enabled and `dim >= rmsnorm.wide_min_dim`, so narrower rows keep the narrow
/// build only up to `dim <= 256`.
pub(in crate::adapter) fn rmsnorm_q8_kernel_ok(
    tuning: &crate::tuning::Tuning,
    rows: usize,
    dim: usize,
    q8_ok: bool,
    wide_q8_ok: bool,
) -> bool {
    if rows == 1 {
        if tuning.rmsnorm_wide && dim >= tuning.rmsnorm_wide_min_dim {
            wide_q8_ok
        } else {
            dim <= 256 && q8_ok
        }
    } else {
        q8_ok
    }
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
            | Op::ShortConv { .. }
            | Op::Xielu { .. }
            | Op::Gelu { .. }
            | Op::GeluErf { .. } => {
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
                    folds,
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
            Op::Mla {
                k_cache,
                wk_b,
                wv_b,
                rows,
                kv_len,
                n_head,
                kv_lora_rank,
                qk_nope_dim,
                qk_rope_dim,
                v_head_dim,
                mask,
                key_bias,
                sinks,
                ..
            } => {
                if *kv_lora_rank + *qk_rope_dim <= super::lower::attention_mla::MLA_MAX_KEY_LEN
                    && *kv_lora_rank <= super::lower::attention_mla::MLA_MAX_KV_LORA_RANK
                    && super::lower::attention_mla::mla_uses_three_step(
                        env.tuning,
                        env.caps,
                        env.max_x,
                        graph.desc(*wk_b).dtype,
                        graph.desc(*wv_b).dtype,
                        *rows,
                        *n_head,
                        *kv_lora_rank,
                        *qk_nope_dim,
                        *v_head_dim,
                    )
                {
                    let key_len = (*kv_lora_rank + *qk_rope_dim) as usize;
                    let cache_cap_rows = (graph.desc(*k_cache).numel() / key_len.max(1)) as u32;
                    b.add_op_local(
                        op_idx,
                        "mla_q_abs",
                        (*rows as usize) * (*n_head as usize) * key_len * 4,
                    );
                    if let Some(fc) = super::lower::attention_mla::mla_uses_flash_core(
                        env.tuning,
                        env.caps,
                        env.max_shared,
                        env.max_x,
                        *rows,
                        *kv_len,
                        *n_head,
                        *kv_lora_rank,
                        *qk_rope_dim,
                        cache_cap_rows,
                        mask,
                        key_bias.is_some(),
                        sinks.is_some(),
                    ) {
                        let lat_rows = fc.lat_rows(*rows);
                        let n_splits = fc.n_splits;
                        b.add_op_local(
                            op_idx,
                            "mla_lat_out",
                            lat_rows * (*n_head as usize) * (*kv_lora_rank as usize) * 4,
                        );
                        b.add_op_local(
                            op_idx,
                            "mla_q_abs_f16",
                            lat_rows * (*n_head as usize) * key_len * 2,
                        );
                        b.add_op_local(
                            op_idx,
                            "mla_flash_pm",
                            (n_splits as usize) * lat_rows * (*n_head as usize) * 4,
                        );
                        b.add_op_local(
                            op_idx,
                            "mla_flash_pl",
                            (n_splits as usize) * lat_rows * (*n_head as usize) * 4,
                        );
                        if n_splits > 1 {
                            b.add_op_local(
                                op_idx,
                                "mla_flash_po",
                                (n_splits as usize)
                                    * lat_rows
                                    * (*n_head as usize)
                                    * (*kv_lora_rank as usize)
                                    * 4,
                            );
                        }
                    } else if super::lower::attention_mla::mla_uses_nc_fa_core(
                        env.tuning,
                        env.caps,
                        env.max_shared,
                        env.max_x,
                        *rows,
                        *kv_len,
                        *n_head,
                        *kv_lora_rank,
                        *qk_rope_dim,
                        cache_cap_rows,
                        mask,
                        key_bias.is_some(),
                        sinks.is_some(),
                    ) {
                        b.add_op_local(
                            op_idx,
                            "mla_lat_out",
                            (*rows as usize) * (*n_head as usize) * (*kv_lora_rank as usize) * 4,
                        );
                        b.add_op_local(
                            op_idx,
                            "mla_q_abs_f16",
                            (*rows as usize) * (*n_head as usize) * key_len * 2,
                        );
                    } else {
                        b.add_op_local(
                            op_idx,
                            "mla_lat_out",
                            (*rows as usize) * (*n_head as usize) * (*kv_lora_rank as usize) * 4,
                        );
                    }
                }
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
            Op::LightningIndexerCand {
                rows,
                kv_len,
                head_dim,
                top_k,
                cand_block_size,
                cand_top_k,
                cand_dst,
                ..
            } => {
                if *kv_len > 0
                    && *top_k > 0
                    && top_k <= kv_len
                    && head_dim.is_multiple_of(2)
                    && *cand_block_size > 0
                    && *cand_top_k > 0
                {
                    b.add_op_local(
                        op_idx,
                        "lidx_scores",
                        (*rows as usize) * (*kv_len as usize) * 4,
                    );
                    if cand_dst.is_some() {
                        let n_blk = kv_len.div_ceil(*cand_block_size) as usize;
                        b.add_op_local(op_idx, "lidx_cand_bmax", (*rows as usize) * n_blk * 4);
                    }
                }
            }
            Op::MsaIndexer {
                k_cache,
                rows,
                kv_len,
                n_head,
                head_dim,
                block_size,
                top_k,
                ..
            } => {
                if *rows > 0
                    && *kv_len > 0
                    && *n_head > 0
                    && *head_dim > 0
                    && head_dim.is_multiple_of(2)
                    && *block_size > 0
                    && *top_k > 0
                {
                    if graph.desc(*k_cache).dtype != infr_core::DType::F16 {
                        b.add_op_local(
                            op_idx,
                            "msa_idx_kdeq",
                            (*kv_len as usize) * (*head_dim as usize) * 2,
                        );
                    }
                    let n_blk = kv_len.div_ceil(*block_size) as usize;
                    b.add_op_local(
                        op_idx,
                        "msa_idx_bmax",
                        (*rows as usize) * (*n_head as usize) * n_blk * 4,
                    );
                }
            }
            Op::MsaAttention {
                q,
                k_cache,
                v_cache,
                rows,
                kv_len,
                n_head,
                n_kv,
                head_dim,
                block_size,
                top_k,
                ..
            } => {
                if *rows > 0
                    && *kv_len > 0
                    && *n_head > 0
                    && *n_kv > 0
                    && *head_dim > 0
                    && head_dim.is_multiple_of(2)
                    && *block_size > 0
                    && *top_k > 0
                {
                    if graph.desc(*q).dtype == infr_core::DType::F32 {
                        b.add_op_local(
                            op_idx,
                            "msa_attn_q16",
                            (*rows as usize) * (*n_head as usize) * (*head_dim as usize) * 2,
                        );
                    }
                    let kv_ne = (*kv_len as usize) * (*n_kv as usize) * (*head_dim as usize);
                    if graph.desc(*k_cache).dtype != infr_core::DType::F16 {
                        b.add_op_local(op_idx, "msa_attn_kdeq", kv_ne * 2);
                    }
                    if graph.desc(*v_cache).dtype != infr_core::DType::F16 && v_cache != k_cache {
                        b.add_op_local(op_idx, "msa_attn_vdeq", kv_ne * 2);
                    }
                }
            }
            Op::IndexPoolSelect {
                rows,
                n_pool,
                kpool,
                n_head,
                head_dim,
                kv_len,
                n_top_pool,
                ..
            } => {
                if *rows > 0
                    && *n_pool > 0
                    && *kpool > 0
                    && *n_head > 0
                    && *head_dim > 0
                    && *kv_len > 0
                    && *n_top_pool > 0
                    && n_top_pool <= n_pool
                    && let Some(bytes) = (*rows as usize)
                        .checked_mul(*n_pool as usize)
                        .and_then(|n| n.checked_mul(4))
                {
                    b.add_op_local(op_idx, "index_pool_scores", bytes);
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
                ..
            } => {
                let (ne, n_expert, n_used) = (*ne as usize, *n_expert as usize, *n_used as usize);
                let rows = graph.desc(*router_x).numel() / ne.max(1);
                b.add_op_local(op_idx, "moe_route_logits", rows * n_expert * 4);
                b.add_op_local(op_idx, "moe_route_wts", rows * n_used * 4);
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
                    let route = deltanet_route(env.tuning.deltanet_prefill, rows, kd, vd);
                    match route {
                        DeltaNetRoute::Seq => {
                            b.add_op_local(op_idx, "deltanet_kn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_qn", rows * nk * kd * 4);
                            b.add_op_local(op_idx, "deltanet_bet", rows * nv * 4);
                            b.add_op_local(op_idx, "deltanet_dec", rows * nv * 4);
                        }
                        DeltaNetRoute::ChunkedSplit => {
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
            }
            Op::Kda {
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
                if kd <= super::lower::recurrent::DN_MAX_KD
                    && kda_route(env.tuning.deltanet_prefill, rows, kd, vd) == KdaRoute::Seq
                {
                    b.add_op_local(op_idx, "kda_kn", rows * nk * kd * 4);
                    b.add_op_local(op_idx, "kda_qn", rows * nk * kd * 4);
                    b.add_op_local(op_idx, "kda_bet", rows * nv * 4);
                    b.add_op_local(op_idx, "kda_dec", rows * nv * kd * 4);
                }
            }
            _ => {}
        }
    }

    // A fused dispatch writes the outputs of the ops it absorbed, which the arena books only from
    // those ops on: keep its scratch live through them, so the two never share bytes. The EXL3
    // folds are not in `skip_op` and book their own span, which also reaches back to the forward
    // rotation's input (`collect_linear`).
    //
    // Not every skipped op is its predecessor's: the `Copy` a V-norm KV write folds and the first
    // `CopyStrided` of an MLA key write are done by the anchor after them, and nothing writes
    // their `dst`. Scratch of the op ahead of them is held one op longer than it needs, which is
    // safe.
    for e in &mut b.extra {
        while skip_op.contains(&(e.last_op + 1)) {
            e.last_op += 1;
        }
    }

    ExtraScratchPlan {
        extra: b.extra,
        planned: b.planned,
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

/// Result of [`collect_fixture_extra_scratch`] for CPU-only arena sizing tests.
#[doc(hidden)]
pub struct FixtureExtraScratch {
    pub extra: Vec<ExtraScratch>,
    pub pooled_bytes: usize,
    pub has_attn_split_k: bool,
    op_last_ops: Vec<(usize, usize)>,
}

impl FixtureExtraScratch {
    /// Whether any planned scratch used at `op_idx` remains live through at least `op_idx + 1`.
    pub fn op_scratch_reaches_next(&self, op_idx: usize) -> bool {
        self.op_last_ops
            .iter()
            .any(|&(op, last)| op == op_idx && last > op_idx)
    }
}

/// `(id, has_score_tile)` for each built-in tuning fixture in
/// [`crate::tuning::table::builtin_fixtures`].
#[doc(hidden)]
pub fn builtin_fixture_ids() -> Vec<(&'static str, bool)> {
    crate::tuning::table::builtin_fixtures()
        .iter()
        .map(|(id, facts)| (id.as_str(), facts.matrix_units))
        .collect()
}

/// Collect op-internal arena scratch for `graph` under the built-in tuning fixture `fixture_id`
/// without a Vulkan device, using the adapter's real fusion, attention-routing, and scratch
/// planners. `graph` should already be SSA-split via [`Graph::ssa_split_internals`] (matching
/// `execute_static`).
#[doc(hidden)]
pub fn collect_fixture_extra_scratch(
    fixture_id: &str,
    graph: &Graph,
    replay: bool,
    nc_fa: bool,
) -> FixtureExtraScratch {
    let (_, facts) = crate::tuning::table::builtin_fixtures()
        .iter()
        .find(|(id, _)| id == fixture_id)
        .unwrap_or_else(|| panic!("unknown vulkan fixture `{fixture_id}`"));
    let mut cfg = infr_core::config::Config::default();
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_nc_fa.enabled", if nc_fa { "true" } else { "false" });
    let tuning = crate::tuning::resolve::resolve_with_file_quiet(facts, &cfg, None)
        .expect("built-in fixture resolves")
        .tuning;
    let caps = infr_core::backend::Capabilities {
        name: facts.name.clone(),
        f16: true,
        coopmat_f16: facts
            .matrix_units
            .then_some(infr_core::backend::COOPMAT_TILE_16),
        i8: true,
        i8_dot: facts.dot_accelerated,
        subgroup_min: facts.subgroup_min,
        subgroup_max: facts.subgroup_max,
        sg_pref: tuning.sg_pref,
        integrated: facts.integrated,
        unified_memory: facts.integrated,
        compute_units: facts.compute_units,
        default_ubatch: Some(tuning.submit_ubatch_rows),
        max_shared_memory_bytes: facts.max_shared_memory,
        decode_replay: true,
        combined_gu: true,
        embed_gather: true,
        gpu_sample: true,
        ..infr_core::backend::Capabilities::default()
    };
    let fusion_cfg = super::fusion_cfg_for(&caps, &cfg.kernels.vulkan);
    let plan = infr_core::fusion::plan_fusions(graph, &fusion_cfg);
    let folds = exl3_linear::Exl3Folds::plan(
        graph,
        tuning.exl3_mmv_fuse_had,
        cfg.kernels.vulkan.fuse_add,
        &plan.add_rms_norm,
    );
    let is_dynamic = replay
        && super::eligibility::graph_decode_refusal_with_kv(
            graph,
            &plan.skip,
            tuning.kv_inline_decode,
        )
        .is_none();
    let env = ArenaScratchEnv {
        caps: &caps,
        vk: &cfg.kernels.vulkan,
        tuning: &tuning,
        max_shared: facts.max_shared_memory,
        max_x: 65_535,
        i8_coopmat_ready: false,
        i8cm_kq_ready: false,
        rmsnorm_q8_ok: true,
        rmsnorm_wide_q8_ok: true,
        rmsnorm_gate_q8_ok: true,
        add_rmsnorm_q8_ok: true,
        add_rmsnorm_wide_q8_ok: true,
        hadamard_q8_ok: true,
        hadamard_narrow_q8_ok: true,
        hadamard_s512_q8_ok: true,
        hadamard_s1024_q8_ok: true,
        deltanet_q8_ok: true,
        deltanet_q8_512_ok: true,
    };
    let extra_plan = collect_extra_scratch_with(
        env,
        graph,
        &folds,
        &plan.linear_add,
        &plan.add_rms_norm,
        &plan.indexer_mask,
        &plan.skip,
        is_dynamic,
        |_| false,
        |_| false,
    );
    let unique_pool: HashSet<(&'static str, usize)> = extra_plan
        .planned
        .keys()
        .map(|&(_, tag, bytes)| (tag, bytes))
        .collect();
    let pooled_bytes = unique_pool.into_iter().map(|(_, b)| b).sum();
    let has_attn_split_k = extra_plan
        .planned
        .keys()
        .any(|(_, tag, _)| *tag == "split_pm");
    let op_last_ops = extra_plan
        .planned
        .iter()
        .map(|(&(op_idx, _, _), &idx)| (op_idx, extra_plan.extra[idx].last_op))
        .collect();
    FixtureExtraScratch {
        extra: extra_plan.extra,
        pooled_bytes,
        has_attn_split_k,
        op_last_ops,
    }
}

/// Debug builds check that no scratch still live lies under a tensor an absorbed op writes (see
/// `ArenaPlan::verify_absorbed_writes`). Skipped, as `plan_arena_with_fallback`'s overlap check
/// is, only when a test plants an overlap.
pub(super) fn debug_check_absorbed_writes(
    plan: &infr_core::graph::ArenaPlan,
    graph: &Graph,
    folds: &exl3_linear::Exl3Folds,
    skip: &HashSet<usize>,
) {
    #[cfg(test)]
    if super::exec::TEST_ACT_ARENA_PLANT_OVERLAP
        .with(std::cell::Cell::get)
        .is_some()
        || super::exec::TEST_ACT_ARENA_PLANT_SCRATCH_OVERLAP
            .with(std::cell::Cell::get)
            .is_some()
    {
        return;
    }
    debug_assert_eq!(
        plan.verify_absorbed_writes(graph, &folds.with_absorbed_writes(skip)),
        Ok(())
    );
}
