//! Strictly bit-identical CPU op fusion planner and [`CpuPlan`].
//!
//! All fusion planning lives here in `CpuBackend::compile` so `infr-llama` graph emission and
//! `CpuBackend::capabilities()` stay unchanged (`reference_emulating`, `op_probe`, `linear_tap`,
//! and `op_hash` continue to see the unfused IR graph 1:1). Every planned fusion preserves the exact
//! IEEE-754 arithmetic and summation order of unfused execution.

use super::*;
use infr_core::fusion::{FusionCfg, IndexerKvWrite, LinearAddCfg, MlaKvNormRope, plan_fusions};
use infr_core::graph::TensorKind;
use std::collections::{HashMap, HashSet};

/// A compiled CPU execution plan: the graph plus its precomputed fusion schedule.
pub struct CpuPlan {
    pub(crate) graph: Graph,
    pub(crate) fusion: CpuFusionPlan,
}

impl Plan for CpuPlan {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Residual addition absorbed into a preceding producer (`Linear`, `MoeFfn`, or `RmsNorm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FusedAdd {
    pub(super) residual: TensorId,
    pub(super) dst: TensorId,
    /// `true` when the absorbed `Add` had the producer's `dst` as operand `a` (`val + residual`);
    /// `false` when it was operand `b` (`residual + val`). Preserving operand order keeps
    /// IEEE-754 addition bit-identical even for NaNs.
    pub(super) dst_is_a: bool,
}

/// Direct activation-quantization emission fused into a row-producing op (`RmsNorm`, `GatedAct`,
/// `GatedActFused`, or `Add + RmsNorm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct QuantEmit {
    pub(super) need_q8: bool,
    pub(super) need_q8_32: bool,
    /// `true` when every consumer before overwrite or graph end reads quantized activations (`Q8`
    /// or `Q8x32`) and none reads raw `f32`, so `vals[dst]` does not need to be written.
    pub(super) quant_only: bool,
}

/// Planned strictly bit-identical fusions for one [`Graph`].
#[derive(Default, Debug)]
pub struct CpuFusionPlan {
    /// `Linear(m >= 1)` op idx → absorbed `Add` at `idx + 1`.
    pub(super) linear_add: HashMap<usize, FusedAdd>,
    /// `MoeFfn` op idx → absorbed `Add` at `idx + 1`.
    pub(super) moe_add: HashMap<usize, FusedAdd>,
    /// `MoeSharedExpertAdd` op idx → absorbed `Add` at `idx + 1`.
    pub(super) shared_expert_add: HashMap<usize, FusedAdd>,
    /// `RmsNorm` op idx → absorbed `Add` at `idx + 1`.
    pub(super) rms_norm_add: HashMap<usize, FusedAdd>,
    /// `Add` op idx → absorbed `RmsNorm` op idx (`idx + 1`).
    pub(super) add_rms_norm: HashMap<usize, usize>,
    /// `RmsNorm` op idx → absorbed in-place `ActQuant` op idx (`idx + 1`).
    pub(super) rmsnorm_act_quant: HashMap<usize, usize>,
    /// Producer op idx (`RmsNorm`, `GatedAct`, `GatedActFused`, or the `Add` of an `add_rms_norm`
    /// pair) → quantized emission mode for its normalized/activated output.
    pub(super) quant_emit: HashMap<usize, QuantEmit>,
    /// `Linear`/`MoeFfn`/`MoeRoute` op indices that should store their quantized `Q8` rows into
    /// `q8_cache` on a miss because a sibling consumer reads the same tensor before overwrite.
    pub(super) cache_q8_on_read: HashSet<usize>,
    /// Same as [`Self::cache_q8_on_read`] for `Q8x32`.
    pub(super) cache_q8_32_on_read: HashSet<usize>,
    /// `RmsNorm` op idx → fused MLA key-row write.
    pub(super) mla_kv: HashMap<usize, MlaKvNormRope>,
    /// `LayerNorm` op idx → fused indexer key write.
    pub(super) indexer_kv: HashMap<usize, IndexerKvWrite>,
    /// `Rope` op idx → absorbed `MulVec` op idx.
    pub(super) rope_gain: HashMap<usize, usize>,
    /// `LightningIndexer` op idx → absorbed `TopkMask` op idx.
    pub(super) indexer_mask: HashMap<usize, usize>,
    /// Op indices absorbed into an earlier op and skipped by the interpreter loop.
    pub(super) skip: HashSet<usize>,
}

/// Add `val` and `res` in the exact operand order of the absorbed `Op::Add`, preserving the
/// first operand's NaN payload even if the backend commutes `fadd` instructions.
#[inline(always)]
pub fn add_ordered(val: f32, res: f32, dst_is_a: bool) -> f32 {
    if dst_is_a {
        if val.is_nan() { val + 0.0 } else { val + res }
    } else if res.is_nan() {
        res + 0.0
    } else {
        res + val
    }
}

/// Run `f` with a zero-initialized per-row scratch buffer of `len` floats, using the stack for
/// rows up to 4096 elements so L1-resident fused rows avoid heap allocation.
#[inline]
pub(super) fn with_row_buf<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    const STACK_CAP: usize = 4096;
    if len <= STACK_CAP {
        let mut buf = [0.0f32; STACK_CAP];
        f(&mut buf[..len])
    } else {
        let mut buf = vec![0.0f32; len];
        f(&mut buf)
    }
}

/// Run `compute_row(r, row_buf)` for each `r in 0..rows` over `pool`, emitting quantized
/// activations into `q8_slot` / `q8_32_slot` and (unless `emit.quant_only`) writing the f32 rows
/// into `out_buf`.
#[expect(
    clippy::too_many_arguments,
    reason = "pool, shape, emit mode, optional f32 output, both quant cache slots, and row closure"
)]
pub(super) fn run_with_quant_emit(
    pool: &pool::SpinPool,
    rows: usize,
    dim: usize,
    emit: QuantEmit,
    out_buf: Option<&mut [f32]>,
    q8_slot: &mut Option<(usize, Vec<Q8>)>,
    q8_32_slot: &mut Option<(usize, Vec<Q8x32>)>,
    compute_row: &(impl Fn(usize, &mut [f32]) + Sync),
) {
    if emit.quant_only {
        if emit.need_q8 && !emit.need_q8_32 {
            let q8s = pool.collect(rows, &|r| {
                with_row_buf(dim, |buf| {
                    compute_row(r, buf);
                    quantize_q8(buf)
                })
            });
            *q8_slot = Some((dim, q8s));
            *q8_32_slot = None;
        } else if !emit.need_q8 && emit.need_q8_32 {
            let q8_32s = pool.collect(rows, &|r| {
                with_row_buf(dim, |buf| {
                    compute_row(r, buf);
                    quantize_q8_32(buf)
                })
            });
            *q8_slot = None;
            *q8_32_slot = Some((dim, q8_32s));
        } else {
            let both: Vec<(Q8, Q8x32)> = pool.collect(rows, &|r| {
                with_row_buf(dim, |buf| {
                    compute_row(r, buf);
                    (quantize_q8(buf), quantize_q8_32(buf))
                })
            });
            let (q8s, q8_32s): (Vec<Q8>, Vec<Q8x32>) = both.into_iter().unzip();
            *q8_slot = Some((dim, q8s));
            *q8_32_slot = Some((dim, q8_32s));
        }
    } else {
        let out = out_buf.expect("F32AndQuant requires an f32 output buffer");
        assert!(out.len() >= rows * dim);
        let out_ptr = pool::SendPtr::new(out.as_mut_ptr());
        if emit.need_q8 && !emit.need_q8_32 {
            let q8s = pool.collect(rows, &|r| {
                // SAFETY: each `r in 0..rows` writes its disjoint `[r*dim..(r+1)*dim]` slice of
                // `out`, which has at least `rows * dim` elements and outlives `pool.collect`.
                let orow =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r * dim), dim) };
                compute_row(r, orow);
                quantize_q8(orow)
            });
            *q8_slot = Some((dim, q8s));
            *q8_32_slot = None;
        } else if !emit.need_q8 && emit.need_q8_32 {
            let q8_32s = pool.collect(rows, &|r| {
                // SAFETY: each `r in 0..rows` writes its disjoint `[r*dim..(r+1)*dim]` slice of
                // `out`, which has at least `rows * dim` elements and outlives `pool.collect`.
                let orow =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r * dim), dim) };
                compute_row(r, orow);
                quantize_q8_32(orow)
            });
            *q8_slot = None;
            *q8_32_slot = Some((dim, q8_32s));
        } else {
            let both: Vec<(Q8, Q8x32)> = pool.collect(rows, &|r| {
                // SAFETY: each `r in 0..rows` writes its disjoint `[r*dim..(r+1)*dim]` slice of
                // `out`, which has at least `rows * dim` elements and outlives `pool.collect`.
                let orow =
                    unsafe { std::slice::from_raw_parts_mut(out_ptr.get().add(r * dim), dim) };
                compute_row(r, orow);
                (quantize_q8(orow), quantize_q8_32(orow))
            });
            let (q8s, q8_32s): (Vec<Q8>, Vec<Q8x32>) = both.into_iter().unzip();
            *q8_slot = Some((dim, q8s));
            *q8_32_slot = Some((dim, q8_32s));
        }
    }
}

/// Plan all strictly bit-identical CPU fusions for `graph`.
pub fn plan_cpu_fusions(graph: &Graph) -> CpuFusionPlan {
    let mut plan = CpuFusionPlan::default();
    let liveness = LivenessIndex::new(graph);

    // 1. `Linear(m >= 1) + Add(residual)` via the shared IR fusion pass.
    let all_dtypes: &dyn Fn(DType) -> bool = &|_| true;
    let shared = plan_fusions(
        graph,
        &FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: all_dtypes,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: true,
            rmsnorm_act_quant: true,
            mla_indexer: infr_core::fusion::MlaIndexerFolds {
                mla_kv: true,
                indexer_kv: true,
                rope_gain: true,
                indexer_mask: true,
            },
            softcap: None,
        },
    );
    for (i, (residual, dst)) in shared.linear_add {
        let dst_is_a = shared.linear_add_dst_is_a.contains(&i);
        plan.linear_add.insert(
            i,
            FusedAdd {
                residual,
                dst,
                dst_is_a,
            },
        );
    }
    for (i, aq) in shared.rmsnorm_act_quant {
        plan.rmsnorm_act_quant.insert(i, aq);
    }
    for (i, (residual, dst)) in shared.shared_expert_add {
        let dst_is_a = shared.shared_expert_add_dst_is_a.contains(&i);
        plan.shared_expert_add.insert(
            i,
            FusedAdd {
                residual,
                dst,
                dst_is_a,
            },
        );
    }
    for (i, v) in shared.mla_kv {
        plan.mla_kv.insert(i, v);
    }
    for (i, v) in shared.indexer_kv {
        plan.indexer_kv.insert(i, v);
    }
    plan.rope_gain.extend(shared.rope_gain);
    plan.indexer_mask.extend(shared.indexer_mask);
    plan.skip.extend(shared.skip);

    // 2. `MoeFfn + Add(residual)`.
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::MoeFfn { dst, .. } = op else {
            continue;
        };
        if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) {
            continue;
        }
        if plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Some(Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *n == 0 || *n as usize != graph.desc(*dst).numel() {
            continue;
        }
        let Some((residual, dst_is_a)) = match_add_operands(*a, *b, *dst) else {
            continue;
        };
        if !liveness.dst_only_read_by_next(i + 2, *dst) {
            continue;
        }
        plan.moe_add.insert(
            i,
            FusedAdd {
                residual,
                dst: *add_dst,
                dst_is_a,
            },
        );
        plan.skip.insert(i + 1);
    }

    // 3. `RmsNorm + Add(residual)` (e.g. post-sublayer sandwich norm).
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Op::RmsNorm { dst, rows, dim, .. } = op else {
            continue;
        };
        if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) {
            continue;
        }
        let Some(Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *n == 0 || (*rows as usize).checked_mul(*dim as usize) != Some(*n as usize) {
            continue;
        }
        let Some((residual, dst_is_a)) = match_add_operands(*a, *b, *dst) else {
            continue;
        };
        if !liveness.dst_only_read_by_next(i + 2, *dst) {
            continue;
        }
        plan.rms_norm_add.insert(
            i,
            FusedAdd {
                residual,
                dst: *add_dst,
                dst_is_a,
            },
        );
        plan.skip.insert(i + 1);
    }

    // 4. `Add(a, b -> dst) + RmsNorm(dst, w -> hn)`.
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i)
            || plan.skip.contains(&(i + 1))
            || plan.rms_norm_add.contains_key(&(i + 1))
            || plan.rmsnorm_act_quant.contains_key(&(i + 1))
        {
            continue;
        }
        let Op::Add {
            dst: add_dst, n, ..
        } = op
        else {
            continue;
        };
        let Some(Op::RmsNorm {
            x,
            dst: norm_dst,
            rows,
            dim,
            ..
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *x != *add_dst || *add_dst == *norm_dst {
            continue;
        }
        if *n == 0 || (*rows as usize).checked_mul(*dim as usize) != Some(*n as usize) {
            continue;
        }
        plan.add_rms_norm.insert(i, i + 1);
        plan.skip.insert(i + 1);
    }

    // 5. Fused `RmsNorm` / `GatedAct` / `GatedActFused` / `Add + RmsNorm` → `Q8` / `Q8x32`.
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i) || plan.rms_norm_add.contains_key(&i) {
            continue;
        }
        let producer = if let Some(&norm_idx) = plan.add_rms_norm.get(&i) {
            match graph.ops[norm_idx] {
                Op::RmsNorm { dst, rows, dim, .. } => {
                    Some((dst, rows as usize, dim as usize, norm_idx + 1))
                }
                _ => None,
            }
        } else {
            match *op {
                Op::RmsNorm { dst, rows, dim, .. } => {
                    Some((dst, rows as usize, dim as usize, i + 1))
                }
                Op::GatedAct { dst, rows, nff, .. } | Op::GatedActFused { dst, rows, nff, .. } => {
                    Some((dst, rows as usize, nff as usize, i + 1))
                }
                _ => None,
            }
        };
        if let Some((dst, rows, dim, scan_start)) = producer
            && let Some(emit) =
                classify_quant_consumers(graph, &liveness, scan_start, dst, rows, dim)
        {
            plan.quant_emit.insert(i, emit);
        }
    }

    // 6. Sibling quantized-read reuse: when a `Linear`, `MoeFfn`, or `MoeRoute` quantizes an
    // activation on a cache miss, populate `q8_cache`/`q8_32_cache` if another consumer reads the
    // same tensor with the same `(rows, dim)` before it is overwritten.
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i) {
            continue;
        }
        for (src, rows, dim, need_q8, need_q8_32) in quant_reads_of(graph, op) {
            if need_q8 && has_later_quant_read(graph, &liveness, i + 1, src, rows, dim, true) {
                plan.cache_q8_on_read.insert(i);
            }
            if need_q8_32 && has_later_quant_read(graph, &liveness, i + 1, src, rows, dim, false) {
                plan.cache_q8_32_on_read.insert(i);
            }
        }
    }

    plan
}

fn match_add_operands(a: TensorId, b: TensorId, dst: TensorId) -> Option<(TensorId, bool)> {
    if b == dst && a != dst {
        Some((a, false))
    } else if a == dst && b != dst {
        Some((b, true))
    } else {
        None
    }
}

/// Per-tensor read/write op indices, built in one pass over the graph (`op.io()` called once per
/// op instead of per live-range query) so the live-range, quant-consumer and quant-read queries do
/// not rescan the op tail for every query.
struct LivenessIndex {
    /// Op indices reading each tensor, ascending, in the slice `reads[read_start[t]..]`.
    reads: Vec<u32>,
    read_start: Vec<u32>,
    /// Op indices writing each tensor, ascending, in the slice `writes[write_start[t]..]`.
    writes: Vec<u32>,
    write_start: Vec<u32>,
}

impl LivenessIndex {
    fn new(graph: &Graph) -> Self {
        let mut read_events: Vec<(u32, u32)> = Vec::new();
        let mut write_events: Vec<(u32, u32)> = Vec::new();
        for (idx, op) in graph.ops.iter().enumerate() {
            let (ins, outs) = op.io();
            let op_idx = idx as u32;
            read_events.extend(ins.iter().map(|t| (t.0, op_idx)));
            write_events.extend(outs.iter().map(|t| (t.0, op_idx)));
        }
        let n_tensors = graph.tensors.len().max(
            read_events
                .iter()
                .chain(write_events.iter())
                .map(|&(t, _)| t as usize + 1)
                .max()
                .unwrap_or(0),
        );
        let (read_start, reads) = group_by_tensor(&read_events, n_tensors);
        let (write_start, writes) = group_by_tensor(&write_events, n_tensors);
        Self {
            reads,
            read_start,
            writes,
            write_start,
        }
    }

    fn reads_of(&self, tensor: TensorId) -> &[u32] {
        let t = tensor.0 as usize;
        let (Some(&lo), Some(&hi)) = (self.read_start.get(t), self.read_start.get(t + 1)) else {
            return &[];
        };
        &self.reads[lo as usize..hi as usize]
    }

    fn writes_of(&self, tensor: TensorId) -> &[u32] {
        let t = tensor.0 as usize;
        let (Some(&lo), Some(&hi)) = (self.write_start.get(t), self.write_start.get(t + 1)) else {
            return &[];
        };
        &self.writes[lo as usize..hi as usize]
    }

    /// First op at or after `start` that writes `tensor`, if any.
    fn next_write(&self, start: usize, tensor: TensorId) -> Option<u32> {
        let start = start.min(u32::MAX as usize) as u32;
        let writes = self.writes_of(tensor);
        writes
            .get(writes.partition_point(|&op| op < start))
            .copied()
    }

    /// Op indices reading `tensor` at or after `start`, up to and including the first write at or
    /// after `start`. An in-place op reads before it writes, so its read is inside the range.
    fn consumer_reads(&self, start: usize, tensor: TensorId) -> &[u32] {
        let start = start.min(u32::MAX as usize) as u32;
        let reads = self.reads_of(tensor);
        let lo = reads.partition_point(|&op| op < start);
        let Some(last) = self.next_write(start as usize, tensor) else {
            return &reads[lo..];
        };
        let hi = reads.partition_point(|&op| op <= last);
        if hi > lo { &reads[lo..hi] } else { &[] }
    }

    /// Live-range check: from `start`, is `dst` never read before it is next written (or graph end)?
    fn dst_only_read_by_next(&self, start: usize, dst: TensorId) -> bool {
        let start = start.min(u32::MAX as usize) as u32;
        let reads = self.reads_of(dst);
        let Some(&first_read) = reads.get(reads.partition_point(|&op| op < start)) else {
            return true;
        };
        match self.next_write(start as usize, dst) {
            Some(w) => w < first_read,
            None => false,
        }
    }
}

/// Group `(tensor, op)` events, pushed in ascending op order, into per-tensor ascending op slices
/// (`(starts, ops)`).
fn group_by_tensor(events: &[(u32, u32)], n_tensors: usize) -> (Vec<u32>, Vec<u32>) {
    let mut starts = vec![0u32; n_tensors + 1];
    for &(t, _) in events {
        starts[t as usize + 1] += 1;
    }
    for i in 1..=n_tensors {
        starts[i] += starts[i - 1];
    }
    let mut cursor = starts[..n_tensors].to_vec();
    let mut ops = vec![0u32; events.len()];
    for &(t, op) in events {
        let ti = t as usize;
        ops[cursor[ti] as usize] = op;
        cursor[ti] += 1;
    }
    (starts, ops)
}

/// Classify all consumers of `dst` from `start` until `dst` is overwritten or the graph ends.
/// Scans every op (including ops in `skip`, e.g. an absorbed `Add` whose residual IS `dst`) so no
/// raw-`f32` reader is ever missed.
fn classify_quant_consumers(
    graph: &Graph,
    liveness: &LivenessIndex,
    start: usize,
    dst: TensorId,
    rows: usize,
    dim: usize,
) -> Option<QuantEmit> {
    if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) || rows == 0 || dim == 0
    {
        return None;
    }
    let mut need_q8 = false;
    let mut need_q8_32 = false;
    let mut need_f32 = false;

    for &op_idx in liveness.consumer_reads(start, dst) {
        classify_op_read(
            graph,
            &graph.ops[op_idx as usize],
            dst,
            rows,
            dim,
            &mut need_q8,
            &mut need_q8_32,
            &mut need_f32,
        );
    }

    if !need_q8 && !need_q8_32 {
        return None;
    }
    Some(QuantEmit {
        need_q8,
        need_q8_32,
        quant_only: !need_f32,
    })
}

#[expect(
    clippy::too_many_arguments,
    reason = "graph, op, target tensor, shape, and the three consumer-requirement flags"
)]
fn classify_op_read(
    graph: &Graph,
    op: &Op,
    dst: TensorId,
    rows: usize,
    dim: usize,
    need_q8: &mut bool,
    need_q8_32: &mut bool,
    need_f32: &mut bool,
) {
    match *op {
        Op::Linear {
            x, weight, m, in_f, ..
        } => {
            if weight == dst {
                *need_f32 = true;
            }
            if x == dst {
                if m as usize == rows && in_f as usize == dim {
                    let dt = graph.desc(weight).dtype;
                    if linear::takes_q8(dt, dim) {
                        *need_q8 = true;
                    } else if linear::takes_q8_32(dt, dim) {
                        *need_q8_32 = true;
                    } else {
                        *need_f32 = true;
                    }
                } else {
                    *need_f32 = true;
                }
            }
        }
        Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            fused_gate_up,
            ungated,
            router_ne,
            ne,
            expert_ids,
            ..
        } => {
            let r_ne = if router_ne == 0 { ne } else { router_ne };
            if expert_ids == Some(dst) || (x != dst && router_x != dst) {
                *need_f32 = true;
                return;
            }
            if x == dst {
                if ne as usize != dim || graph.desc(dst).numel() != rows * dim {
                    *need_f32 = true;
                    return;
                }
                if !ungated {
                    mark_acts_kind(
                        expert_acts_kind(graph.desc(gate_exps).dtype, dim, true),
                        need_q8,
                        need_q8_32,
                        need_f32,
                    );
                }
                if !fused_gate_up || ungated {
                    mark_acts_kind(
                        expert_acts_kind(graph.desc(up_exps).dtype, dim, true),
                        need_q8,
                        need_q8_32,
                        need_f32,
                    );
                }
            }
            if router_x == dst {
                if r_ne as usize != dim || graph.desc(dst).numel() != rows * dim {
                    *need_f32 = true;
                    return;
                }
                mark_acts_kind(
                    expert_acts_kind(graph.desc(router).dtype, dim, true),
                    need_q8,
                    need_q8_32,
                    need_f32,
                );
            }
        }
        Op::MoeRoute {
            router_x,
            router,
            ne,
            ..
        } if router_x == dst && ne as usize == dim && graph.desc(dst).numel() == rows * dim => {
            mark_acts_kind(
                expert_acts_kind(graph.desc(router).dtype, dim, true),
                need_q8,
                need_q8_32,
                need_f32,
            );
        }
        _ => {
            *need_f32 = true;
        }
    }
}

fn mark_acts_kind(kind: ActsKind, need_q8: &mut bool, need_q8_32: &mut bool, need_f32: &mut bool) {
    match kind {
        ActsKind::Super => *need_q8 = true,
        ActsKind::Blk32 => *need_q8_32 = true,
        ActsKind::Raw => *need_f32 = true,
    }
}

/// Quantized activation reads of one op: `(tensor, rows, dim, needs_q8, needs_q8_32)`.
fn quant_reads_of(graph: &Graph, op: &Op) -> Vec<(TensorId, usize, usize, bool, bool)> {
    let mut out = Vec::new();
    match *op {
        Op::Linear {
            x, weight, m, in_f, ..
        } => {
            let (m, in_f) = (m as usize, in_f as usize);
            if m > 0 && in_f > 0 {
                let dt = graph.desc(weight).dtype;
                let q8 = linear::takes_q8(dt, in_f);
                let q8_32 = !q8 && linear::takes_q8_32(dt, in_f);
                if q8 || q8_32 {
                    out.push((x, m, in_f, q8, q8_32));
                }
            }
        }
        Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            fused_gate_up,
            ungated,
            router_ne,
            ne,
            ..
        } => {
            let r_ne = (if router_ne == 0 { ne } else { router_ne }) as usize;
            let ne = ne as usize;
            if let Some(rows) = graph.desc(x).numel().checked_div(ne)
                && rows > 0
                && rows * ne == graph.desc(x).numel()
            {
                let gk = if ungated {
                    expert_acts_kind(graph.desc(up_exps).dtype, ne, true)
                } else {
                    expert_acts_kind(graph.desc(gate_exps).dtype, ne, true)
                };
                let uk = if fused_gate_up || ungated {
                    gk
                } else {
                    expert_acts_kind(graph.desc(up_exps).dtype, ne, true)
                };
                let q8 = gk == ActsKind::Super || uk == ActsKind::Super;
                let q8_32 = gk == ActsKind::Blk32 || uk == ActsKind::Blk32;
                if q8 || q8_32 {
                    out.push((x, rows, ne, q8, q8_32));
                }
            }
            if let Some(rrows) = graph.desc(router_x).numel().checked_div(r_ne)
                && rrows > 0
                && rrows * r_ne == graph.desc(router_x).numel()
            {
                let rk = expert_acts_kind(graph.desc(router).dtype, r_ne, true);
                let q8 = rk == ActsKind::Super;
                let q8_32 = rk == ActsKind::Blk32;
                if q8 || q8_32 {
                    out.push((router_x, rrows, r_ne, q8, q8_32));
                }
            }
        }
        Op::MoeRoute {
            router_x,
            router,
            ne,
            ..
        } => {
            let ne = ne as usize;
            if let Some(rows) = graph.desc(router_x).numel().checked_div(ne)
                && rows > 0
                && rows * ne == graph.desc(router_x).numel()
            {
                let rk = expert_acts_kind(graph.desc(router).dtype, ne, true);
                let q8 = rk == ActsKind::Super;
                let q8_32 = rk == ActsKind::Blk32;
                if q8 || q8_32 {
                    out.push((router_x, rows, ne, q8, q8_32));
                }
            }
        }
        _ => {}
    }
    out
}

/// Does any op at or after `start` read `src` with the same `(rows, dim)` and quant format before
/// `src` is overwritten?
fn has_later_quant_read(
    graph: &Graph,
    liveness: &LivenessIndex,
    start: usize,
    src: TensorId,
    rows: usize,
    dim: usize,
    want_q8: bool,
) -> bool {
    for &op_idx in liveness.consumer_reads(start, src) {
        for (t, r, d, q8, q8_32) in quant_reads_of(graph, &graph.ops[op_idx as usize]) {
            if t == src && r == rows && d == dim && if want_q8 { q8 } else { q8_32 } {
                return true;
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::tensor::TensorDesc;

    fn fusion_graph() -> (Graph, Vec<TensorId>) {
        let mut g = Graph::new();
        // Q4_K weights are 256-element blocks, so the activations (`rows * dim`) and the weight
        // (`in_f * out_f`) are sized at the block-aligned `dim` `takes_q8` actually serves.
        let (rows, dim, out_f) = (2, 256, 4);
        let src = g.input(TensorDesc::new(vec![rows * dim], DType::F32));
        let t0 = g.internal(TensorDesc::new(vec![rows * out_f], DType::F32));
        let t1 = g.internal(TensorDesc::new(vec![rows * dim], DType::F32));
        let t2 = g.internal(TensorDesc::new(vec![rows * dim], DType::F32));
        let out = g.output(TensorDesc::new(vec![rows * out_f], DType::F32));
        let w = g.weight(TensorDesc::new(vec![dim * out_f], DType::Q4K));
        // 0: write t1; 1: Q8 Linear reads t1 -> t0; 2: in-place Add reads+writes t1;
        // 3: Copy reads t1 -> t2; 4: Q8 Linear reads t1 -> out; 5: rewrite t0 from t2;
        // 6: in-place Add reads+writes t0.
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: t1,
            dst_off: 0,
            n: (rows * dim) as u32,
        });
        g.push(Op::Linear {
            x: t1,
            weight: w,
            dst: t0,
            m: rows as u32,
            in_f: dim as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g.push(Op::Add {
            a: t1,
            b: src,
            dst: t1,
            n: (rows * dim) as u32,
        });
        g.push(Op::Copy {
            src: t1,
            src_off: 0,
            dst: t2,
            dst_off: 0,
            n: (rows * dim) as u32,
        });
        g.push(Op::Linear {
            x: t1,
            weight: w,
            dst: out,
            m: rows as u32,
            in_f: dim as u32,
            out_f: out_f as u32,
            w_off: 0,
        });
        g.push(Op::Copy {
            src: t2,
            src_off: 0,
            dst: t0,
            dst_off: 0,
            n: (rows * out_f) as u32,
        });
        g.push(Op::Add {
            a: t0,
            b: t1,
            dst: t0,
            n: (rows * out_f) as u32,
        });
        (g, vec![src, t0, t1, t2, out, w])
    }

    fn naive_dst_only_read_by_next(g: &Graph, start: usize, dst: TensorId) -> bool {
        for op in g.ops.iter().skip(start) {
            let (ins, outs) = op.io();
            if ins.contains(&dst) {
                return false;
            }
            if outs.contains(&dst) {
                break;
            }
        }
        true
    }

    fn naive_classify(
        g: &Graph,
        start: usize,
        dst: TensorId,
        rows: usize,
        dim: usize,
    ) -> Option<QuantEmit> {
        if !matches!(g.tensors[dst.0 as usize].kind, TensorKind::Internal) || rows == 0 || dim == 0
        {
            return None;
        }
        let mut need_q8 = false;
        let mut need_q8_32 = false;
        let mut need_f32 = false;
        for op in g.ops.iter().skip(start) {
            let (ins, outs) = op.io();
            if ins.contains(&dst) {
                classify_op_read(
                    g,
                    op,
                    dst,
                    rows,
                    dim,
                    &mut need_q8,
                    &mut need_q8_32,
                    &mut need_f32,
                );
            }
            if outs.contains(&dst) {
                break;
            }
        }
        if !need_q8 && !need_q8_32 {
            return None;
        }
        Some(QuantEmit {
            need_q8,
            need_q8_32,
            quant_only: !need_f32,
        })
    }

    fn naive_has_later_quant_read(
        g: &Graph,
        start: usize,
        src: TensorId,
        rows: usize,
        dim: usize,
        want_q8: bool,
    ) -> bool {
        for op in g.ops.iter().skip(start) {
            let (ins, outs) = op.io();
            if ins.contains(&src) {
                for (t, r, d, q8, q8_32) in quant_reads_of(g, op) {
                    if t == src && r == rows && d == dim && if want_q8 { q8 } else { q8_32 } {
                        return true;
                    }
                }
            }
            if outs.contains(&src) {
                break;
            }
        }
        false
    }

    /// The precomputed liveness index agrees with the op-scanning rules it replaces for every
    /// start and tensor: single-write, multi-write (a rewrite before a later read), and in-place
    /// read+write ops. Quant-consumer classification and later quant-read lookups agree too.
    #[test]
    fn liveness_index_matches_op_scan_for_rewrites_and_in_place_ops() {
        let (g, tensors) = fusion_graph();
        assert!(linear::takes_q8(DType::Q4K, 256));
        assert!(!linear::takes_q8_32(DType::Q4K, 256));
        let liveness = LivenessIndex::new(&g);
        for start in 0..=g.ops.len() {
            for &dst in &tensors {
                assert_eq!(
                    liveness.dst_only_read_by_next(start, dst),
                    naive_dst_only_read_by_next(&g, start, dst),
                    "dst_only_read_by_next(start={start}, dst={dst:?})"
                );
                for (rows, dim) in [(2, 256), (1, 256), (2, 4), (2, 8)] {
                    assert_eq!(
                        classify_quant_consumers(&g, &liveness, start, dst, rows, dim),
                        naive_classify(&g, start, dst, rows, dim),
                        "classify_quant_consumers(start={start}, dst={dst:?}, rows={rows}, dim={dim})"
                    );
                    for want_q8 in [true, false] {
                        assert_eq!(
                            has_later_quant_read(&g, &liveness, start, dst, rows, dim, want_q8),
                            naive_has_later_quant_read(&g, start, dst, rows, dim, want_q8),
                            "has_later_quant_read(start={start}, dst={dst:?}, rows={rows}, dim={dim}, want_q8={want_q8})"
                        );
                    }
                }
            }
        }
        // The in-place Add at op 2 both reads and rewrites t1: from op 1 the Q8 Linear at op 1
        // needs q8, the in-place Add adds a raw read, and the later Linear at op 4 is past the
        // rewrite; from op 3 the Copy at op 3 and Linear at op 4 are both seen.
        let t1 = tensors[2];
        assert_eq!(
            classify_quant_consumers(&g, &liveness, 1, t1, 2, 256),
            Some(QuantEmit {
                need_q8: true,
                need_q8_32: false,
                quant_only: false,
            })
        );
        assert_eq!(
            classify_quant_consumers(&g, &liveness, 3, t1, 2, 256),
            Some(QuantEmit {
                need_q8: true,
                need_q8_32: false,
                quant_only: false,
            })
        );
        assert!(has_later_quant_read(&g, &liveness, 1, t1, 2, 256, true));
        assert!(!has_later_quant_read(&g, &liveness, 5, t1, 2, 256, true));
    }
    #[test]
    fn mla_indexer_folds_land_in_the_cpu_plan_with_their_absorbed_skips() {
        // MLA: Linear, CopyStrided, RmsNorm (anchor at 2), then the 5 absorbed copies/Rope/WriteKv.
        let (rows, kv_lora, qk_rope) = (2u32, 4u32, 4u32);
        let key_len = kv_lora + qk_rope;
        let mut g = Graph::new();
        let hn = g.input(TensorDesc::new(vec![rows as usize * 8], DType::F32));
        let wlin = g.weight(TensorDesc::new(vec![key_len as usize, 8], DType::F32));
        let mla_k16 = g.internal(TensorDesc::new(vec![(rows * key_len) as usize], DType::F32));
        let kv_cmpr = g.internal(TensorDesc::new(vec![(rows * kv_lora) as usize], DType::F32));
        let kv_rope = g.internal(TensorDesc::new(vec![(rows * qk_rope) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![kv_lora as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let cache = g.input(TensorDesc::new(vec![4 * key_len as usize], DType::F16));
        g.push(Op::Linear {
            x: hn,
            weight: wlin,
            dst: mla_k16,
            m: rows,
            in_f: 8,
            out_f: key_len,
            w_off: 0,
        });
        g.push(Op::CopyStrided {
            src: mla_k16,
            src_off: 0,
            src_stride: key_len,
            dst: kv_cmpr,
            dst_off: 0,
            dst_stride: kv_lora,
            rows,
            n: kv_lora,
        });
        g.push(Op::RmsNorm {
            x: kv_cmpr,
            weight: w,
            dst: kv_cmpr,
            rows,
            dim: kv_lora,
            eps: 1e-6,
        });
        g.push(Op::CopyStrided {
            src: kv_cmpr,
            src_off: 0,
            src_stride: kv_lora,
            dst: mla_k16,
            dst_off: 0,
            dst_stride: key_len,
            rows,
            n: kv_lora,
        });
        g.push(Op::CopyStrided {
            src: mla_k16,
            src_off: kv_lora,
            src_stride: key_len,
            dst: kv_rope,
            dst_off: 0,
            dst_stride: qk_rope,
            rows,
            n: qk_rope,
        });
        g.push(Op::Rope {
            x: kv_rope,
            positions: pos,
            dst: kv_rope,
            rows,
            n_head: 1,
            head_dim: qk_rope,
            rope_dim: qk_rope,
            theta: 1e4,
            freq_factors: None,
            neox: false,
            backward: false,
            x_stride: 0,
            x_off: 0,
            bias: None,
        });
        g.push(Op::CopyStrided {
            src: kv_rope,
            src_off: 0,
            src_stride: qk_rope,
            dst: mla_k16,
            dst_off: kv_lora,
            dst_stride: key_len,
            rows,
            n: qk_rope,
        });
        g.push(Op::WriteKv {
            src: mla_k16,
            cache,
            rows,
            row_stride: key_len,
            pos: 1,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let p = plan_cpu_fusions(&g);
        assert!(p.mla_kv.contains_key(&2));
        for j in [1, 3, 4, 5, 6, 7] {
            assert!(p.skip.contains(&j), "mla_kv skip {j}");
        }

        // Indexer key: Copy, LayerNorm (anchor at 1), Rope, WriteKv.
        let (rows, hd, rd) = (2u32, 8u32, 4u32);
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let ix_k = g.internal(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let b = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let cache = g.input(TensorDesc::new(vec![4 * hd as usize], DType::F16));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: ix_k,
            dst_off: 0,
            n: rows * hd,
        });
        g.push(Op::LayerNorm {
            x: ix_k,
            weight: w,
            bias: b,
            dst: ix_k,
            rows,
            dim: hd,
            eps: 1e-6,
        });
        g.push(Op::Rope {
            x: ix_k,
            positions: pos,
            dst: ix_k,
            rows,
            n_head: 1,
            head_dim: hd,
            rope_dim: rd,
            theta: 1e4,
            freq_factors: None,
            neox: true,
            backward: false,
            x_stride: 0,
            x_off: 0,
            bias: None,
        });
        g.push(Op::WriteKv {
            src: ix_k,
            cache,
            rows,
            row_stride: hd,
            pos: 1,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let p = plan_cpu_fusions(&g);
        assert!(p.indexer_kv.contains_key(&1));
        assert!(p.skip.contains(&2) && p.skip.contains(&3));

        // Query: Copy, Rope (anchor at 1), MulVec.
        let (rows, nh, hd, rd) = (2u32, 3u32, 8u32, 4u32);
        let n = (rows * nh * hd) as usize;
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![n], DType::F32));
        let ix_q = g.internal(TensorDesc::new(vec![n], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let gain = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: ix_q,
            dst_off: 0,
            n: n as u32,
        });
        g.push(Op::Rope {
            x: ix_q,
            positions: pos,
            dst: ix_q,
            rows,
            n_head: nh,
            head_dim: hd,
            rope_dim: rd,
            theta: 1e4,
            freq_factors: None,
            neox: true,
            backward: false,
            x_stride: 0,
            x_off: 0,
            bias: None,
        });
        g.push(Op::MulVec {
            x: ix_q,
            vec: gain,
            dst: ix_q,
            rows: rows * nh,
            n: hd,
        });
        let p = plan_cpu_fusions(&g);
        assert_eq!(p.rope_gain.get(&1), Some(&2));
        assert!(p.skip.contains(&2));

        // Indexer score: LightningIndexer (anchor at 0), TopkMask.
        let (rows, kv_len, nh, hd, top_k) = (2u32, 6u32, 2u32, 8u32, 3u32);
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![(rows * nh * hd) as usize], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![8 * hd as usize], DType::F16));
        let weights = g.input(TensorDesc::new(vec![(rows * nh) as usize], DType::F32));
        let topk = g.internal(TensorDesc::new(vec![(rows * top_k) as usize], DType::I32));
        let mask = g.internal(TensorDesc::new(vec![(rows * kv_len) as usize], DType::F32));
        g.push(Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst: topk,
            rows,
            kv_len,
            n_head: nh,
            head_dim: hd,
            top_k,
            scale: 0.5,
            pos: 4,
            block_ratio: 1,
        });
        g.push(Op::TopkMask {
            idx: topk,
            dst: mask,
            rows,
            kv_len,
            top_k,
            block_ratio: 1,
            pos: 4,
            select_tail: false,
        });
        let p = plan_cpu_fusions(&g);
        assert_eq!(p.indexer_mask.get(&0), Some(&1));
        assert!(p.skip.contains(&1));
    }
}
