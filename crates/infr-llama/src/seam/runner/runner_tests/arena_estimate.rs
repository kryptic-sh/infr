//! CPU-only activation arena sizing estimate over real runner graphs.
//!
//! Builds the runner's actual prefill and decode graphs from model configs (no GGUF files, no
//! GPU), derives `Internal` tensor lifetimes from `Op::io`, computes the separate-buffer baseline
//! at `alloc_scratch`'s padded sizes, the live-bytes lower bound, a greedy 256-byte-aligned
//! first-fit placement, modeled op-internal scratch beside an exclusion list, the
//! `dense_act_reserve_at` comparison (including extra cached experts on Qwen3-30B-A3B), and the
//! list of every `Internal` tensor read before a full write.

use super::super::build::{BuildArgs, BuildCx, build_graph};
use super::super::setup::model_dims;
use crate::Config;
use crate::sampling::Sampler;
use crate::seam::{
    PlacementPins, PlacementScope, dense_act_reserve_at, dense_act_reserve_for, logits_row_bytes,
};
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::fusion::{FusionCfg, KvWriteMode, LinearAddCfg, MlaIndexerFolds, plan_fusions};
use infr_core::graph::{
    Activation, AttnMask, ExtraScratch, Graph, MoeGating, Op, TensorKind, plan_arena_with_scratch,
};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::tier::{ATTN_MROWS_CHUNK, ATTN_SPLIT, adaptive_chunk, cap_chunk_count};
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashSet};

/// Conservative Vulkan `minStorageBufferOffsetAlignment` (spec worst-case ceiling).
const ARENA_ALIGN: usize = 256;

/// Default discrete-GPU prefill micro-batch (`placement::default_ubatch_rows`).
const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// Context depths evaluated by the report.
const REPORT_DEPTHS: [usize; 3] = [0, 16_384, 32_768];

/// Maximum split-K prefill partitions (`infr_vulkan::tuning::ATTN_PREFILL_MAX_SPLITS`).
const ATTN_PREFILL_MAX_SPLITS: usize = 8;

/// Non-flash attention KV tile width (`infr_vulkan::recorder::NONFA_KV_TILE`).
const NONFA_KV_TILE: usize = 256;

/// Maximum single storage buffer binding for non-flash score tiles.
const NONFA_TILE_BIND_MAX_BYTES: usize = u32::MAX as usize;

/// Attention split-K constants mirrored from `infr_vulkan::adapter` (`ATTN_PARTIAL_MAX_CHUNK`,
/// `ATTN_MAX_CHUNKS`).
const ATTN_PARTIAL_MAX_CHUNK: usize = 1024;
const ATTN_MAX_CHUNKS: usize = 1024;

/// The router's attention row floors on a device without the 16x16x16 f16 coopmat tile, as the
/// shipped tuning rows set them (`attn_flash.min_kv_deep`, `attn_nc_fa.min_head_rows`,
/// `attn_mrows.*`; `tuning/families/attention.rs` and `table.toml`'s class/device rows).
#[derive(Clone, Copy, Debug)]
struct NoTileFloors {
    name: &'static str,
    flash_min_rows: usize,
    flash_min_head_rows: usize,
    flash_min_kv_deep: usize,
    nc_fa_min_head_rows: usize,
    mrows_min_rows: usize,
    mrows_min_kv: usize,
    decode_min_chunk: usize,
    canvas_chunks: usize,
}

/// The shipped floor sets that move an attention gate on a device with no score tile.
const NO_TILE_FLOORS: [NoTileFloors; 4] = [
    NoTileFloors {
        name: "defaults",
        flash_min_rows: 8,
        flash_min_head_rows: 64,
        flash_min_kv_deep: 8192,
        nc_fa_min_head_rows: 24,
        mrows_min_rows: 12,
        mrows_min_kv: 8192,
        decode_min_chunk: 64,
        canvas_chunks: 3,
    },
    NoTileFloors {
        name: "intel-xe-lp-anv-integrated-attn-depth-short",
        flash_min_rows: 8,
        flash_min_head_rows: 64,
        flash_min_kv_deep: 1024,
        nc_fa_min_head_rows: 16,
        mrows_min_rows: 2,
        mrows_min_kv: 2048,
        decode_min_chunk: 64,
        canvas_chunks: 3,
    },
    NoTileFloors {
        name: "amd-proprietary-rdna2-integrated-attn-depth-short",
        flash_min_rows: 8,
        flash_min_head_rows: 64,
        flash_min_kv_deep: 1024,
        nc_fa_min_head_rows: 24,
        mrows_min_rows: 4,
        mrows_min_kv: 2048,
        decode_min_chunk: 64,
        canvas_chunks: 3,
    },
    NoTileFloors {
        name: "nvidia-mx550-attn-depth-short",
        flash_min_rows: 8,
        flash_min_head_rows: 64,
        flash_min_kv_deep: 8192,
        nc_fa_min_head_rows: 28,
        mrows_min_rows: 2,
        mrows_min_kv: 1024,
        decode_min_chunk: 64,
        canvas_chunks: 3,
    },
];

/// Which attention scratch the op-scratch model attributes. `TilePriced` is the tile-price model
/// the default-pin coverage test uses; `NoTile` routes each attention op the way the adapter does
/// on a device with no f16 coopmat tile (`route.rs`'s `static_route_with` ladder).
#[derive(Clone, Copy, Debug)]
enum AttentionScratchModel {
    TilePriced,
    NoTile(NoTileFloors),
}

/// Exact mirror of `infr_vulkan::adapter::alloc_scratch`'s per-tensor padded byte size.
fn alloc_scratch_bytes(desc: &TensorDesc) -> usize {
    let numel = desc.numel();
    let padded = match desc.shape.first() {
        Some(&rows) if rows > 0 => rows.div_ceil(64) * 64 * (numel / rows),
        _ => numel,
    };
    desc.dtype
        .dense_bytes(padded)
        .expect("internal tensor must be a dense dtype")
        .max(4)
}

/// Whether `op` overwrites all `dst_numel` elements of `tid` without reading its prior contents.
fn is_clean_full_write(op: &Op, tid: TensorId, dst_numel: usize, reads: &[TensorId]) -> bool {
    if reads.contains(&tid) {
        return false;
    }
    match *op {
        Op::Copy {
            dst, dst_off, n, ..
        } if dst == tid => dst_off == 0 && (n as usize) >= dst_numel,
        Op::CopyStrided {
            dst,
            dst_off,
            dst_stride,
            rows,
            n,
            ..
        } if dst == tid => {
            dst_off == 0 && dst_stride == n && (rows as usize * n as usize) >= dst_numel
        }
        Op::GatherRows { dst, .. } | Op::RmsNormAdd { dst, .. } if dst == tid => false,
        _ => true,
    }
}

/// One inclusive live interval `[start, end]` in op indices, with its padded byte size.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LiveRange {
    bytes: usize,
    start: usize,
    end: usize,
}

/// One placed live range in an arena.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Placement {
    start: usize,
    end: usize,
    offset: usize,
    size: usize,
}

/// An `Internal` tensor read before any clean full write.
#[derive(Clone, Debug)]
struct ZeroFillNeed {
    tid: TensorId,
    op_idx: usize,
    op_kind: &'static str,
    bytes: usize,
    reason: &'static str,
}

/// Lifetime and placement summary for a set of live ranges.
#[derive(Clone, Copy, Debug)]
struct PlanStats {
    lower_bound: usize,
    greedy_bytes: usize,
}

/// Peak sum of simultaneously live bytes at any op index.
fn live_lower_bound(ranges: &[LiveRange]) -> usize {
    let mut events: Vec<(usize, i64)> = Vec::with_capacity(ranges.len() * 2);
    for r in ranges {
        events.push((r.start, r.bytes as i64));
        events.push((r.end + 1, -(r.bytes as i64)));
    }
    // Process frees before new allocations only after end+1, so sorting by (op, delta)
    // puts negative deltas first at the same timestamp (end_a + 1 == start_b).
    events.sort_unstable();
    let mut cur: i64 = 0;
    let mut peak: i64 = 0;
    let mut i = 0;
    while i < events.len() {
        let t = events[i].0;
        while i < events.len() && events[i].0 == t {
            cur += events[i].1;
            i += 1;
        }
        if cur > peak {
            peak = cur;
        }
    }
    peak as usize
}

/// Greedy size-descending first-fit placement with `align`-byte offset alignment.
/// Returns `(total_arena_bytes, placements)`.
fn greedy_place(ranges: &[LiveRange], align: usize) -> (usize, Vec<Placement>) {
    let mut order: Vec<usize> = (0..ranges.len()).collect();
    order.sort_unstable_by_key(|&i| (Reverse(ranges[i].bytes), ranges[i].start, ranges[i].end));

    let mut placed: Vec<Placement> = Vec::with_capacity(ranges.len());
    let mut active_spans: Vec<(usize, usize)> = Vec::new();
    let mut peak = 0usize;

    for idx in order {
        let r = &ranges[idx];
        let size = r.bytes.next_multiple_of(align);
        active_spans.clear();
        for p in &placed {
            if p.start <= r.end && r.start <= p.end {
                active_spans.push((p.offset, p.offset + p.size));
            }
        }
        active_spans.sort_unstable();
        let mut candidate = 0usize;
        for &(occ_start, occ_end) in &active_spans {
            if candidate + size <= occ_start {
                break;
            }
            if candidate < occ_end {
                candidate = occ_end.next_multiple_of(align);
            }
        }
        placed.push(Placement {
            start: r.start,
            end: r.end,
            offset: candidate,
            size,
        });
        peak = peak.max(candidate + size);
    }
    (peak, placed)
}

/// Verify that no two placements whose op intervals intersect share any byte in the arena,
/// and every offset is `align`-aligned.
fn assert_placements_valid(placed: &[Placement], align: usize) {
    for (i, a) in placed.iter().enumerate() {
        assert_eq!(
            a.offset % align,
            0,
            "offset {} not {align}-aligned",
            a.offset
        );
        for b in &placed[i + 1..] {
            let time_overlap = a.start <= b.end && b.start <= a.end;
            if time_overlap {
                let byte_overlap = a.offset < b.offset + b.size && b.offset < a.offset + a.size;
                assert!(
                    !byte_overlap,
                    "live overlap: [{}, {}] @ {}..{} vs [{}, {}] @ {}..{}",
                    a.start,
                    a.end,
                    a.offset,
                    a.offset + a.size,
                    b.start,
                    b.end,
                    b.offset,
                    b.offset + b.size,
                );
            }
        }
    }
}

fn plan_stats(ranges: &[LiveRange]) -> (PlanStats, Vec<Placement>) {
    let lower_bound = live_lower_bound(ranges);
    let (greedy_bytes, placed) = greedy_place(ranges, ARENA_ALIGN);
    (
        PlanStats {
            lower_bound,
            greedy_bytes,
        },
        placed,
    )
}

/// Extract whole-tensor `[first_use, last_use]` ranges, per-overwrite def-use ranges,
/// separate-buffer totals, and zero-fill needs from `graph`.
struct InternalAnalysis {
    internal_count: usize,
    dead_count: usize,
    separate_all_bytes: usize,
    dead_bytes: usize,
    whole_id_ranges: Vec<LiveRange>,
    per_def_ranges: Vec<LiveRange>,
    zero_fill: Vec<ZeroFillNeed>,
}

fn analyze_internals(graph: &Graph) -> InternalAnalysis {
    let n = graph.tensors.len();
    let mut is_internal = vec![false; n];
    let mut padded_bytes = vec![0usize; n];
    let mut internal_count = 0usize;
    let mut separate_all_bytes = 0usize;
    for (i, decl) in graph.tensors.iter().enumerate() {
        if matches!(decl.kind, TensorKind::Internal) {
            let b = alloc_scratch_bytes(&decl.desc);
            is_internal[i] = true;
            padded_bytes[i] = b;
            internal_count += 1;
            separate_all_bytes += b;
        }
    }

    let mut whole_span: Vec<Option<(usize, usize)>> = vec![None; n];
    let mut active_def: Vec<Option<LiveRange>> = vec![None; n];
    let mut per_def_ranges: Vec<LiveRange> = Vec::new();
    let mut fully_written = vec![false; n];
    let mut zero_fill_seen = vec![false; n];
    let mut zero_fill: Vec<ZeroFillNeed> = Vec::new();

    for (op_idx, op) in graph.ops.iter().enumerate() {
        let (reads, writes) = op.io();

        // Zero-fill check before applying this op's writes.
        for &tid in &reads {
            let i = tid.0 as usize;
            if is_internal[i] && !fully_written[i] && !zero_fill_seen[i] {
                zero_fill_seen[i] = true;
                let reason = if writes.contains(&tid) {
                    "in-place read-modify-write before full write"
                } else {
                    "read before full write"
                };
                zero_fill.push(ZeroFillNeed {
                    tid,
                    op_idx,
                    op_kind: op.kind(),
                    bytes: padded_bytes[i],
                    reason,
                });
            }
        }

        // Collect the unique Internal tensors touched by this op.
        let mut touched: Vec<TensorId> = Vec::new();
        for &tid in reads.iter().chain(&writes) {
            if is_internal[tid.0 as usize] && !touched.contains(&tid) {
                touched.push(tid);
            }
        }

        for tid in touched {
            let i = tid.0 as usize;
            whole_span[i] = Some(match whole_span[i] {
                Some((s, _)) => (s, op_idx),
                None => (op_idx, op_idx),
            });

            let is_write = writes.contains(&tid);
            let clean_full =
                is_write && is_clean_full_write(op, tid, graph.tensors[i].desc.numel(), &reads);
            if clean_full {
                fully_written[i] = true;
                if let Some(prev) = active_def[i].take() {
                    per_def_ranges.push(prev);
                }
                active_def[i] = Some(LiveRange {
                    bytes: padded_bytes[i],
                    start: op_idx,
                    end: op_idx,
                });
            } else {
                match &mut active_def[i] {
                    Some(r) => r.end = op_idx,
                    None => {
                        active_def[i] = Some(LiveRange {
                            bytes: padded_bytes[i],
                            start: op_idx,
                            end: op_idx,
                        });
                    }
                }
            }
        }
    }

    for r in active_def.into_iter().flatten() {
        per_def_ranges.push(r);
    }

    let mut whole_id_ranges = Vec::new();
    let mut dead_count = 0usize;
    let mut dead_bytes = 0usize;
    for i in 0..n {
        if !is_internal[i] {
            continue;
        }
        if let Some((start, end)) = whole_span[i] {
            whole_id_ranges.push(LiveRange {
                bytes: padded_bytes[i],
                start,
                end,
            });
        } else {
            dead_count += 1;
            dead_bytes += padded_bytes[i];
        }
    }

    InternalAnalysis {
        internal_count,
        dead_count,
        separate_all_bytes,
        dead_bytes,
        whole_id_ranges,
        per_def_ranges,
        zero_fill,
    }
}

/// Modeled op-internal scratch allocations for a graph:
/// - `pooled_today_bytes`: sum over distinct `(tag, bytes)` keys held simultaneously by
///   `ScratchPool` for the whole `execute`.
/// - `per_op_ranges`: one `[op_idx, op_idx]` live range per modeled scratch buffer of each op.
struct OpScratchAnalysis {
    pooled_today_bytes: usize,
    peak_single_op_bytes: usize,
    per_op_ranges: Vec<LiveRange>,
}

/// The ops `plan_fusions` absorbs with every fold on. The scratches this model books are held at
/// least as long as under a device with folds off, though not every op it absorbs is among these:
/// without `linear_add`, `add_rms_norm` takes an `RmsNorm` this plan leaves. Nor do longer
/// lifetimes bound a device's arena, since first-fit placement is not monotone in them.
fn absorbed_ops(graph: &Graph) -> HashSet<usize> {
    plan_fusions(
        graph,
        &FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: &|_| true,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: Some(KvWriteMode::Full),
            add_rms_norm: true,
            moe_add: true,
            shared_expert_add: true,
            rmsnorm_act_quant: true,
            mla_indexer: MlaIndexerFolds {
                mla_kv: true,
                indexer_kv: true,
                rope_gain: true,
                indexer_mask: true,
            },
        },
    )
    .skip
}

fn analyze_op_scratch(graph: &Graph, attn: AttentionScratchModel) -> OpScratchAnalysis {
    let mut pool_keys: HashSet<(&'static str, usize)> = HashSet::new();
    let mut per_op_ranges: Vec<LiveRange> = Vec::new();
    let mut peak_single_op_bytes = 0usize;

    let add = |op_idx: usize,
               tag: &'static str,
               bytes: usize,
               op_sum: &mut usize,
               pool_keys: &mut HashSet<(&'static str, usize)>,
               per_op_ranges: &mut Vec<LiveRange>| {
        let b = bytes.max(4);
        pool_keys.insert((tag, b));
        *op_sum += b;
        per_op_ranges.push(LiveRange {
            bytes: b,
            start: op_idx,
            end: op_idx,
        });
    };

    for (op_idx, op) in graph.ops.iter().enumerate() {
        let mut op_sum = 0usize;
        match op {
            Op::Linear { m, in_f, .. } => {
                let rows = *m as usize;
                let k = *in_f as usize;
                let nblk = k.div_ceil(32);
                if rows > 1 {
                    let mpad = rows.div_ceil(64) * 64;
                    add(
                        op_idx,
                        "mmq_qa",
                        mpad * k,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "mmq_dact",
                        mpad * nblk * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "mmq_sact",
                        mpad * nblk * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                } else {
                    add(
                        op_idx,
                        "dec_qa",
                        k,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "dec_dact",
                        nblk * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "dec_sact",
                        nblk * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                }
            }
            Op::Attention {
                rows,
                kv_len,
                n_head,
                head_dim,
                mask,
                ..
            } => match attn {
                AttentionScratchModel::TilePriced => {
                    let r = *rows as usize;
                    let kv = *kv_len as usize;
                    let nh = *n_head as usize;
                    let hd = *head_dim as usize;
                    if r > 1 {
                        let mpad = r.div_ceil(64) * 64;
                        if hd == 128 && matches!(mask, AttnMask::Causal) {
                            add(
                                op_idx,
                                "flash_po",
                                ATTN_PREFILL_MAX_SPLITS * mpad * nh * hd * 4,
                                &mut op_sum,
                                &mut pool_keys,
                                &mut per_op_ranges,
                            );
                            add(
                                op_idx,
                                "flash_pm",
                                ATTN_PREFILL_MAX_SPLITS * mpad * nh * 4,
                                &mut op_sum,
                                &mut pool_keys,
                                &mut per_op_ranges,
                            );
                            add(
                                op_idx,
                                "flash_pl",
                                ATTN_PREFILL_MAX_SPLITS * mpad * nh * 4,
                                &mut op_sum,
                                &mut pool_keys,
                                &mut per_op_ranges,
                            );
                        } else {
                            let kv_span = match mask {
                                AttnMask::SlidingWindow(w) => kv.min(*w + r),
                                _ => kv,
                            };
                            let kv_pad = kv_span.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
                            let s_bytes = (nh * mpad * kv_pad * 4).min(NONFA_TILE_BIND_MAX_BYTES);
                            let pv_bytes = ATTN_PREFILL_MAX_SPLITS * mpad * nh * hd * 4;
                            add(
                                op_idx,
                                "nonfa_s",
                                s_bytes,
                                &mut op_sum,
                                &mut pool_keys,
                                &mut per_op_ranges,
                            );
                            add(
                                op_idx,
                                "nonfa_pv",
                                pv_bytes,
                                &mut op_sum,
                                &mut pool_keys,
                                &mut per_op_ranges,
                            );
                        }
                    } else {
                        let n_chunks = kv.div_ceil(256).clamp(1, 32);
                        add(
                            op_idx,
                            "split_pm",
                            nh * n_chunks * 4,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                        add(
                            op_idx,
                            "split_pl",
                            nh * n_chunks * 4,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                        add(
                            op_idx,
                            "split_pacc",
                            nh * n_chunks * hd * 4,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                    }
                }
                AttentionScratchModel::NoTile(floors) => {
                    if let Some((pm, pl, pacc)) = no_tile_attention_scratch(graph, op, floors) {
                        add(
                            op_idx,
                            "split_pm",
                            pm,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                        add(
                            op_idx,
                            "split_pl",
                            pl,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                        add(
                            op_idx,
                            "split_pacc",
                            pacc,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                    }
                }
            },
            Op::MoeFfn {
                x,
                ne,
                n_expert,
                n_used,
                n_ff_exp,
                fused_gate_up,
                ..
            } => {
                let ne_u = *ne as usize;
                let rows = graph.tensors[x.0 as usize].desc.numel() / ne_u.max(1);
                let nff = *n_ff_exp as usize;
                let n_used_u = *n_used as usize;
                if rows > 1 {
                    let n_pairs = rows * n_used_u;
                    let npad = n_pairs.div_ceil(64) * 64 + 64;
                    let gu_w = if *fused_gate_up { 2 * nff } else { nff };
                    add(
                        op_idx,
                        "moe_qa",
                        npad * ne_u,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_qda",
                        npad * (ne_u / 32) * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_qsa",
                        npad * (ne_u / 32) * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_ge",
                        npad * gu_w * 4,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    if !*fused_gate_up {
                        add(
                            op_idx,
                            "moe_ue",
                            npad * nff * 4,
                            &mut op_sum,
                            &mut pool_keys,
                            &mut per_op_ranges,
                        );
                    }
                    add(
                        op_idx,
                        "moe_ae",
                        npad * nff * 4,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_dqa",
                        npad * nff,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_dda",
                        npad * (nff / 32) * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_dsa",
                        npad * (nff / 32) * 2,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_ye",
                        npad * ne_u * 4,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                } else {
                    add(
                        op_idx,
                        "moe_route_logits",
                        *n_expert as usize * 4,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                    add(
                        op_idx,
                        "moe_route_wts",
                        n_used_u * 4,
                        &mut op_sum,
                        &mut pool_keys,
                        &mut per_op_ranges,
                    );
                }
            }
            _ => {}
        }
        peak_single_op_bytes = peak_single_op_bytes.max(op_sum);
    }

    let pooled_today_bytes: usize = pool_keys.iter().map(|&(_, b)| b).sum();
    // As the adapter's planner does: a producer's scratch stays live through the ops fused into
    // its dispatch. The `Copy` a V-norm KV write folds and the first `CopyStrided` of an MLA key
    // write belong to the anchor after them, so the op ahead holds its scratch one op longer than
    // it needs, which is safe.
    let absorbed = absorbed_ops(graph);
    for r in &mut per_op_ranges {
        while absorbed.contains(&(r.end + 1)) {
            r.end += 1;
        }
    }

    OpScratchAnalysis {
        pooled_today_bytes,
        peak_single_op_bytes,
        per_op_ranges,
    }
}

/// The split-K scratch one attention op allocates on a device with no f16 coopmat tile, as
/// `(split_pm, split_pl, split_pacc)` bytes, or `None` when the router picks a tier that holds no
/// op-scoped scratch (`attn_nc_fa`) or no split-K. Mirrors `route.rs`'s `static_route_with` ladder
/// for `caps.f16_coopmat == false` under the default `nc_fa` and `attn_mrows.mode = auto` settings.
fn no_tile_attention_scratch(
    graph: &Graph,
    op: &Op,
    floors: NoTileFloors,
) -> Option<(usize, usize, usize)> {
    let Op::Attention {
        k_cache,
        v_cache,
        rows,
        kv_len,
        n_head,
        n_kv,
        head_dim,
        mask,
        pos,
        ..
    } = op
    else {
        return None;
    };
    let (rows, kv_len, nh, nkv, hd, pos) = (
        *rows as usize,
        *kv_len as usize,
        *n_head as usize,
        *n_kv as usize,
        *head_dim as usize,
        *pos as usize,
    );
    let kd = &graph.tensors[k_cache.0 as usize].desc;
    let vd = &graph.tensors[v_cache.0 as usize].desc;
    let kv_q8 = kd.dtype == DType::Q8_0 || vd.dtype == DType::Q8_0;
    let att_cap_rows = kd.numel() / (nkv * hd).max(1);
    let canvas = matches!(mask, AttnMask::Canvas { .. });
    let swa_window = match mask {
        AttnMask::SlidingWindow(w) => *w,
        _ => 0,
    };
    let batched_attn =
        batched_attn_no_tile(rows, nkv, hd, kv_len, att_cap_rows, canvas, kv_q8, floors);
    let swa_base = if swa_window > 0 && !batched_attn && !canvas {
        (pos + 1).saturating_sub(swa_window)
    } else {
        0
    };
    let span = kv_len.saturating_sub(swa_base);
    if !canvas
        && hd.is_multiple_of(4)
        && hd <= 512
        && !kv_q8
        && small_m_deep_no_tile(rows, nkv, kv_len, floors.nc_fa_min_head_rows, floors)
    {
        return None;
    }
    let ring_past = swa_window > 0 && kv_len > att_cap_rows;
    let nonfa_read_rows = kv_len.div_ceil(NONFA_KV_TILE) * NONFA_KV_TILE;
    let cap_short = nonfa_read_rows > att_cap_rows;
    let chunk = split_chunk_no_tile(
        rows,
        kv_len,
        canvas,
        batched_attn,
        span,
        ring_past,
        cap_short,
        floors,
    );
    let chunk_max = if batched_attn {
        ATTN_MROWS_CHUNK
    } else {
        ATTN_PARTIAL_MAX_CHUNK
    };
    let forced = rows < 64 || canvas || ring_past || cap_short;
    let split_ok = forced
        && chunk <= chunk_max
        && span > chunk
        && hd.is_multiple_of(4)
        && hd <= 512
        && (rows == 1 || !kv_q8);
    if !split_ok {
        return None;
    }
    let n_chunks = span.div_ceil(chunk.max(1));
    Some((
        rows * nh * n_chunks * 4,
        rows * nh * n_chunks * 4,
        rows * nh * n_chunks * hd * 4,
    ))
}

/// `choose.rs`'s `batched_attn_ok` with `attn_mrows.mode = auto` and no MTP verify batch.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of this routing decision"
)]
fn batched_attn_no_tile(
    rows: usize,
    nkv: usize,
    hd: usize,
    kv_len: usize,
    att_cap_rows: usize,
    canvas: bool,
    kv_q8: bool,
    floors: NoTileFloors,
) -> bool {
    rows >= 2
        && hd <= 128
        && kv_len <= att_cap_rows
        && kv_len <= ATTN_MROWS_CHUNK * ATTN_MAX_CHUNKS
        && !canvas
        && !kv_q8
        && kv_len >= floors.mrows_min_kv
        && (rows >= floors.mrows_min_rows
            || (rows >= 8 && hd == 128 && rows.saturating_mul(nkv) < floors.flash_min_head_rows))
}

/// `choose.rs`'s `small_m_deep_covers`: 64 rows always, fewer from `flash_min_rows` at
/// `flash_min_kv_deep` keys once `rows * nkv` reaches `min_head_rows`.
fn small_m_deep_no_tile(
    rows: usize,
    nkv: usize,
    kv_len: usize,
    min_head_rows: usize,
    floors: NoTileFloors,
) -> bool {
    rows >= 64
        || (rows >= floors.flash_min_rows
            && kv_len >= floors.flash_min_kv_deep
            && rows.saturating_mul(nkv) >= min_head_rows)
}

/// `route.rs`'s `split_chunk` for a device with no coopmat tiers (`nonfa_too_big` false, MTP
/// verify false).
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is one input of the routing decision"
)]
fn split_chunk_no_tile(
    rows: usize,
    kv_len: usize,
    canvas: bool,
    batched_attn: bool,
    span: usize,
    ring_past: bool,
    cap_short: bool,
    floors: NoTileFloors,
) -> usize {
    let chunk = if canvas && kv_len >= 2 {
        let n = floors.canvas_chunks.max(1);
        kv_len
            .div_ceil(n)
            .min(kv_len - 1)
            .clamp(1, ATTN_PARTIAL_MAX_CHUNK)
    } else if batched_attn {
        ATTN_MROWS_CHUNK
    } else if (ring_past || cap_short) && rows >= 64 {
        512
    } else if rows == 1 {
        (span / 32).clamp(floors.decode_min_chunk.max(1), 512)
    } else {
        adaptive_chunk(span, &ATTN_SPLIT)
    };
    cap_chunk_count(span, chunk, ATTN_MAX_CHUNKS)
}

/// Complete estimate for one `(model, pass, depth)` graph.
struct GraphEstimate {
    internals: InternalAnalysis,
    whole_id: PlanStats,
    per_def: PlanStats,
    op_scratch: OpScratchAnalysis,
    combined: PlanStats,
    combined_whole_id: PlanStats,
}

fn estimate_graph(graph: &Graph) -> GraphEstimate {
    estimate_graph_with(graph, AttentionScratchModel::TilePriced)
}

fn estimate_graph_with(graph: &Graph, attn: AttentionScratchModel) -> GraphEstimate {
    let internals = analyze_internals(graph);
    let (whole_id, whole_placed) = plan_stats(&internals.whole_id_ranges);
    assert_placements_valid(&whole_placed, ARENA_ALIGN);

    let (per_def, per_def_placed) = plan_stats(&internals.per_def_ranges);
    assert_placements_valid(&per_def_placed, ARENA_ALIGN);

    let op_scratch = analyze_op_scratch(graph, attn);
    let mut combined_ranges = internals.per_def_ranges.clone();
    combined_ranges.extend(op_scratch.per_op_ranges.iter().cloned());
    let (combined, combined_placed) = plan_stats(&combined_ranges);
    assert_placements_valid(&combined_placed, ARENA_ALIGN);

    let mut whole_combined_ranges = internals.whole_id_ranges.clone();
    whole_combined_ranges.extend(op_scratch.per_op_ranges.iter().cloned());
    let (combined_whole_id, whole_combined_placed) = plan_stats(&whole_combined_ranges);
    assert_placements_valid(&whole_combined_placed, ARENA_ALIGN);

    GraphEstimate {
        internals,
        whole_id,
        per_def,
        op_scratch,
        combined,
        combined_whole_id,
    }
}

/// Model fixture for CPU-only graph construction (no GGUF files on disk).
struct ModelSpec {
    name: &'static str,
    cfg: Config,
    untied_lm: bool,
    fuse_gu: bool,
    shexp_wgu: bool,
    rope_freqs_len: Option<usize>,
    /// Whether the layers carry `attn_v`; without it V is a copy of K.
    has_wv: bool,
    /// Whether one weight projects Q, K and V together, as the session does for a file whose
    /// three share a quantized dtype.
    fuse_qkv: bool,
}

fn weight_layout(spec: &ModelSpec, gpu_embed: bool) -> (usize, crate::seam::weights::WeightLayout) {
    let c = &spec.cfg;
    let mut layers = Vec::with_capacity(c.n_layer);
    let mut count = 0usize;
    for l in 0..c.n_layer {
        let start = count;
        count += 1; // attn_norm
        if c.is_qwen35_delta_layer(l) {
            count += 9;
        } else if c.is_shortconv_layer(l) {
            count += 3;
        } else if c.deepseek2 {
            // q (or q_a, its norm and q_b), kv_a, its norm, k_b, v_b, output
            count += if c.is_lite { 6 } else { 8 };
        } else {
            // q, k, v (split; Q4_K_M mixes V dtype), or the one weight of all three
            count += if spec.fuse_qkv {
                1
            } else {
                2 + usize::from(spec.has_wv)
            };
            if c.qkv_bias {
                count += 3;
            }
            if c.qk_norm {
                count += 2;
            }
            count += 1; // wo
            if c.lfm3 {
                count += 1; // attn_gate
            }
        }
        if c.sub_norm && !c.is_qwen35_delta_layer(l) {
            count += 1;
        }
        if c.sandwich_norm {
            count += 1; // post_attn
        }
        count += 1; // ffn_norm
        if c.moe.is_some() && c.is_moe_layer(l) {
            count += 4; // router + gate/up/down exps
            if c.shexp_ff > 0 {
                if c.shexp_gated {
                    count += 1; // shared-expert gate_inp
                }
                count += if spec.shexp_wgu { 2 } else { 3 }; // wgu+wdown, or gate+up+down
            }
        } else if spec.fuse_gu {
            count += 2; // wgu + wdown
        } else {
            count += 3; // wgate + wup + wdown
        }
        if c.sub_norm {
            count += 1;
        }
        if c.sandwich_norm {
            count += 1; // post_ffw
        }
        if c.n_embd_per_layer > 0 {
            count += 3;
        }
        layers.push(start..count);
    }
    count += 2; // output_norm + lm_head
    count += usize::from(c.gemma4); // the V-norm's unit weight
    if gpu_embed && spec.untied_lm {
        count += 1; // token_embd
    }
    (
        count,
        crate::seam::weights::WeightLayout {
            layers,
            exl3_sign_start: count,
            exl3_weights: Vec::new(),
            dense_2: None,
            dense_3: None,
            weight_scales: std::collections::HashMap::new(),
            layer_has_in_scale: vec![false; c.n_layer],
            layer_has_down_scale: vec![false; c.n_layer],
        },
    )
}

fn build_model_graph(spec: &ModelSpec, batch: usize, start_pos: usize, max_ctx: usize) -> Graph {
    build_model_graph_for(spec, batch, start_pos, max_ctx, false)
}

fn build_model_graph_with(
    spec: &ModelSpec,
    batch: usize,
    start_pos: usize,
    max_ctx: usize,
    span: Option<std::ops::Range<usize>>,
) -> (Graph, super::super::DecodeHandles) {
    build_model_graph_for_span(spec, batch, start_pos, max_ctx, span, false)
}

fn build_model_graph_for(
    spec: &ModelSpec,
    batch: usize,
    start_pos: usize,
    max_ctx: usize,
    denoise: bool,
) -> Graph {
    let span = if batch > 1 {
        Some(0..spec.cfg.n_layer)
    } else {
        None
    };
    build_model_graph_for_span(spec, batch, start_pos, max_ctx, span, denoise).0
}

fn build_model_graph_for_span(
    spec: &ModelSpec,
    batch: usize,
    start_pos: usize,
    max_ctx: usize,
    span: Option<std::ops::Range<usize>>,
    denoise: bool,
) -> (Graph, super::super::DecodeHandles) {
    let cpu = infr_cpu::CpuBackend::new();
    let dims = model_dims(&spec.cfg);
    let n = spec.cfg.n_layer;
    let gpu_embed = true;
    let (slot_count, layout) = weight_layout(spec, gpu_embed);
    let mut wspecs = vec![(DType::Q4K, 32); slot_count];
    if spec.cfg.gemma4 {
        // The V-norm's unit weight, the walk's last slot, is F32 as the runner uploads it: the
        // planner folds the norm into its KV write only then.
        wspecs[slot_count - 1] = (DType::F32, spec.cfg.head_dim);
    }
    if spec.cfg.deepseek2 && spec.cfg.is_lite {
        // Likewise each layer's `attn_kv_a_norm`, after attn_norm, q and kv_a: the MLA key write
        // folds only with an F32 weight.
        for slots in &layout.layers {
            wspecs[slots.start + 3] = (DType::F32, spec.cfg.kv_lora_rank);
        }
    }
    let layer_has_epb = vec![false; n];
    let has_wv = vec![spec.has_wv; n];
    let has_wk = vec![true; n];
    let has_q_norm = vec![spec.cfg.qk_norm; n];
    let has_k_norm = vec![true; n];
    let has_q_norm_b = vec![false; n];
    let has_k_norm_b = vec![false; n];
    let has_layer0_attn_norm = true;
    let has_attn_norm_2 = vec![false; n];
    let has_attn_post_norm = vec![spec.cfg.sandwich_norm; n];
    let has_ffn_post_norm = vec![spec.cfg.sandwich_norm; n];
    let has_tok_embd = true;
    let has_lm_head = true;
    let has_tok_norm = false;
    let has_ffn_gate = vec![true; n];
    let has_fused_ffn_up = vec![false; n];
    let has_sinks = vec![spec.cfg.gpt_oss; n];
    let has_disk_wqkv = vec![false; n];
    let has_attn_gate = vec![spec.cfg.lfm3; n];
    let has_ssm_conv_bias = vec![spec.cfg.nemotron_h; n];
    let has_ssm_norm = vec![spec.cfg.nemotron_h || spec.cfg.falcon_h1; n];
    let has_attn_out_bias = vec![spec.cfg.attn_output_bias; n];
    let has_ffn_gate_bias = vec![false; n];
    let has_ffn_up_bias = vec![false; n];
    let has_ffn_down_bias = vec![false; n];
    let has_latent_moe = vec![spec.cfg.moe_latent_size > 0; n];
    let has_routed_norm = vec![false; n];
    let has_ungated_exps = vec![spec.cfg.nemotron_h; n];
    let out_scale = vec![None; n];
    let dec_out_scale = vec![None; n];
    let rf_buf: Option<(Box<dyn Buffer>, usize)> = spec.rope_freqs_len.map(|len| {
        let b = cpu
            .alloc(len * 4, BufferUsage::Weights)
            .expect("alloc dummy rope_freqs");
        (b, len)
    });
    let yff_buf: Option<(Box<dyn Buffer>, usize)> = None;

    let bx = BuildCx {
        c: &spec.cfg,
        e2b: dims.e2b,
        ne: dims.ne,
        nh: dims.nh,
        npl: dims.npl,
        nff: dims.nff,
        max_qrow: dims.max_qrow,
        max_kvrow: dims.max_kvrow,
        mla_qrow: dims.mla_qrow,
        mla_key_len: dims.mla_key_len,
        gemma4: dims.gemma4,
        act: dims.act,
        max_ctx,
        kv_ring: spec.cfg.swa_window > 0,
        ring_ubatch: DEFAULT_PREFILL_CHUNK,
        be: &cpu,
        k_fmt: DType::F16,
        v_fmt: DType::F16,
        rf_buf: &rf_buf,
        yff_buf: &yff_buf,
        gpu_ple: false,
        q4_ple: None,
        dsv41_engram: None,
        wspecs: &wspecs,
        layout: &layout,
        layer_has_epb: &layer_has_epb,
        has_wv: &has_wv,
        has_wk: &has_wk,
        has_q_norm: &has_q_norm,
        has_k_norm: &has_k_norm,
        has_q_norm_b: &has_q_norm_b,
        has_k_norm_b: &has_k_norm_b,
        has_layer0_attn_norm,
        has_attn_norm_2: &has_attn_norm_2,
        has_attn_post_norm: &has_attn_post_norm,
        has_ffn_post_norm: &has_ffn_post_norm,
        has_tok_embd,
        has_lm_head,
        has_tok_norm,
        has_ffn_gate: &has_ffn_gate,
        has_fused_ffn_up: &has_fused_ffn_up,
        has_sinks: &has_sinks,
        has_disk_wqkv: &has_disk_wqkv,
        has_attn_gate: &has_attn_gate,
        has_ssm_conv_bias: &has_ssm_conv_bias,
        has_ssm_norm: &has_ssm_norm,
        has_attn_out_bias: &has_attn_out_bias,
        has_ffn_gate_bias: &has_ffn_gate_bias,
        has_ffn_up_bias: &has_ffn_up_bias,
        has_ffn_down_bias: &has_ffn_down_bias,
        has_latent_moe: &has_latent_moe,
        has_routed_norm: &has_routed_norm,
        has_ungated_exps: &has_ungated_exps,
        has_type_embd: false,
        fuse_qkv: spec.fuse_qkv,
        fuse_gu: spec.fuse_gu,
        shexp_wgu: spec.shexp_wgu,
        gpu_embed,
        untied_lm: spec.untied_lm,
        delta_strided_ok: true,
        attn_strided_ok: true,
        attn_bias_ok: true,
        fuse_gated_rmsnorm: true,
        out_scale: &out_scale,
        dec_out_scale: &dec_out_scale,
        route_ask: None,
        sampler: Sampler::default(),
        gpu_penalties: None,
    };

    let is_prefill = batch > 1;
    let args = BuildArgs {
        batch,
        start_pos,
        logits_rows: if denoise {
            batch
        } else if is_prefill {
            0
        } else {
            1
        },
        denoise,
        gpu_sc: None,
        dyn_sc_scale: false,
        h_rows: 0,
        gpu_argmax: !denoise && !is_prefill,
        gpu_sample: false,
        gpu_penalties: false,
        copy_logits_to_host: false,
        use_ids: gpu_embed && !denoise,
        replay_only: false,
        mtp_verify: false,
        span,
        layer_taps: Vec::new(),
        shared_kv_tap: Vec::new(),
    };
    build_graph(&bx, args)
}

fn qwen3_8b_spec() -> ModelSpec {
    let n_layer = 36;
    ModelSpec {
        name: "Qwen3-8B",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 32,
            n_kv: 8,
            n_embd: 4096,
            n_ff: 12_288,
            n_ff_layers: vec![12_288; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 128,
            head_dim_swa: 128,
            n_kv_swa: 8,
            rope_dim: 128,
            rope_dim_swa: 128,
            rope_theta: 1_000_000.0,
            swa_rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            vocab: 151_936,
            qk_norm: true,
            ffn_act: Some(Activation::Silu),
            n_ctx_train: 40_960,
            ..Default::default()
        },
        untied_lm: true,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

fn qwen3_30b_a3b_spec() -> ModelSpec {
    let n_layer = 48;
    ModelSpec {
        name: "Qwen3-30B-A3B",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 32,
            n_kv: 4,
            n_embd: 2048,
            n_ff: 6144,
            n_ff_layers: vec![6144; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 128,
            head_dim_swa: 128,
            n_kv_swa: 4,
            rope_dim: 128,
            rope_dim_swa: 128,
            rope_theta: 1_000_000.0,
            swa_rope_theta: 1_000_000.0,
            rms_eps: 1e-6,
            vocab: 151_936,
            qk_norm: true,
            ffn_act: Some(Activation::Silu),
            moe: Some(crate::MoeConfig {
                n_expert: 128,
                n_used: 8,
                n_ff_exp: 768,
                scale: 1.0,
                gating: MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            n_ctx_train: 40_960,
            ..Default::default()
        },
        untied_lm: true,
        fuse_gu: false,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

fn gemma3_12b_spec() -> ModelSpec {
    let n_layer = 48;
    ModelSpec {
        name: "gemma-3-12b",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 16,
            n_kv: 8,
            n_kv_swa: 8,
            n_embd: 3840,
            n_ff: 15_360,
            n_ff_layers: vec![15_360; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 256,
            head_dim_swa: 256,
            rope_dim: 256,
            rope_dim_swa: 256,
            rope_theta: 1_000_000.0,
            swa_rope_theta: 10_000.0,
            rms_eps: 1e-6,
            vocab: 262_208,
            qk_norm: true,
            gemma: true,
            sandwich_norm: true,
            ffn_act: Some(Activation::Gelu),
            swa_window: 1024,
            swa_pattern: 6,
            n_ctx_train: 131_072,
            ..Default::default()
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

fn qwen35_4b_spec() -> ModelSpec {
    let n_layer = 32;
    ModelSpec {
        name: "Qwen3.5-4B",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 16,
            n_kv: 4,
            n_kv_swa: 4,
            n_embd: 2560,
            n_ff: 9216,
            n_ff_layers: vec![9216; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 256,
            head_dim_swa: 256,
            rope_dim: 64,
            rope_dim_swa: 64,
            rope_theta: 10_000_000.0,
            swa_rope_theta: 10_000_000.0,
            rms_eps: 1e-6,
            vocab: 248_320,
            qk_norm: true,
            qwen35: true,
            attn_out_gate: true,
            full_attn_interval: 4,
            ssm_d_conv: 4,
            ssm_d_state: 128,
            ssm_d_inner: 4096,
            ssm_n_group: 16,
            ssm_dt_rank: 32,
            rope_sections: [11, 11, 10, 0],
            ffn_act: Some(Activation::Silu),
            n_ctx_train: 262_144,
            ..Default::default()
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

fn lfm3_17b_spec() -> ModelSpec {
    let n_layer = 24;
    let kv_counts = [
        0usize, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0, 4, 0,
    ];
    let shortconv_layers: Vec<bool> = kv_counts.iter().map(|&k| k == 0).collect();
    let swa_layers = vec![
        false, false, false, false, true, false, false, false, true, false, false, false, true,
        false, false, false, true, false, false, false, true, false, false, false,
    ];
    ModelSpec {
        name: "LFM3-1.7B",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 16,
            n_kv: 4,
            n_kv_swa: 4,
            n_embd: 2048,
            n_ff: 7680,
            n_ff_layers: vec![7680; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 128,
            head_dim_swa: 128,
            rope_dim: 128,
            rope_dim_swa: 128,
            rope_theta: 1_000_000.0,
            swa_rope_theta: 10_000.0,
            rms_eps: 1e-5,
            vocab: 128_000,
            qk_norm: true,
            lfm3: true,
            sandwich_norm: true,
            rope_freq_factors: true,
            shortconv_layers,
            shortconv_l_cache: 7,
            swa_window: 256,
            swa_layers,
            ffn_act: Some(Activation::Silu),
            n_ctx_train: 262_144,
            ..Default::default()
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: Some(64),
        has_wv: true,
    }
}

/// gemma-3-1b's shape: one KV head over 4 query heads of 256, sliding window 512. Its one KV head
/// puts a 23-row turn on the low side of the shipped `attn_nc_fa.min_head_rows` floors.
fn gemma3_1b_spec() -> ModelSpec {
    let n_layer = 26;
    ModelSpec {
        name: "gemma-3-1b",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 4,
            n_kv: 1,
            n_kv_swa: 1,
            n_embd: 1152,
            n_ff: 6912,
            n_ff_layers: vec![6912; n_layer],
            head_dim: 256,
            head_dim_swa: 256,
            rope_dim: 256,
            rope_dim_swa: 256,
            swa_window: 512,
            swa_pattern: 6,
            n_ctx_train: 32_768,
            ..gemma3_12b_spec().cfg
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

/// DiffusionGemma's shape (`docs/models/diffusion-gemma.md`): 30 layers, 16 query heads, full
/// layers 512 wide over 2 KV heads, SWA layers 256 wide over 8, and a 256-row canvas pass.
fn diffusion_gemma_spec() -> ModelSpec {
    let n_layer = 30;
    ModelSpec {
        name: "DiffusionGemma",
        fuse_qkv: false,
        cfg: Config {
            n_layer,
            n_head: 16,
            n_kv: 2,
            n_kv_swa: 8,
            n_embd: 2816,
            n_ff: 2112,
            n_ff_layers: vec![2112; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 512,
            head_dim_swa: 256,
            rope_dim: 512,
            rope_dim_swa: 256,
            swa_window: 1024,
            swa_pattern: 6,
            canvas_length: 256,
            n_ctx_train: 65_536,
            ..gemma3_12b_spec().cfg
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

/// gemma-3-12b's shape as gemma4 writes its full-attention layers: no `attn_v`, so V is a copy of
/// K, normalized on its way into the KV cache.
fn gemma4_no_wv_spec() -> ModelSpec {
    let base = gemma3_12b_spec();
    ModelSpec {
        name: "gemma4-no-attn_v",
        fuse_qkv: false,
        cfg: Config {
            gemma4: true,
            ..base.cfg
        },
        has_wv: false,
        ..base
    }
}

/// DeepSeek-V2-Lite's MLA attention, every layer with the dense FFN.
fn deepseek2_lite_spec() -> ModelSpec {
    let n_layer = 27;
    ModelSpec {
        name: "DeepSeek-V2-Lite",
        fuse_qkv: false,
        cfg: Config {
            deepseek2: true,
            is_lite: true,
            n_layer,
            n_head: 16,
            n_kv: 1,
            n_kv_swa: 1,
            n_embd: 2048,
            n_ff: 10_944,
            n_ff_layers: vec![10_944; n_layer],
            n_layer_kv_from_start: n_layer,
            head_dim: 192,
            head_dim_swa: 192,
            rope_dim: 64,
            rope_dim_swa: 64,
            kv_lora_rank: 512,
            qk_rope_dim: 64,
            head_k_mla: 128,
            v_head_dim: 128,
            rope_theta: 10_000.0,
            swa_rope_theta: 10_000.0,
            rope_attn_factor: 1.0,
            rope_yarn_attn_factor: 1.0,
            rms_eps: 1e-6,
            vocab: 102_400,
            ffn_act: Some(Activation::Silu),
            n_ctx_train: 163_840,
            ..Default::default()
        },
        untied_lm: false,
        fuse_gu: true,
        shexp_wgu: false,
        rope_freqs_len: None,
        has_wv: true,
    }
}

fn all_model_specs() -> Vec<ModelSpec> {
    vec![
        qwen3_8b_spec(),
        qwen3_30b_a3b_spec(),
        gemma3_12b_spec(),
        qwen35_4b_spec(),
        lfm3_17b_spec(),
    ]
}

/// A backend that folds a projection bias into its rope (`Backend::rope_kv_bias`; the CPU does
/// not) must not fold the query's on a batch with an attention temperature (`mistral3`): the
/// temperature scales the biased query, so the bias is added first and the rope adds none. A batch
/// wholly before the floor scale folds it as ever. With one weight projecting Q, K and V, such a
/// batch also copies Q out on its own rather than reading it strided from the combined buffer.
#[test]
fn a_temperature_scales_the_query_after_its_bias() {
    a_temperature_reads_its_own_query(false);
    a_temperature_reads_its_own_query(true);
}

fn a_temperature_reads_its_own_query(fuse_qkv: bool) {
    let base = qwen3_8b_spec();
    let n_layer = 2;
    let spec = ModelSpec {
        fuse_qkv,
        cfg: Config {
            n_layer,
            n_ff_layers: vec![base.cfg.n_ff; n_layer],
            n_layer_kv_from_start: n_layer,
            qk_norm: false,
            qkv_bias: true,
            attn_temp_scale: 0.5,
            attn_temp_floor_scale: 64,
            ..base.cfg
        },
        ..base
    };
    // A batch below the floor scale: no temperature, and some rope folds a bias.
    let before = build_model_graph(&spec, 4, 0, 256);
    assert!(
        !before
            .ops
            .iter()
            .any(|op| matches!(op, Op::AttnTemp { .. })),
        "a temperature below the floor scale"
    );
    assert!(
        before
            .ops
            .iter()
            .any(|op| matches!(op, Op::Rope { bias: Some(_), .. })),
        "no bias folds below the floor scale, so this test shows nothing"
    );
    assert_eq!(
        before
            .ops
            .iter()
            .filter(|op| matches!(op, Op::CopyStrided { .. }))
            .count(),
        0,
        "fused {fuse_qkv}: a batch below the floor scale copied a strided QKV projection"
    );
    let past = build_model_graph(&spec, 4, 128, 256);
    assert_eq!(
        past.ops
            .iter()
            .filter(|op| matches!(op, Op::CopyStrided { .. }))
            .count(),
        usize::from(fuse_qkv) * n_layer,
        "fused {fuse_qkv}: a temperature batch should copy only Q out of the fused QKV buffer"
    );
    let temps: Vec<(usize, TensorId)> = past
        .ops
        .iter()
        .enumerate()
        .filter_map(|(i, op)| match op {
            Op::AttnTemp { x, .. } => Some((i, *x)),
            _ => None,
        })
        .collect();
    assert_eq!(temps.len(), n_layer, "one temperature per layer");
    for (i, q) in temps {
        let written = past.ops[..i].iter().any(
            |op| matches!(op, Op::Linear { dst, .. } | Op::CopyStrided { dst, .. } if *dst == q),
        );
        assert!(
            written,
            "fused {fuse_qkv}: the temperature scales a query nothing wrote"
        );
        let biased = past.ops[..i]
            .iter()
            .rposition(|op| matches!(op, Op::AddBias { dst, .. } if *dst == q));
        assert!(biased.is_some(), "no query bias ahead of the temperature");
        let rope = past.ops[i..]
            .iter()
            .find(|op| matches!(op, Op::Rope { x, .. } if *x == q));
        assert!(
            matches!(rope, Some(Op::Rope { bias: None, .. })),
            "the query rope adds a bias after the temperature: {rope:?}"
        );
    }
}

/// One expert's Q4_K_M weight bytes on Qwen3-30B-A3B (`Q4_K` gate + `Q4_K` up + `Q6_K` down).
fn qwen3_30b_q4km_expert_bytes(cfg: &Config) -> u64 {
    let moe = cfg.moe.as_ref().expect("Qwen3-30B-A3B is MoE");
    let elems = cfg.n_embd * moe.n_ff_exp;
    assert_eq!(elems % 256, 0, "K-quant blocks hold 256 elements");
    let blocks = (elems / 256) as u64;
    let gate = blocks * 144;
    let up = blocks * 144;
    let down = blocks * 210;
    gate + up + down
}

fn mib(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

#[test]
fn greedy_placement_never_overlaps_live_ranges() {
    // Four ranges: A=[0,2] 1000B, B=[1,4] 2000B, C=[3,5] 900B (can reuse A), D=[5,6] 1500B (can reuse B).
    let ranges = vec![
        LiveRange {
            bytes: 1000,
            start: 0,
            end: 2,
        },
        LiveRange {
            bytes: 2000,
            start: 1,
            end: 4,
        },
        LiveRange {
            bytes: 900,
            start: 3,
            end: 5,
        },
        LiveRange {
            bytes: 1500,
            start: 5,
            end: 6,
        },
    ];
    let (stats, placed) = plan_stats(&ranges);
    assert_placements_valid(&placed, ARENA_ALIGN);
    assert_eq!(stats.lower_bound, 3000);
    assert!(stats.greedy_bytes >= stats.lower_bound);
    let separate: usize = ranges.iter().map(|r| r.bytes).sum();
    assert!(stats.greedy_bytes < separate);
}

#[test]
fn zero_fill_detector_flags_read_before_write_and_partial_write() {
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![64], DType::F32));
    let w = g.weight(TensorDesc::new(vec![64], DType::F32));
    let clean = g.internal(TensorDesc::new(vec![64], DType::F32));
    let acc = g.internal(TensorDesc::new(vec![64], DType::F32));
    let partial = g.internal(TensorDesc::new(vec![64], DType::F32));
    let out = g.output(TensorDesc::new(vec![64], DType::F32));

    // `clean` is fully written before read -> not flagged.
    g.push(Op::RmsNorm {
        x,
        weight: w,
        dst: clean,
        rows: 1,
        dim: 64,
        eps: 1e-6,
    });
    // `acc` is read-modify-written by RmsNormAdd before any full write -> flagged.
    g.push(Op::RmsNormAdd {
        x: clean,
        weight: w,
        dst: acc,
        rows: 1,
        dim: 64,
        eps: 1e-6,
        scale: 1.0,
    });
    // `partial` receives only half its elements via Copy, then is read -> flagged.
    g.push(Op::Copy {
        src: acc,
        src_off: 0,
        dst: partial,
        dst_off: 0,
        n: 32,
    });
    g.push(Op::Add {
        a: acc,
        b: partial,
        dst: out,
        n: 64,
    });

    let analysis = analyze_internals(&g);
    let flagged: Vec<TensorId> = analysis.zero_fill.iter().map(|z| z.tid).collect();
    assert!(!flagged.contains(&clean), "clean write must not be flagged");
    assert!(
        flagged.contains(&acc),
        "RmsNormAdd before write must be flagged"
    );
    assert!(
        flagged.contains(&partial),
        "partial Copy before read must be flagged"
    );
}

#[test]
fn activation_arena_estimate_builds_all_model_families() {
    for spec in all_model_specs() {
        for batch in [DEFAULT_PREFILL_CHUNK, 1] {
            let max_ctx = DEFAULT_PREFILL_CHUNK;
            let g = build_model_graph(&spec, batch, 0, max_ctx);
            let est = estimate_graph(&g);
            assert!(
                est.internals.internal_count > 0,
                "{} batch={batch}: expected Internal tensors",
                spec.name
            );
            assert!(
                est.whole_id.lower_bound <= est.whole_id.greedy_bytes,
                "{} batch={batch}: whole_id LB > greedy",
                spec.name
            );
            assert!(
                est.per_def.lower_bound <= est.per_def.greedy_bytes,
                "{} batch={batch}: per_def LB > greedy",
                spec.name
            );
            assert!(
                est.per_def.lower_bound <= est.whole_id.lower_bound,
                "{} batch={batch}: per_def LB should not exceed whole_id LB",
                spec.name
            );
            assert!(
                est.per_def.greedy_bytes <= est.internals.separate_all_bytes,
                "{} batch={batch}: greedy exceeded separate",
                spec.name
            );
            assert!(
                est.combined.lower_bound <= est.combined.greedy_bytes,
                "{} batch={batch}: combined LB > greedy",
                spec.name
            );
        }
    }
}

/// Outside-arena `BufferUsage::Activations` transients allocated during a forward pass of
/// `batch` rows on `cfg`: the padded GEMM destination, batched MoE routing/bucket buffers and
/// DeltaNet split-scan scratch.
fn outside_arena_transients(cfg: &Config, batch: usize) -> u64 {
    if batch <= 1 {
        return 0;
    }
    let rows = batch as u64;
    // The adapter's `with_padded_dst` sizes its temp to whole 64-row tiles of f32.
    let padded_dst = rows.next_multiple_of(64) * cfg.n_embd as u64 * 4;
    let moe = cfg.moe.as_ref().map_or(0, |m| {
        let n_moe = (0..cfg.n_layer).filter(|&l| cfg.is_moe_layer(l)).count() as u64;
        n_moe * 4 * (rows * m.n_expert as u64 + 3 * m.n_expert as u64 + 5 * rows * m.n_used as u64)
    });
    let dn = if cfg.qwen35 {
        let n_dn = (0..cfg.n_layer)
            .filter(|&l| cfg.is_qwen35_delta_layer(l))
            .count() as u64;
        let nk = cfg.q35_num_k_heads() as u64;
        let kd = cfg.q35_head_k_dim() as u64;
        let nv = cfg.q35_num_v_heads() as u64;
        let vd = cfg.q35_head_v_dim() as u64;
        let chunked_extra = if kd == 128 && vd.is_multiple_of(2) {
            0
        } else {
            8192 * rows.div_ceil(32) * nk
        };
        n_dn * (4 * rows * (2 * nk * kd + 2 * nv) + chunked_extra)
    } else {
        0
    };
    padded_dst + moe + dn
}

/// The reserve carries exactly one padded GEMM destination, at both reserve paths: the prefill
/// graph's Linears whose residual Add writes an `Input` all have one size, `n_embd` columns of f32
/// over whole 64-row tiles, which is the key the Vulkan adapter's `with_padded_dst` pools by.
#[test]
fn the_reserve_holds_one_padded_destination_for_a_fused_prefill() {
    let small = ModelSpec {
        cfg: Config {
            n_embd: 1024,
            ..qwen3_8b_spec().cfg
        },
        ..qwen3_8b_spec()
    };
    let want_ctx = 4096;
    for spec in [qwen3_8b_spec(), small] {
        for batch in [150, DEFAULT_PREFILL_CHUNK] {
            let g = build_model_graph(&spec, batch, 0, want_ctx);
            let sizes: HashSet<u64> = g
                .ops
                .windows(2)
                .filter_map(|w| match (&w[0], &w[1]) {
                    (Op::Linear { m, out_f, dst, .. }, Op::Add { a, b, dst: sum, .. })
                        if *m > 1
                            && (a == dst || b == dst)
                            && matches!(g.tensors[sum.0 as usize].kind, TensorKind::Input) =>
                    {
                        Some((*m as usize).next_multiple_of(64) as u64 * u64::from(*out_f) * 4)
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(sizes.len(), 1, "n_embd={} batch={batch}", spec.cfg.n_embd);
            let temp = sizes.into_iter().next().unwrap();

            let rows = batch.next_multiple_of(64) as u64;
            let cfg = &spec.cfg;
            let (n_ff, n_embd) = (cfg.n_ff as u64, cfg.n_embd as u64);
            let max_qrow = (cfg.n_head * cfg.head_dim) as u64;
            let per_row = 12 * n_ff + 96 * n_embd + 32 * max_qrow;
            let logits = logits_row_bytes(cfg);
            let (num, den) = crate::seam::placement::ACT_RESERVE_PAD;
            let separate = rows * per_row * num / den + logits + temp;
            assert_eq!(
                dense_act_reserve_for(cfg, want_ctx, batch, false),
                separate,
                "separate, n_embd={} batch={batch}",
                cfg.n_embd
            );
            let attn = 6 * max_qrow + 32 * max_qrow + 64 * cfg.n_head as u64;
            let ffn = (12 * n_ff).max(8 * n_ff + 6 * n_embd);
            let (num, den) = crate::seam::placement::ACT_ARENA_RESERVE_PAD;
            let arena = rows * (4 * n_embd + attn.max(ffn)) * num / den + logits + temp;
            assert_eq!(
                dense_act_reserve_for(cfg, want_ctx, batch, true),
                arena.min(separate),
                "arena, n_embd={} batch={batch}",
                cfg.n_embd
            );
        }
    }
}

#[test]
fn act_arena_reserve_covers_planned_arena_across_models() {
    for spec in all_model_specs() {
        for &depth in &REPORT_DEPTHS {
            for batch in [DEFAULT_PREFILL_CHUNK, 1] {
                let want_ctx = (depth + batch).max(1);
                let g = build_model_graph(&spec, batch, depth, want_ctx);
                let est = estimate_graph(&g);
                let extra: Vec<ExtraScratch> = est
                    .op_scratch
                    .per_op_ranges
                    .iter()
                    .enumerate()
                    .map(|(id, r)| ExtraScratch {
                        id: id as u32,
                        size: r.bytes,
                        first_op: r.start,
                        last_op: r.end,
                    })
                    .collect();
                let ssa = g.ssa_split_internals();
                let ssa_plan =
                    plan_arena_with_scratch(&ssa, ARENA_ALIGN, alloc_scratch_bytes, &extra);
                assert_eq!(
                    ssa_plan.verify_no_overlaps(),
                    Ok(()),
                    "{} batch={batch} depth={depth}: SSA ArenaPlan overlap",
                    spec.name,
                );
                assert_eq!(
                    ssa_plan.total_bytes, est.combined.greedy_bytes,
                    "{} batch={batch} depth={depth}: SSA ArenaPlan ({}) != per-def optimum ({})",
                    spec.name, ssa_plan.total_bytes, est.combined.greedy_bytes,
                );
                assert!(
                    ssa_plan.total_bytes <= est.combined_whole_id.greedy_bytes,
                    "{} batch={batch} depth={depth}: SSA ArenaPlan ({}) exceeded whole-ID ({})",
                    spec.name,
                    ssa_plan.total_bytes,
                    est.combined_whole_id.greedy_bytes,
                );
                if batch > 1 {
                    assert!(
                        ssa_plan.total_bytes < est.combined_whole_id.greedy_bytes,
                        "{} batch={batch} depth={depth}: SSA ArenaPlan ({}) did not shrink vs whole-ID ({})",
                        spec.name,
                        ssa_plan.total_bytes,
                        est.combined_whole_id.greedy_bytes,
                    );
                }
                let hidden_io = (batch * spec.cfg.n_embd * 4) as u64;
                let outside = outside_arena_transients(&spec.cfg, batch);
                let need =
                    ssa_plan.total_bytes as u64 + hidden_io + outside + logits_row_bytes(&spec.cfg);
                let arena_reserve =
                    dense_act_reserve_for(&spec.cfg, want_ctx, DEFAULT_PREFILL_CHUNK, true);
                let separate_reserve =
                    dense_act_reserve_for(&spec.cfg, want_ctx, DEFAULT_PREFILL_CHUNK, false);
                assert!(
                    arena_reserve >= need,
                    "{} batch={batch} depth={depth}: arena reserve {arena_reserve} < needed {need} \
                     (ssa_arena={}, hidden_io={hidden_io}, outside={outside}, logits={})",
                    spec.name,
                    ssa_plan.total_bytes,
                    logits_row_bytes(&spec.cfg),
                );
                assert!(
                    arena_reserve < separate_reserve,
                    "{} batch={batch} depth={depth}: arena reserve {arena_reserve} not below \
                     separate {separate_reserve}",
                    spec.name,
                );
            }
        }
    }
}

/// Plan `g`'s arena with the mirrored scratch, check that a `from` op's scratch is held through
/// the `into` op fused into it, and check the placement reserve covers the plan.
fn assert_fused_shape_covered(
    label: &str,
    cfg: &Config,
    g: &Graph,
    batch: usize,
    want_ctx: usize,
    from: fn(&Op) -> bool,
    into: fn(&Op) -> bool,
) {
    let est = estimate_graph(g);
    let extended = est
        .op_scratch
        .per_op_ranges
        .iter()
        .any(|r| r.end > r.start && from(&g.ops[r.start]) && into(&g.ops[r.start + 1]));
    assert!(extended, "{label}: no scratch spans the fused pair");
    let planned = est.combined.greedy_bytes;
    let need = planned as u64
        + (batch * cfg.n_embd * 4) as u64
        + outside_arena_transients(cfg, batch)
        + logits_row_bytes(cfg);
    let reserve = dense_act_reserve_for(cfg, want_ctx, DEFAULT_PREFILL_CHUNK, true);
    assert!(
        reserve >= need,
        "{label} batch={batch} ctx={want_ctx}: arena reserve {reserve} < needed {need}"
    );
}

/// The graphs on which the planner keeps a scratch live past its own op: the MTP head's
/// `layer_out`, the V copy folded into its norm, and MLA's first `CopyStrided`.
#[test]
fn act_arena_reserve_covers_scratch_held_through_fused_ops() {
    let linear: fn(&Op) -> bool = |op| matches!(op, Op::Linear { .. });
    for depth in REPORT_DEPTHS {
        for batch in [DEFAULT_PREFILL_CHUNK, 1] {
            let want_ctx = depth + batch;
            let mtp = qwen35_4b_spec().cfg;
            let g = crate::mtp::mtp_graph_for_estimate(&mtp, want_ctx, batch, depth);
            assert_fused_shape_covered("MTP head", &mtp, &g, batch, want_ctx, linear, |op| {
                matches!(op, Op::Add { .. })
            });
            let gemma = gemma4_no_wv_spec();
            let g = build_model_graph(&gemma, batch, depth, want_ctx);
            assert_fused_shape_covered(gemma.name, &gemma.cfg, &g, batch, want_ctx, linear, |op| {
                matches!(op, Op::Copy { .. })
            });
            let mla = deepseek2_lite_spec();
            let g = build_model_graph(&mla, batch, depth, want_ctx);
            assert_fused_shape_covered(mla.name, &mla.cfg, &g, batch, want_ctx, linear, |op| {
                matches!(op, Op::CopyStrided { .. })
            });
        }
    }
}

/// Compare the no-score-tile activation reserve against the planned arena plus the router's
/// split-K partials for one graph. Returns whether any attention op in the graph routed to
/// split-K.
fn assert_no_tile_reserve_covers(
    spec: &ModelSpec,
    graph: &Graph,
    batch: usize,
    want_ctx: usize,
    ubatch: usize,
    floors: NoTileFloors,
) -> bool {
    let split_seen = graph.ops.iter().any(|op| {
        matches!(op, Op::Attention { .. }) && no_tile_attention_scratch(graph, op, floors).is_some()
    });
    let est = estimate_graph_with(graph, AttentionScratchModel::NoTile(floors));
    let extra: Vec<ExtraScratch> = est
        .op_scratch
        .per_op_ranges
        .iter()
        .enumerate()
        .map(|(id, r)| ExtraScratch {
            id: id as u32,
            size: r.bytes,
            first_op: r.start,
            last_op: r.end,
        })
        .collect();
    let ssa = graph.ssa_split_internals();
    let ssa_plan = plan_arena_with_scratch(&ssa, ARENA_ALIGN, alloc_scratch_bytes, &extra);
    assert_eq!(
        ssa_plan.verify_no_overlaps(),
        Ok(()),
        "{} {} batch={batch}: SSA ArenaPlan overlap",
        spec.name,
        floors.name,
    );
    let hidden_io = (batch * spec.cfg.n_embd * 4) as u64;
    let outside = outside_arena_transients(&spec.cfg, batch);
    let need = ssa_plan.total_bytes as u64 + hidden_io + outside + logits_row_bytes(&spec.cfg);
    let _scope = PlacementScope::enter(std::sync::Arc::new(
        PlacementPins::default()
            .with_score_tile(false)
            .with_act_arena(true),
    ));
    let reserve = dense_act_reserve_for(&spec.cfg, want_ctx, ubatch, true);
    assert!(
        reserve >= need,
        "{} {} batch={batch} want_ctx={want_ctx} ubatch={ubatch}: no-tile arena reserve {reserve} < needed \
         {need} (ssa_arena={}, hidden_io={hidden_io}, outside={outside}, logits={})",
        spec.name,
        floors.name,
        ssa_plan.total_bytes,
        logits_row_bytes(&spec.cfg),
    );
    split_seen
}

/// On a device without the score tile, the reserve covers the router's split-K scratch for short
/// turns (rows 1, 7, 23 and 63 below and above the 8192-key depth gate) at the 128- and 1024-row
/// placement rungs under every shipped floor set, and for a 256-row canvas pass — the blocker case
/// the tile keeps its price for. The one-row arm models the static split-K chunk, not record-once
/// decode replay (whose chunk count comes from the cache capacity; at these rungs no shortfall was
/// found), and it does not model the slow class's 16-key decode floor. The gemma-3-1b shape's one
/// KV head makes `attn_nc_fa.min_head_rows` decisive at 23 rows.
#[test]
fn act_arena_reserve_covers_router_split_scratch_without_score_tile() {
    let mut short_models = all_model_specs();
    short_models.push(gemma3_1b_spec());
    for floors in NO_TILE_FLOORS {
        let mut short_split_seen = false;
        for spec in &short_models {
            for depth in [4096usize, 16_384] {
                for rows in [1usize, 7, 23, 63] {
                    let want_ctx = (depth + rows).max(1);
                    let g = build_model_graph_for(spec, rows, depth, want_ctx, false);
                    for ubatch in [128usize, DEFAULT_PREFILL_CHUNK] {
                        short_split_seen |=
                            assert_no_tile_reserve_covers(spec, &g, rows, want_ctx, ubatch, floors);
                    }
                }
            }
        }
        assert!(
            short_split_seen,
            "{}: no short turn routed to split-K, so the arm tested nothing",
            floors.name
        );
        let canvas = diffusion_gemma_spec();
        for depth in [4096usize, 32_768, 65_536] {
            let rows = canvas.cfg.canvas_length;
            let want_ctx = depth + rows;
            let g = build_model_graph_for(&canvas, rows, depth, want_ctx, true);
            assert!(
                assert_no_tile_reserve_covers(&canvas, &g, rows, want_ctx, rows, floors),
                "{}: the canvas pass did not route to split-K",
                floors.name
            );
        }
    }
}

/// The placement price never falls as the context or the chunk height grows, on every shape in the
/// model list, with and without the score tile, for both reserve paths.
#[test]
fn reserve_price_never_falls_as_ctx_or_ubatch_grows() {
    const CTX: [usize; 8] = [64, 128, 192, 193, 256, 257, 512, 4096];
    const UBATCH: [usize; 4] = [128, 256, 512, 1024];
    let mut failures = Vec::new();
    for spec in all_model_specs() {
        for &(score_tile, arena) in &[(false, false), (false, true), (true, false), (true, true)] {
            let reserve = |ctx, ub| {
                let _scope = PlacementScope::enter(std::sync::Arc::new(
                    PlacementPins::default()
                        .with_score_tile(score_tile)
                        .with_act_arena(arena),
                ));
                dense_act_reserve_for(&spec.cfg, ctx, ub, arena)
            };
            for &ub in &UBATCH {
                let mut prev: Option<(usize, u64)> = None;
                for &ctx in &CTX {
                    let p = reserve(ctx, ub);
                    if let Some((pc, pp)) = prev
                        && p < pp
                    {
                        failures.push(format!(
                            "{} tile={score_tile} arena={arena} ubatch={ub}: ctx {pc}->{ctx} price {pp}->{p}",
                            spec.name
                        ));
                    }
                    prev = Some((ctx, p));
                }
            }
            for &ctx in &CTX {
                let mut prev: Option<(usize, u64)> = None;
                for &ub in &UBATCH {
                    let p = reserve(ctx, ub);
                    if let Some((pu, pp)) = prev
                        && p < pp
                    {
                        failures.push(format!(
                            "{} tile={score_tile} arena={arena} ctx={ctx}: ubatch {pu}->{ub} price {pp}->{p}",
                            spec.name
                        ));
                    }
                    prev = Some((ub, p));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "reserve price fell as ctx or ubatch grew:\n{}",
        failures.join("\n")
    );
}

/// A device without the score tile is never priced below one with it on a head-128 no-window
/// shape: every such shape in the model list, and that shape with one and with two KV heads, at
/// both reserve paths over contexts and chunk heights.
#[test]
fn no_tile_price_is_never_below_tile_price_for_head128_no_window() {
    const CTX: [usize; 8] = [64, 128, 192, 193, 256, 257, 4096, 32_768];
    const UBATCH: [usize; 6] = [1, 23, 128, 256, 512, 1024];
    let mut shapes: Vec<(String, Config)> = all_model_specs()
        .into_iter()
        .filter(|s| s.cfg.max_head_dim() == 128 && s.cfg.swa_window == 0)
        .map(|s| (s.name.to_string(), s.cfg))
        .collect();
    assert!(
        shapes.len() >= 2,
        "expected the head-128 no-window shapes in all_model_specs"
    );
    let base = qwen3_8b_spec().cfg;
    for n_kv in [1usize, 2] {
        shapes.push((
            format!("Qwen3-8B shape with {n_kv} KV heads"),
            Config {
                n_kv,
                n_kv_swa: n_kv,
                ..base.clone()
            },
        ));
    }
    let mut failures = Vec::new();
    for (name, cfg) in &shapes {
        for &arena in &[false, true] {
            let price = |score_tile: bool, ctx: usize, ub: usize| {
                let _scope = PlacementScope::enter(std::sync::Arc::new(
                    PlacementPins::default()
                        .with_score_tile(score_tile)
                        .with_act_arena(arena),
                ));
                dense_act_reserve_for(cfg, ctx, ub, arena)
            };
            for &ctx in &CTX {
                for &ub in &UBATCH {
                    let with_tile = price(true, ctx, ub);
                    let no_tile = price(false, ctx, ub);
                    if no_tile < with_tile {
                        failures.push(format!(
                            "{name} arena={arena} ctx={ctx} ubatch={ub}: no-tile {no_tile} < tile {with_tile}"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "no-tile reserve price fell below tile price:\n{}",
        failures.join("\n")
    );
}

#[test]
#[ignore = "prints the activation arena sizing report across model families and depths"]
fn activation_arena_estimate_report() {
    if infr_testkit::measurement_only() {
        return;
    }
    let specs = all_model_specs();

    println!(
        "\n=== Activation Arena Estimate (CPU-only, align={} B, prefill chunk={}) ===\n",
        ARENA_ALIGN, DEFAULT_PREFILL_CHUNK
    );
    println!(
        "| Model | Pass | Depth | Sep Int (MiB) | Dead Int (MiB) | Whole-ID LB / Greedy | Per-Def LB / Greedy | Op-Scratch Pool / Peak | Combined Sep / LB / Greedy | dense_act_reserve (MiB) | Saving vs Reserve |"
    );
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");

    let mut zero_fill_by_case: BTreeMap<(String, &'static str), Vec<ZeroFillNeed>> =
        BTreeMap::new();
    let mut moe_30b_prefill_rows: Vec<(usize, usize, usize, usize, u64)> = Vec::new();

    for spec in &specs {
        for &(pass_name, batch) in &[("prefill", DEFAULT_PREFILL_CHUNK), ("decode", 1usize)] {
            for &depth in &REPORT_DEPTHS {
                let want_ctx = (depth + batch).max(1);
                let g = build_model_graph(spec, batch, depth, want_ctx);
                let est = estimate_graph(&g);
                let reserve = dense_act_reserve_at(&spec.cfg, want_ctx, DEFAULT_PREFILL_CHUNK);
                let comb_sep = est.internals.separate_all_bytes + est.op_scratch.pooled_today_bytes;
                let logits_row = logits_row_bytes(&spec.cfg) as usize;
                let arena_plus_logits = est.combined.greedy_bytes + logits_row;
                let saving_vs_reserve = reserve.saturating_sub(arena_plus_logits as u64);
                let saving_pct = if reserve > 0 {
                    100.0 * saving_vs_reserve as f64 / reserve as f64
                } else {
                    0.0
                };

                println!(
                    "| {} | {} | {} | {:.1} | {:.1} ({}/{}) | {:.1} / {:.1} | {:.1} / {:.1} | {:.1} / {:.1} | {:.1} / {:.1} / {:.1} | {:.1} | {:.1} MiB ({:.1}%) |",
                    spec.name,
                    pass_name,
                    depth,
                    mib(est.internals.separate_all_bytes),
                    mib(est.internals.dead_bytes),
                    est.internals.dead_count,
                    est.internals.internal_count,
                    mib(est.whole_id.lower_bound),
                    mib(est.whole_id.greedy_bytes),
                    mib(est.per_def.lower_bound),
                    mib(est.per_def.greedy_bytes),
                    mib(est.op_scratch.pooled_today_bytes),
                    mib(est.op_scratch.peak_single_op_bytes),
                    mib(comb_sep),
                    mib(est.combined.lower_bound),
                    mib(est.combined.greedy_bytes),
                    mib(reserve as usize),
                    mib(saving_vs_reserve as usize),
                    saving_pct,
                );

                if depth == 0 {
                    zero_fill_by_case
                        .insert((spec.name.to_string(), pass_name), est.internals.zero_fill);
                }
                if spec.name == "Qwen3-30B-A3B" && batch > 1 {
                    moe_30b_prefill_rows.push((
                        depth,
                        comb_sep,
                        est.combined.greedy_bytes,
                        arena_plus_logits,
                        reserve,
                    ));
                }
            }
        }
    }

    // Qwen3-30B-A3B extra cached experts breakdown.
    let q30 = qwen3_30b_a3b_spec();
    let exp_bytes = qwen3_30b_q4km_expert_bytes(&q30.cfg);
    println!(
        "\n=== Qwen3-30B-A3B Extra Cached Experts (1 Q4_K_M expert = {:.2} MiB = {} B) ===",
        mib(exp_bytes as usize),
        exp_bytes
    );
    for (depth, comb_sep, comb_greedy, arena_plus_logits, reserve) in moe_30b_prefill_rows {
        let save_vs_reserve = reserve.saturating_sub(arena_plus_logits as u64);
        let save_vs_sep = (comb_sep as u64).saturating_sub(comb_greedy as u64);
        println!(
            "  depth={depth:>5}: reserve={:.1} MiB, combined_sep={:.1} MiB, combined_greedy={:.1} MiB, arena+logits={:.1} MiB -> save vs reserve: {:.1} MiB (+{} experts), save vs sep: {:.1} MiB (+{} experts)",
            mib(reserve as usize),
            mib(comb_sep),
            mib(comb_greedy),
            mib(arena_plus_logits),
            mib(save_vs_reserve as usize),
            save_vs_reserve / exp_bytes,
            mib(save_vs_sep as usize),
            save_vs_sep / exp_bytes,
        );
    }

    // Zero-fill list.
    println!("\n=== Internal Tensors Read Before Full Write (Zero-Fill List) ===");
    for ((model, pass), needs) in zero_fill_by_case {
        if needs.is_empty() {
            println!("  {model} ({pass}): none");
        } else {
            println!("  {model} ({pass}): {} tensor(s)", needs.len());
            for z in needs {
                println!(
                    "    tid={} op#{} ({}) {:.2} MiB ({} B) — {}",
                    z.tid.0,
                    z.op_idx,
                    z.op_kind,
                    mib(z.bytes),
                    z.bytes,
                    z.reason,
                );
            }
        }
    }

    // Op-internal scratch exclusion list.
    println!("\n=== Op-Internal Scratch Exclusion List (not in modeled pool above) ===");
    for line in [
        "- Unpooled per-layer MoE routing/bucket temps (`alu` in `lower/moe/batched.rs`: logits, ids, wts, counts, offsets, fill, bucket_rows, bucket_wts, inv_pos; ~33 MiB across 48 layers on Qwen3-30B-A3B at 1024 rows).",
        "- Optional `moe_qha` / `moe_dha` outlier-remainder pools (`quant_q8.experts_hi`, off by default on Q4_K_M).",
        "- `lin_a16` (f16 coopmat linear staging, mutually exclusive with `mmq_*` per op).",
        "- `splitk_part` / `kq_splitk_part` (small-m split-K linear partials, inactive at m=1024).",
        "- `kvdeq_k` / `kvdeq_v` (quantized KV dequant scratch, inactive on default f16 KV).",
        "- `f8cm_*`, `exl3_part`, `DynAttnCtx` replay args, `argmax_part` (2 KiB), `sample_cand`.",
    ] {
        println!("  {line}");
    }
}

/// A layer-span graph declares weight handles and per-layer KV-cache Inputs only for its span,
/// not for every layer of the model.
#[test]
fn a_layer_span_graph_declares_only_its_layer_weights_and_kv() {
    use infr_core::graph::TensorKind;

    let spec = qwen3_8b_spec();
    let n_layer = spec.cfg.n_layer;
    let (slot_count, layout) = weight_layout(&spec, true);
    let model_wide = slot_count - layout.layers.iter().map(|r| r.len()).sum::<usize>();
    let (full_graph, full_handles) = build_model_graph_with(&spec, 2, 0, 4096, Some(0..n_layer));
    let (span_graph, span_handles) = build_model_graph_with(&spec, 2, 0, 4096, Some(1..2));
    let weight_tensors = |g: &Graph| {
        g.tensors
            .iter()
            .filter(|t| matches!(t.kind, TensorKind::Weight))
            .count()
    };
    let input_tensors = |g: &Graph| {
        g.tensors
            .iter()
            .filter(|t| matches!(t.kind, TensorKind::Input))
            .count()
    };

    assert_eq!(full_handles.k_cache.range(), 0..n_layer);
    assert_eq!(full_handles.weights.len(), slot_count);
    assert_eq!(weight_tensors(&full_graph), slot_count);

    assert_eq!(span_handles.k_cache.range(), 1..2);
    assert_eq!(span_handles.comp.range(), 1..2);
    assert_eq!(
        span_handles.weights.len(),
        layout.layers[1].len() + model_wide
    );
    assert_eq!(weight_tensors(&span_graph), span_handles.weights.len());
    assert!(weight_tensors(&span_graph) < weight_tensors(&full_graph));
    assert!(input_tensors(&span_graph) < input_tensors(&full_graph));
}

/// `layer_stack_spannable` rejects a model whose layer stack carries shared-KV layers even when
/// `e2b` is false, and a layer span past layer 0 on such a stack is refused rather than built.
#[test]
fn shared_kv_layers_are_not_spannable() {
    let normal = gemma3_12b_spec();
    assert!(super::super::prefill::layer_stack_spannable(
        &normal.cfg,
        false
    ));
    assert!(!super::super::prefill::layer_stack_spannable(
        &normal.cfg,
        true
    ));

    let mut shared = gemma3_12b_spec();
    shared.cfg.gemma4 = true;
    shared.cfg.n_layer_kv_from_start = 2;
    assert!(
        !super::super::prefill::layer_stack_spannable(&shared.cfg, false),
        "a gemma4 model with shared KV layers must not be spanned"
    );

    let mut glm_full = gemma3_12b_spec();
    glm_full.cfg.glm_dsa = true;
    glm_full.cfg.indexer_types = vec![true; glm_full.cfg.n_layer];
    assert!(super::super::prefill::layer_stack_spannable(
        &glm_full.cfg,
        false
    ));

    let mut glm_shared = gemma3_12b_spec();
    glm_shared.cfg.glm_dsa = true;
    glm_shared.cfg.indexer_types = (0..glm_shared.cfg.n_layer).map(|i| i == 0).collect();
    assert!(
        !super::super::prefill::layer_stack_spannable(&glm_shared.cfg, false),
        "a glm-dsa model with shared indexer layers must not be spanned"
    );

    let mut hy_v4_full = gemma3_12b_spec();
    hy_v4_full.cfg.hy_v4 = true;
    hy_v4_full.cfg.indexer_top_k = 4;
    hy_v4_full.cfg.indexer_types = vec![true; hy_v4_full.cfg.n_layer];
    assert!(super::super::prefill::layer_stack_spannable(
        &hy_v4_full.cfg,
        false
    ));

    let mut hy_v4_shared = gemma3_12b_spec();
    hy_v4_shared.cfg.hy_v4 = true;
    hy_v4_shared.cfg.indexer_top_k = 4;
    hy_v4_shared.cfg.indexer_types = (0..hy_v4_shared.cfg.n_layer).map(|i| i == 0).collect();
    assert!(
        !super::super::prefill::layer_stack_spannable(&hy_v4_shared.cfg, false),
        "a hy_v4 model with shared indexer layers must not be spanned"
    );

    let mut ml4_shared_kv = gemma3_12b_spec();
    ml4_shared_kv.cfg.mistral_large4 = true;
    ml4_shared_kv.cfg.indexer_types = vec![true; ml4_shared_kv.cfg.n_layer];
    ml4_shared_kv.cfg.kv_source_map = (0..ml4_shared_kv.cfg.n_layer)
        .map(|i| if i == 1 { 0 } else { i })
        .collect();
    assert!(
        !super::super::prefill::layer_stack_spannable(&ml4_shared_kv.cfg, false),
        "a mistral-large4 model with shared KV layers must not be spanned"
    );
}

/// A layer span starting past layer 0 on a shared-KV model is refused by `build_graph`'s
/// `layer_span` assertion, so no graph can reach `k_cache[kv_src]` for a layer outside the span.
#[test]
#[should_panic(expected = "cannot start a layer span past layer 0")]
fn a_shared_kv_layer_span_past_layer_0_is_refused() {
    let mut shared = gemma3_12b_spec();
    shared.cfg.gemma4 = true;
    shared.cfg.n_layer_kv_from_start = 2;
    let _ = build_model_graph_with(&shared, 2, 0, 4096, Some(2..3));
}

/// A layer span starting past layer 0 on a shared-indexer `hy_v4` model is refused by
/// `build_graph`'s `layer_span` assertion before `emit_indexer` can reach `last_key_mask`.
#[test]
#[should_panic(expected = "cannot start a layer span past layer 0")]
fn a_shared_indexer_layer_span_past_layer_0_is_refused_for_hy_v4() {
    let mut shared = gemma3_12b_spec();
    shared.cfg.hy_v4 = true;
    shared.cfg.indexer_top_k = 4;
    shared.cfg.indexer_types = (0..shared.cfg.n_layer).map(|i| i == 0).collect();
    let _ = build_model_graph_with(&shared, 2, 0, 4096, Some(2..3));
}
