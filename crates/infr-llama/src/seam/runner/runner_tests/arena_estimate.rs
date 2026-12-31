//! CPU-only activation arena sizing estimate over real runner graphs.
//!
//! Builds the runner's actual prefill and decode graphs from model configs (no GGUF files, no
//! GPU), derives `Internal` tensor lifetimes from `Op::io`, computes the separate-buffer baseline
//! at `alloc_scratch`'s padded sizes, the live-bytes lower bound, a greedy 256-byte-aligned
//! first-fit placement, op-internal scratch from the Vulkan adapter's real planner, the
//! `dense_act_reserve_at` comparison (including extra cached experts on Qwen3-30B-A3B), and the
//! list of every `Internal` tensor read before a full write.

use super::super::build::{BuildArgs, BuildCx, build_graph};
use super::super::setup::model_dims;
use crate::Config;
use crate::sampling::Sampler;
#[cfg(vulkan_backend)]
use crate::seam::dense_act_reserve_at;
use crate::seam::{PlacementPins, PlacementScope, dense_act_reserve_for, logits_row_bytes};
use infr_core::backend::{Backend, Buffer, BufferUsage};
#[cfg(vulkan_backend)]
use infr_core::graph::plan_arena_with_scratch;
use infr_core::graph::{Activation, Graph, MoeGating, Op, TensorKind};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use std::cmp::Reverse;
#[cfg(vulkan_backend)]
use std::collections::BTreeMap;
use std::collections::HashSet;

/// Conservative Vulkan `minStorageBufferOffsetAlignment` (spec worst-case ceiling).
const ARENA_ALIGN: usize = 256;

/// Default discrete-GPU prefill micro-batch (`placement::default_ubatch_rows`).
const DEFAULT_PREFILL_CHUNK: usize = 1024;

/// Context depths evaluated by the report.
#[cfg(vulkan_backend)]
const REPORT_DEPTHS: [usize; 3] = [0, 16_384, 32_768];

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
#[cfg_attr(
    not(vulkan_backend),
    allow(dead_code, reason = "read only by the Vulkan fixture tests")
)]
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
#[cfg_attr(
    not(vulkan_backend),
    allow(dead_code, reason = "read only by the Vulkan fixture tests")
)]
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

/// Op-internal scratch allocations collected by the Vulkan adapter's real planner
/// (`infr_vulkan::collect_fixture_extra_scratch`) for a graph and built-in tuning fixture:
/// - `pooled_today_bytes`: sum over distinct `(tag, bytes)` keys held by `ScratchPool`.
/// - `per_op_ranges`: `[first_op, last_op]` live ranges matching `ExtraScratch`.
#[cfg(vulkan_backend)]
struct OpScratchAnalysis {
    pooled_today_bytes: usize,
    peak_single_op_bytes: usize,
    per_op_ranges: Vec<LiveRange>,
    fixture_scratch: infr_vulkan::FixtureExtraScratch,
}

#[cfg(vulkan_backend)]
fn collect_op_scratch(
    ssa: &Graph,
    fixture_id: &str,
    replay: bool,
    nc_fa: bool,
) -> OpScratchAnalysis {
    let fixture_scratch =
        infr_vulkan::collect_fixture_extra_scratch(fixture_id, ssa, replay, nc_fa);
    let per_op_ranges: Vec<LiveRange> = fixture_scratch
        .extra
        .iter()
        .map(|e| LiveRange {
            bytes: e.size,
            start: e.first_op,
            end: e.last_op,
        })
        .collect();
    let per_op_local: Vec<LiveRange> = fixture_scratch
        .extra
        .iter()
        .map(|e| LiveRange {
            bytes: e.size,
            start: e.first_op,
            end: e.first_op,
        })
        .collect();
    let peak_single_op_bytes = live_lower_bound(&per_op_local);
    let pooled_today_bytes = fixture_scratch.pooled_bytes;
    OpScratchAnalysis {
        pooled_today_bytes,
        peak_single_op_bytes,
        per_op_ranges,
        fixture_scratch,
    }
}

/// Complete estimate for one `(model, pass, depth)` graph under a Vulkan tuning fixture.
#[cfg(vulkan_backend)]
struct GraphEstimate<'a> {
    ssa: std::borrow::Cow<'a, Graph>,
    internals: InternalAnalysis,
    whole_id: PlanStats,
    per_def: PlanStats,
    op_scratch: OpScratchAnalysis,
    combined: PlanStats,
    combined_whole_id: PlanStats,
}

#[cfg(vulkan_backend)]
fn estimate_graph<'a>(graph: &'a Graph) -> GraphEstimate<'a> {
    estimate_graph_for(graph, "rx7900xtx-radv", false, true)
}

#[cfg(vulkan_backend)]
fn estimate_graph_for<'a>(
    graph: &'a Graph,
    fixture_id: &str,
    replay: bool,
    nc_fa: bool,
) -> GraphEstimate<'a> {
    let ssa = graph.ssa_split_internals();
    let internals = analyze_internals(graph);
    let (whole_id, whole_placed) = plan_stats(&internals.whole_id_ranges);
    assert_placements_valid(&whole_placed, ARENA_ALIGN);

    let (per_def, per_def_placed) = plan_stats(&internals.per_def_ranges);
    assert_placements_valid(&per_def_placed, ARENA_ALIGN);

    let op_scratch = collect_op_scratch(&ssa, fixture_id, replay, nc_fa);
    let mut combined_ranges = internals.per_def_ranges.clone();
    combined_ranges.extend(op_scratch.per_op_ranges.iter().cloned());
    let (combined, combined_placed) = plan_stats(&combined_ranges);
    assert_placements_valid(&combined_placed, ARENA_ALIGN);

    let mut whole_combined_ranges = internals.whole_id_ranges.clone();
    whole_combined_ranges.extend(op_scratch.per_op_ranges.iter().cloned());
    let (combined_whole_id, whole_combined_placed) = plan_stats(&whole_combined_ranges);
    assert_placements_valid(&whole_combined_placed, ARENA_ALIGN);

    GraphEstimate {
        ssa,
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
            token_embd: None,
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
    build_model_graph_for_kv(
        spec,
        batch,
        start_pos,
        max_ctx,
        span,
        denoise,
        DType::F16,
        DType::F16,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "test helper forwarding KV dtypes into BuildCx"
)]
fn build_model_graph_for_kv(
    spec: &ModelSpec,
    batch: usize,
    start_pos: usize,
    max_ctx: usize,
    span: Option<std::ops::Range<usize>>,
    denoise: bool,
    k_fmt: DType,
    v_fmt: DType,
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
        k_fmt,
        v_fmt,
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
        h_embed: false,
        gpu_argmax: !denoise && !is_prefill,
        gpu_sample: false,
        gpu_penalties: false,
        copy_logits_to_host: false,
        // The denoise plan takes the `use_ids` build too where the backend holds the canvas
        // gather on the device (`Backend::embed_transpose` on the resident table — Vulkan): its
        // prologue `Op::EmbedGather` writes the `hidden` Internal, instead of the caller
        // uploading host-gathered rows into a bound `hidden` Input.
        use_ids: gpu_embed,
        replay_only: false,
        mtp_verify: false,
        span,
        layer_taps: Vec::new(),
        shared_kv_tap: Vec::new(),
        eb_sample: false,
        eb_stats: false,
        sparse_sc: false,
        sc_fused: false,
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
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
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
#[cfg(vulkan_backend)]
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

/// Single-row MLA decode past `attn_temp_floor_scale` emits zero `Op::AttnTemp` ops and folds
/// the scalar temperature factor into `Op::Mla::scale`; single-row decode before the floor keeps
/// the base scale, and multi-row prefill straddling the floor still emits `Op::AttnTemp` with the
/// unfolded base scale.
#[test]
fn mla_single_row_decode_folds_attention_temperature_into_scale() {
    let base = deepseek2_lite_spec();
    let n_layer = 2;
    let floor_scale = 64u32;
    let temp_scale = 0.1f32;
    let spec = ModelSpec {
        cfg: Config {
            n_layer,
            n_ff_layers: vec![base.cfg.n_ff; n_layer],
            n_layer_kv_from_start: n_layer,
            attn_temp_scale: temp_scale,
            attn_temp_floor_scale: floor_scale,
            ..base.cfg
        },
        ..base
    };
    let dims = super::super::mla::MlaDims {
        key_len: (spec.cfg.head_k_mla + spec.cfg.qk_rope_dim) as u32,
        qk_nope: spec.cfg.head_k_mla as u32,
        qk_rope: spec.cfg.qk_rope_dim as u32,
        q_head_dim: (spec.cfg.head_k_mla + spec.cfg.qk_rope_dim) as u32,
        qrow: (spec.cfg.n_head * (spec.cfg.head_k_mla + spec.cfg.qk_rope_dim)) as u32,
        kv_lora: spec.cfg.kv_lora_rank as u32,
        v_hd: spec.cfg.v_head_dim as u32,
    };
    let base_scale = super::super::mla::mla_score_scale(&spec.cfg, &dims);

    // Single-row decode past `floor_scale`: 0 AttnTemp ops, scale multiplied by factor at pos 128.
    let decode_past = build_model_graph(&spec, 1, 128, 256);
    assert_eq!(
        decode_past
            .ops
            .iter()
            .filter(|op| matches!(op, Op::AttnTemp { .. }))
            .count(),
        0,
        "single-row MLA decode should fold temperature into Op::Mla::scale"
    );
    let expected_factor =
        (f64::from(infr_core::math::ln(2.0 + 1.0)) * f64::from(temp_scale) + 1.0) as f32;
    let mla_scales: Vec<f32> = decode_past
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Mla { scale, .. } => Some(*scale),
            _ => None,
        })
        .collect();
    assert_eq!(mla_scales.len(), n_layer);
    for scale in mla_scales {
        assert_eq!(scale, base_scale * expected_factor);
    }

    // Single-row decode before `floor_scale`: 0 AttnTemp ops, base scale unchanged.
    let decode_before = build_model_graph(&spec, 1, 32, 256);
    assert_eq!(
        decode_before
            .ops
            .iter()
            .filter(|op| matches!(op, Op::AttnTemp { .. }))
            .count(),
        0
    );
    for op in &decode_before.ops {
        if let Op::Mla { scale, .. } = *op {
            assert_eq!(scale, base_scale);
        }
    }

    // Multi-row prefill straddling `floor_scale`: emits Op::AttnTemp and leaves Op::Mla::scale raw.
    let prefill_straddle = build_model_graph(&spec, 4, 62, 256);
    assert_eq!(
        prefill_straddle
            .ops
            .iter()
            .filter(|op| matches!(op, Op::AttnTemp { .. }))
            .count(),
        n_layer
    );
    for op in &prefill_straddle.ops {
        if let Op::Mla { scale, .. } = *op {
            assert_eq!(scale, base_scale);
        }
    }
}

/// One expert's Q4_K_M weight bytes on Qwen3-30B-A3B (`Q4_K` gate + `Q4_K` up + `Q6_K` down).
#[cfg(vulkan_backend)]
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

#[cfg(vulkan_backend)]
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

#[cfg(vulkan_backend)]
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

/// Outside-arena `BufferUsage::Activations` transient allocated during a forward pass of `batch`
/// rows on `cfg`: the padded GEMM destination (`with_padded_dst` in the Vulkan adapter). MoE
/// routing/bucket temps and DeltaNet split-scan scratch are planned inside the arena by
/// `collect_fixture_extra_scratch`.
#[cfg(vulkan_backend)]
fn outside_arena_transients(cfg: &Config, batch: usize) -> u64 {
    if batch <= 1 {
        return 0;
    }
    let rows = batch as u64;
    // The adapter's `with_padded_dst` sizes its temp to whole 64-row tiles of f32.
    rows.next_multiple_of(64) * cfg.n_embd as u64 * 4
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

#[cfg(vulkan_backend)]
#[test]
fn act_arena_reserve_covers_planned_arena_across_models() {
    let tile_fixtures: Vec<&'static str> = infr_vulkan::builtin_fixture_ids()
        .into_iter()
        .filter_map(|(id, has_tile)| has_tile.then_some(id))
        .collect();
    assert!(!tile_fixtures.is_empty(), "expected score-tile fixtures");
    for spec in all_model_specs() {
        for &depth in &REPORT_DEPTHS {
            for batch in [DEFAULT_PREFILL_CHUNK, 1] {
                let want_ctx = (depth + batch).max(1);
                let g = build_model_graph(&spec, batch, depth, want_ctx);
                for &fixture_id in &tile_fixtures {
                    let est = estimate_graph_for(&g, fixture_id, false, true);
                    let ssa_plan = plan_arena_with_scratch(
                        &est.ssa,
                        ARENA_ALIGN,
                        alloc_scratch_bytes,
                        &est.op_scratch.fixture_scratch.extra,
                    );
                    assert_eq!(
                        ssa_plan.verify_no_overlaps(),
                        Ok(()),
                        "{} {fixture_id} batch={batch} depth={depth}: SSA ArenaPlan overlap",
                        spec.name,
                    );
                    assert_eq!(
                        ssa_plan.total_bytes, est.combined.greedy_bytes,
                        "{} {fixture_id} batch={batch} depth={depth}: SSA ArenaPlan ({}) != per-def optimum ({})",
                        spec.name, ssa_plan.total_bytes, est.combined.greedy_bytes,
                    );
                    assert!(
                        ssa_plan.total_bytes <= est.combined_whole_id.greedy_bytes,
                        "{} {fixture_id} batch={batch} depth={depth}: SSA ArenaPlan ({}) exceeded whole-ID ({})",
                        spec.name,
                        ssa_plan.total_bytes,
                        est.combined_whole_id.greedy_bytes,
                    );
                    if batch > 1 {
                        assert!(
                            ssa_plan.total_bytes < est.combined_whole_id.greedy_bytes,
                            "{} {fixture_id} batch={batch} depth={depth}: SSA ArenaPlan ({}) did not shrink vs whole-ID ({})",
                            spec.name,
                            ssa_plan.total_bytes,
                            est.combined_whole_id.greedy_bytes,
                        );
                    }
                    let hidden_io = (batch * spec.cfg.n_embd * 4) as u64;
                    let outside = outside_arena_transients(&spec.cfg, batch);
                    let need = ssa_plan.total_bytes as u64
                        + hidden_io
                        + outside
                        + logits_row_bytes(&spec.cfg);
                    let arena_reserve =
                        dense_act_reserve_for(&spec.cfg, want_ctx, DEFAULT_PREFILL_CHUNK, true);
                    let separate_reserve =
                        dense_act_reserve_for(&spec.cfg, want_ctx, DEFAULT_PREFILL_CHUNK, false);
                    assert!(
                        arena_reserve >= need,
                        "{} {fixture_id} batch={batch} depth={depth}: arena reserve {arena_reserve} < needed {need} \
                         (ssa_arena={}, hidden_io={hidden_io}, outside={outside}, logits={})",
                        spec.name,
                        ssa_plan.total_bytes,
                        logits_row_bytes(&spec.cfg),
                    );
                    assert!(
                        arena_reserve < separate_reserve,
                        "{} {fixture_id} batch={batch} depth={depth}: arena reserve {arena_reserve} not below \
                         separate {separate_reserve}",
                        spec.name,
                    );
                }
            }
        }
    }
}

/// Plan `g`'s arena with the adapter's scratch collector, check that a `from` op's scratch is
/// held through the `into` op fused into it, and check the placement reserve covers the plan.
#[cfg(vulkan_backend)]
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
    let extended = g.ops.windows(2).enumerate().any(|(i, w)| {
        from(&w[0]) && into(&w[1]) && est.op_scratch.fixture_scratch.op_scratch_reaches_next(i)
    });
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
#[cfg(vulkan_backend)]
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

/// When K or V uses a non-f16 format on Vulkan, the prefill graph's planned `ExtraScratch`
/// includes `kvdeq_k` and/or `kvdeq_v`, pushing the real arena peak past the f16-KV reserve;
/// `dense_act_reserve_for_kv` covers the real planned arena across built-in Vulkan fixtures.
#[cfg(vulkan_backend)]
#[test]
fn act_arena_reserve_covers_kvdeq_for_non_f16_kv() {
    use crate::seam::dense_act_reserve_for_kv;

    let tile_fixtures: Vec<&'static str> = infr_vulkan::builtin_fixture_ids()
        .into_iter()
        .filter_map(|(id, has_tile)| has_tile.then_some(id))
        .collect();
    assert!(!tile_fixtures.is_empty(), "expected score-tile fixtures");

    let spec = qwen3_8b_spec();
    let batch = DEFAULT_PREFILL_CHUNK;
    let depth = 32_768usize;
    let want_ctx = depth + batch;

    for (k_fmt, v_fmt) in [(DType::Q8_0, DType::F16), (DType::Q8_0, DType::Q8_0)] {
        let (g, _) = build_model_graph_for_kv(
            &spec,
            batch,
            depth,
            want_ctx,
            Some(0..spec.cfg.n_layer),
            false,
            k_fmt,
            v_fmt,
        );
        let f16_reserve = dense_act_reserve_for(&spec.cfg, want_ctx, batch, true);
        let kvdeq_reserve =
            dense_act_reserve_for_kv(&spec.cfg, want_ctx, batch, true, false, k_fmt, v_fmt);
        assert!(kvdeq_reserve > f16_reserve);

        for &fixture_id in &tile_fixtures {
            let est = estimate_graph_for(&g, fixture_id, false, true);
            let ssa_plan = plan_arena_with_scratch(
                &est.ssa,
                ARENA_ALIGN,
                alloc_scratch_bytes,
                &est.op_scratch.fixture_scratch.extra,
            );
            let hidden_io = (batch * spec.cfg.n_embd * 4) as u64;
            let outside = outside_arena_transients(&spec.cfg, batch);
            let need =
                ssa_plan.total_bytes as u64 + hidden_io + outside + logits_row_bytes(&spec.cfg);
            assert!(
                kvdeq_reserve >= need,
                "{fixture_id} ({k_fmt:?}/{v_fmt:?}): kvdeq reserve {kvdeq_reserve} < needed {need}"
            );
            if k_fmt != DType::F16 && v_fmt != DType::F16 {
                assert!(
                    need > f16_reserve,
                    "{fixture_id} ({k_fmt:?}/{v_fmt:?}): real arena peak {need} must exceed f16 \
                     reserve {f16_reserve} (proving the test failed before the fix)"
                );
            }
        }
    }
}

/// Compare the no-score-tile activation reserve against the planned arena plus the router's
/// split-K partials for one graph under a no-tile Vulkan tuning fixture. Returns whether any
/// attention op in the graph routed to split-K.
#[cfg(vulkan_backend)]
fn assert_no_tile_reserve_covers(
    spec: &ModelSpec,
    graph: &Graph,
    batch: usize,
    want_ctx: usize,
    ubatch: usize,
    fixture_id: &str,
    nc_fa: bool,
) -> bool {
    let est = estimate_graph_for(graph, fixture_id, false, nc_fa);
    let split_seen = est.op_scratch.fixture_scratch.has_attn_split_k;
    let ssa_plan = plan_arena_with_scratch(
        &est.ssa,
        ARENA_ALIGN,
        alloc_scratch_bytes,
        &est.op_scratch.fixture_scratch.extra,
    );
    assert_eq!(
        ssa_plan.verify_no_overlaps(),
        Ok(()),
        "{} {fixture_id} batch={batch}: SSA ArenaPlan overlap",
        spec.name,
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
        "{} {fixture_id} batch={batch} want_ctx={want_ctx} ubatch={ubatch}: no-tile arena reserve {reserve} < needed \
         {need} (ssa_arena={}, hidden_io={hidden_io}, outside={outside}, logits={})",
        spec.name,
        ssa_plan.total_bytes,
        logits_row_bytes(&spec.cfg),
    );
    split_seen
}

/// On a device without the score tile, the reserve covers the adapter's planned scratch (including
/// split-K partials from the real attention router) for short turns (rows 1, 7, 23 and 63 below
/// and above the 8192-key depth gate) at the 128- and 1024-row placement rungs under every no-tile
/// built-in tuning fixture, and for a 256-row canvas pass — the blocker case the tile keeps its
/// price for. The one-row arm exercises the static split-K route (`replay = false`). The gemma-3-1b
/// shape's one KV head makes `attn_nc_fa.min_head_rows` decisive at 23 rows.
#[cfg(vulkan_backend)]
#[test]
fn act_arena_reserve_covers_router_split_scratch_without_score_tile() {
    let mut short_models = all_model_specs();
    short_models.push(gemma3_1b_spec());
    let no_tile_fixtures: Vec<&'static str> = infr_vulkan::builtin_fixture_ids()
        .into_iter()
        .filter_map(|(id, has_tile)| (!has_tile).then_some(id))
        .collect();
    assert!(
        !no_tile_fixtures.is_empty(),
        "expected no-score-tile fixtures"
    );
    for fixture_id in no_tile_fixtures {
        let mut short_split_seen = false;
        for spec in &short_models {
            for depth in [4096usize, 16_384] {
                for rows in [1usize, 7, 23, 63] {
                    let want_ctx = (depth + rows).max(1);
                    let g = build_model_graph_for(spec, rows, depth, want_ctx, false);
                    for ubatch in [128usize, DEFAULT_PREFILL_CHUNK] {
                        short_split_seen |= assert_no_tile_reserve_covers(
                            spec, &g, rows, want_ctx, ubatch, fixture_id, true,
                        );
                    }
                }
            }
        }
        assert!(
            short_split_seen,
            "{fixture_id}: no short turn routed to split-K, so the arm tested nothing",
        );
        let canvas = diffusion_gemma_spec();
        for depth in [4096usize, 32_768, 65_536] {
            let rows = canvas.cfg.canvas_length;
            let want_ctx = depth + rows;
            let g = build_model_graph_for(&canvas, rows, depth, want_ctx, true);
            assert!(
                !assert_no_tile_reserve_covers(&canvas, &g, rows, want_ctx, rows, fixture_id, true),
                "{fixture_id}: with nc_fa on, the canvas pass should take attn_nc_fa",
            );
            assert!(
                assert_no_tile_reserve_covers(&canvas, &g, rows, want_ctx, rows, fixture_id, false),
                "{fixture_id}: with nc_fa off, the canvas pass did not route to split-K",
            );
        }
    }
}

/// On a device without the score tile, the reserve covers the real Vulkan router's rows-batched
/// split-K partials for 1-KV-head (8 and 16 Q heads, 32768 keys, 23-row turn) and 2-KV-head (16 Q
/// heads, 131072 keys, 11-row turn) head-128 no-window models.
#[cfg(vulkan_backend)]
#[test]
fn act_arena_reserve_covers_head128_no_window_rows_batched_split_k() {
    let no_tile_fixtures: Vec<&'static str> = infr_vulkan::builtin_fixture_ids()
        .into_iter()
        .filter_map(|(id, has_tile)| (!has_tile).then_some(id))
        .collect();
    assert!(!no_tile_fixtures.is_empty());

    let head128_spec = |name: &'static str, n_head: usize, n_kv: usize| {
        let base = qwen3_8b_spec();
        let n_layer = 2;
        ModelSpec {
            name,
            cfg: Config {
                n_layer,
                n_head,
                n_kv,
                n_kv_swa: n_kv,
                n_embd: 1024,
                n_ff: 3072,
                n_ff_layers: vec![3072; n_layer],
                n_layer_kv_from_start: n_layer,
                ..base.cfg
            },
            ..base
        }
    };

    let cases = [
        (head128_spec("hd128-1kv-8q", 8, 1), 32_768usize, 23usize),
        (head128_spec("hd128-1kv-16q", 16, 1), 32_768usize, 23usize),
        (head128_spec("hd128-2kv-16q", 16, 2), 131_072usize, 11usize),
    ];

    for (spec, want_ctx, rows) in &cases {
        let depth = want_ctx - rows;
        let g = build_model_graph_for(spec, *rows, depth, *want_ctx, false);
        for &fixture_id in &no_tile_fixtures {
            let mut split_seen = false;
            for &ubatch in &[*rows, 128, 256, DEFAULT_PREFILL_CHUNK] {
                split_seen |= assert_no_tile_reserve_covers(
                    spec, &g, *rows, *want_ctx, ubatch, fixture_id, true,
                );
            }
            if fixture_id != "intel-rplu-igpu-anv" {
                assert!(
                    split_seen,
                    "{} {fixture_id}: expected rows-batched split-K at rows={rows} ctx={want_ctx}",
                    spec.name
                );
            }
        }
    }
}

/// The placement price never falls as the context or the chunk height grows, on every shape in the
/// model list, with and without the score tile, for both reserve paths.
#[test]
fn reserve_price_never_falls_as_ctx_or_ubatch_grows() {
    const CTX: [usize; 11] = [
        64, 128, 192, 193, 256, 257, 512, 4096, 32_768, 131_072, 262_144,
    ];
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
    const CTX: [usize; 10] = [64, 128, 192, 193, 256, 257, 4096, 32_768, 131_072, 262_144];
    const UBATCH: [usize; 7] = [1, 11, 23, 128, 256, 512, 1024];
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

#[cfg(vulkan_backend)]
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

    // Outside-arena / inactive transients note.
    println!(
        "\n=== Outside-Arena / Inactive Transients (not in `collect_fixture_extra_scratch`) ==="
    );
    for line in [
        "- `with_padded_dst` GEMM destination temp (outside the arena when a fused Linear+Add writes an `Input`).",
        "- Optional `moe_qha` / `moe_dha` outlier-remainder pools (`quant_q8.experts_hi`, off by default on Q4_K_M).",
        "- `kvdeq_k` / `kvdeq_v` (quantized KV dequant scratch, inactive on default f16 KV).",
        "- `DynAttnCtx` replay args (outside the arena on record-once decode replay).",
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

/// `build_graph` sets `Graph::part_of_routed` for every layer-span graph (`span: Some(_)`) iff
/// the model has at least one routed MoE layer (`Config::is_moe_layer`), so a dense-only span
/// of a mixed dense/MoE model still answers `true` to `Graph::has_routed_experts()` while
/// whole-model builds (`span: None`) and dense-only models leave `part_of_routed` `false`.
#[test]
fn a_layer_span_marks_part_of_routed_from_the_whole_model() {
    let has_moe_ffn = |g: &Graph| g.ops.iter().any(|op| matches!(op, Op::MoeFfn { .. }));

    // Pure dense model: neither whole-model nor layer-span graphs carry `part_of_routed` or
    // routed expert ops.
    let dense = qwen3_8b_spec();
    for (batch, span) in [(1, None), (2, None), (2, Some(0..1)), (2, Some(1..2))] {
        let (g, _) = build_model_graph_with(&dense, batch, 0, 4096, span.clone());
        assert!(!g.part_of_routed, "dense batch={batch} span={span:?}");
        assert!(!has_moe_ffn(&g), "dense batch={batch} span={span:?}");
        assert!(!g.has_routed_experts(), "dense batch={batch} span={span:?}");
    }

    // All-MoE model: a whole-model build leaves `part_of_routed` false (its own `Op::MoeFfn`
    // ops answer `has_routed_experts()`), while a layer-span build sets `part_of_routed`.
    let moe = qwen3_30b_a3b_spec();
    let (whole_moe, _) = build_model_graph_with(&moe, 1, 0, 4096, None);
    assert!(!whole_moe.part_of_routed);
    assert!(has_moe_ffn(&whole_moe));
    assert!(whole_moe.has_routed_experts());

    let (span_moe, _) = build_model_graph_with(&moe, 2, 0, 4096, Some(0..1));
    assert!(span_moe.part_of_routed);
    assert!(has_moe_ffn(&span_moe));
    assert!(span_moe.has_routed_experts());

    // MoE-configured model whose layers are all dense (`n_layer_dense_lead == n_layer`):
    // `is_moe_layer` is false for every layer, so a span must NOT set `part_of_routed`.
    let mut all_dense_lead = qwen3_30b_a3b_spec();
    all_dense_lead.cfg.n_layer = 2;
    all_dense_lead.cfg.n_layer_kv_from_start = 2;
    all_dense_lead.cfg.n_ff_layers = vec![6144; 2];
    all_dense_lead.cfg.n_layer_dense_lead = 2;
    let (all_dense_span, _) = build_model_graph_with(&all_dense_lead, 2, 0, 4096, Some(0..1));
    assert!(!all_dense_span.part_of_routed);
    assert!(!has_moe_ffn(&all_dense_span));
    assert!(!all_dense_span.has_routed_experts());

    // Mixed dense + MoE models: both `n_layer_dense_lead` and `moe_interleave_step` (where
    // neither the first nor last layer is MoE). Every span gets `part_of_routed = true` and
    // `has_routed_experts() = true`, even a dense-only span that emits no `Op::MoeFfn`.
    let mut lead_dense = qwen3_30b_a3b_spec();
    lead_dense.cfg.n_layer = 2;
    lead_dense.cfg.n_layer_kv_from_start = 2;
    lead_dense.cfg.n_ff_layers = vec![6144; 2];
    lead_dense.cfg.n_layer_dense_lead = 1;
    let (lead_whole, _) = build_model_graph_with(&lead_dense, 1, 0, 4096, None);
    assert!(!lead_whole.part_of_routed);
    assert!(has_moe_ffn(&lead_whole));
    assert!(lead_whole.has_routed_experts());

    let (lead_dense_span, _) = build_model_graph_with(&lead_dense, 2, 0, 4096, Some(0..1));
    assert!(!has_moe_ffn(&lead_dense_span));
    assert!(lead_dense_span.part_of_routed);
    assert!(lead_dense_span.has_routed_experts());

    let (lead_moe_span, _) = build_model_graph_with(&lead_dense, 2, 0, 4096, Some(1..2));
    assert!(has_moe_ffn(&lead_moe_span));
    assert!(lead_moe_span.part_of_routed);
    assert!(lead_moe_span.has_routed_experts());

    let mut interleaved = qwen3_30b_a3b_spec();
    interleaved.cfg.n_layer = 3;
    interleaved.cfg.n_layer_kv_from_start = 3;
    interleaved.cfg.n_ff_layers = vec![6144; 3];
    interleaved.cfg.moe_interleave_step = 2; // layer 0 dense, layer 1 MoE, layer 2 dense
    for (span, expect_moe_op) in [(0..1, false), (1..2, true), (2..3, false)] {
        let (g, _) = build_model_graph_with(&interleaved, 2, 0, 4096, Some(span.clone()));
        assert_eq!(has_moe_ffn(&g), expect_moe_op, "interleaved span={span:?}");
        assert!(g.part_of_routed, "interleaved span={span:?}");
        assert!(g.has_routed_experts(), "interleaved span={span:?}");
    }
}
