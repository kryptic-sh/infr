//! Whether a graph's decode can be recorded once and replayed, and why not when it cannot.

use super::*;

/// Record-once replay applies to a single-token decode graph the `_dyn` kernels cover: every
/// `Attention` is `rows==1` with a replayable KV dtype (f16, or coupled Q8_0); RoPE rides on
/// `QkNormRope` or an f16-out standalone `Rope` (including `freq_factors` via `rope_f16_dyn_ff`).
/// SWA windows/scale/Softcap/MoeFfn/QkNorm and the qwen35 recurrent ops (`Conv1dSilu`/`DeltaNet`)
/// are all replay-safe. Anything else (prefill batches, dequant-prepass KV dtypes, f32 in-place
/// Rope) falls back to the static per-execute path.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn decode_eligible(be_: &VulkanBackend, graph: &Graph) -> bool {
    let refusal = if be_.cfg().kernels.vulkan.replay {
        compile_refusal_with(graph, be_.tuning().kv_inline_decode)
    } else {
        Some(DecodeRefusal::NoReplayKnob)
    };
    be_.note_decode_refusal(refusal.map(DecodeRefusal::name));
    refusal.is_none()
}

/// Whether [`compile_refusal`] is `None`.
#[cfg(test)]
pub(super) fn graph_decode_eligible(graph: &Graph) -> bool {
    compile_refusal(graph).is_none()
}

/// The refusal a compile notes for `graph` where the configuration replays: `None` exactly when
/// [`graph_decode_refusal`] is. An attention of other than one row refuses the graph whatever else
/// it holds, so it is looked for first: a prefill graph is compiled once per chunk, and the full
/// refusal plans the KV fusions before its walk reaches that attention. Such a graph is noted as
/// [`DecodeRefusal::AttentionShape`], unless [`unplanned_refusal`] names it.
#[cfg(test)]
pub(super) fn compile_refusal(graph: &Graph) -> Option<DecodeRefusal> {
    compile_refusal_with(graph, false)
}

/// [`compile_refusal`] parameterized on `kv_inline_decode` (`kv.inline_decode`): when enabled,
/// coupled mainline low-bit KV caches (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`) replay via
/// `quant_kv_*_dyn` and `attn_partial_dynac_ml_*_bda`.
pub(super) fn compile_refusal_with(graph: &Graph, kv_inline_decode: bool) -> Option<DecodeRefusal> {
    let batched = graph.ops.iter().enumerate().find_map(|(op, o)| match o {
        Op::Attention { rows, head_dim, .. } | Op::MsaAttention { rows, head_dim, .. }
            if *rows != 1 =>
        {
            Some(DecodeRefusal::AttentionShape {
                op,
                rows: *rows,
                head_dim: *head_dim,
            })
        }
        _ => None,
    });
    match batched {
        Some(batched) => unplanned_refusal(graph).or(Some(batched)),
        None => graph_decode_refusal_with(graph, kv_inline_decode),
    }
}

/// Why [`decode_eligible`] refuses a graph. A compile builds one for each ineligible graph (each
/// prefill chunk, each per-token compile of a model that cannot replay), so it holds only `Copy`
/// data; the text is formatted only for the error a replay-only graph gets (`Graph::replay_only`).
#[derive(Clone, Copy, Debug)]
pub(super) enum DecodeRefusal {
    NoReplayKnob,
    GraphOptOut,
    NoDynKernel {
        op: usize,
        kind: &'static str,
    },
    AttentionShape {
        op: usize,
        rows: u32,
        head_dim: u32,
    },
    AttentionSinksOrBias {
        op: usize,
    },
    MixedKvLen {
        op: usize,
        kv_len: u32,
        prev: u32,
    },
    MixedSsmaxPos {
        op: usize,
        pos: u32,
        prev: u32,
    },
    MixedAttnTempPos {
        op: usize,
        pos: u32,
        prev: u32,
    },
    KvDtype {
        op: usize,
        k: infr_core::DType,
        v: infr_core::DType,
    },
    F32Rope {
        op: usize,
    },
    NotADecode,
}

impl DecodeRefusal {
    /// The reason without its op and shapes: the op kind that has no dyn kernel, else the
    /// variant's name ([`VulkanBackend::decode_refusal`]).
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::NoReplayKnob => "NoReplayKnob",
            Self::GraphOptOut => "GraphOptOut",
            Self::NoDynKernel { kind, .. } => kind,
            Self::AttentionShape { .. } => "AttentionShape",
            Self::AttentionSinksOrBias { .. } => "AttentionSinksOrBias",
            Self::MixedKvLen { .. } => "MixedKvLen",
            Self::MixedSsmaxPos { .. } => "MixedSsmaxPos",
            Self::MixedAttnTempPos { .. } => "MixedAttnTempPos",
            Self::KvDtype { .. } => "KvDtype",
            Self::F32Rope { .. } => "F32Rope",
            Self::NotADecode => "NotADecode",
        }
    }
}

impl std::fmt::Display for DecodeRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::NoReplayKnob => f.write_str("kernels.vulkan.replay is off (INFR_SEAM_REPLAY=0)"),
            Self::GraphOptOut => f.write_str("the graph opted out (Graph::no_decode_replay)"),
            Self::NoDynKernel { op, kind } => write!(f, "op {op} ({kind}): no dyn kernel"),
            Self::AttentionShape { op, rows, head_dim } => write!(
                f,
                "op {op} (Attention): rows {rows} / head_dim {head_dim} is not a replayable \
                 decode shape"
            ),
            Self::AttentionSinksOrBias { op } => {
                write!(f, "op {op} (Attention): key_bias / comp have no dyn kernel")
            }
            Self::MixedKvLen { op, kv_len, prev } => write!(
                f,
                "op {op} (Attention): kv_len {kv_len} differs from an earlier attention's {prev}, \
                 so this is not a single-token decode"
            ),
            Self::MixedSsmaxPos { op, pos, prev } => write!(
                f,
                "op {op} (Ssmax): pos {pos} differs from an earlier ssmax's {prev}, \
                 so this is not a single-token decode"
            ),
            Self::MixedAttnTempPos { op, pos, prev } => write!(
                f,
                "op {op} (AttnTemp): pos {pos} differs from an earlier attn_temp's {prev}, \
                 so this is not a single-token decode"
            ),
            Self::KvDtype { op, k, v } => {
                write!(
                    f,
                    "op {op} (Attention): KV cache {k:?}/{v:?} has no dyn kernel"
                )
            }
            Self::F32Rope { op } => {
                write!(f, "op {op} (Rope): only the f16-out rope has a dyn kernel")
            }
            Self::NotADecode => {
                f.write_str("not a single-token decode: it needs a rope op and an attention op")
            }
        }
    }
}

/// Why [`decode_eligible`] refuses `graph`, or `None` when it replays.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub(super) fn decode_refusal(be_: &VulkanBackend, graph: &Graph) -> Option<DecodeRefusal> {
    // `kernels.vulkan.replay = false` (`INFR_SEAM_REPLAY=0`) forces the static per-execute path
    // (INFR_PROF_OPS timestamps work there; the replay path can't report them). The llama
    // runner reads the same field.
    if !be_.cfg().kernels.vulkan.replay {
        return Some(DecodeRefusal::NoReplayKnob);
    }
    graph_decode_refusal_with(graph, be_.tuning().kv_inline_decode)
}

/// Why `graph` itself could not replay, whatever the configuration says: [`decode_refusal`] less
/// `replay = false`. `None` for a single-token decode the replay lowering serves, which
/// `execute_static` then lowers the same way when it runs one.
#[cfg(test)]
pub(super) fn graph_decode_refusal(graph: &Graph) -> Option<DecodeRefusal> {
    graph_decode_refusal_with(graph, false)
}

pub(super) fn graph_decode_refusal_with(
    graph: &Graph,
    kv_inline_decode: bool,
) -> Option<DecodeRefusal> {
    if let Some(refusal) = unplanned_refusal(graph) {
        return Some(refusal);
    }
    let kv_fused = infr_core::fusion::plan_fusions(
        graph,
        &infr_core::fusion::FusionCfg {
            linear_add: None,
            kv_write: Some(infr_core::fusion::KvWriteMode::Full),
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: infr_core::fusion::MlaIndexerFolds {
                mla_kv: true,
                indexer_kv: true,
                rope_gain: true,
                indexer_mask: true,
            },
            softcap: None,
        },
    );
    graph_decode_refusal_with_kv(graph, &kv_fused.skip, kv_inline_decode)
}

/// [`graph_decode_refusal_with`] with the fusion skips already planned (`plan.skip` from
/// `plan_fusions` with the adapter's `FusionCfg`), so a caller that already planned the graph
/// does not plan it again.
pub(super) fn graph_decode_refusal_with_kv(
    graph: &Graph,
    kv_skip: &std::collections::HashSet<usize>,
    kv_inline_decode: bool,
) -> Option<DecodeRefusal> {
    if let Some(refusal) = unplanned_refusal(graph) {
        return Some(refusal);
    }
    let mut has_rope = false;
    let mut has_attn = false;
    // The KV-write fusions the adapter plans: a `WriteKv` whose op index the plan absorbs is
    // written by its producer's (or a fused chain's) kernel. It covers Rope/QkNormRope →
    // WriteKv, Llama4's Rope → QkNorm → WriteKv chain, QkNorm → WriteKv (V-side), and the
    // `mla_kv` / `indexer_kv` folds; those graphs are refused all the same, by their `Op::Mla`,
    // `Op::LightningIndexer` or f32 `Rope` ops.
    // Record-once replay drives ALL pos-dependent ops (QkNormRope/WriteKv/Attention) from ONE shared
    // `params` position (a single-token decode: every layer sits at the same absolute position). A
    // graph whose attention ops sit at DIFFERENT positions (e.g. the MTP self-chaining draft, which
    // unrolls n_steps single-token forwards at consecutive positions p, p+1, … into one graph) is
    // NOT a single-token decode — replaying it would collapse every step onto the same KV row + RoPE
    // angle + kv_len. Force those onto the static per-op-position path.
    let mut attn_kv_len: Option<u32> = None;
    let mut ssmax_pos: Option<u32> = None;
    let mut attn_temp_pos: Option<u32> = None;
    let _ = kv_skip;
    for (i, op) in graph.ops.iter().enumerate() {
        match op {
            // Standalone f16→f16 `WriteKv` (e.g. NoPE layers in SmolLM3 / Llama 4, or post-RoPE
            // L2-normed K) replays via `store_f16_f16_dyn` / `store_f16_f16_dyn_bda` (reading
            // `p_pos` and wrapping by `cap_rows`). Addressed/bias f16-source writes are refused
            // by lowering anyway.
            Op::WriteKv {
                src,
                cache,
                src_off,
                src_stride,
                bias,
                ..
            } if matches!(graph.desc(*src).dtype, infr_core::DType::F16)
                && matches!(graph.desc(*cache).dtype, infr_core::DType::F16)
                && (*src_off != 0 || *src_stride != 0 || bias.is_some()) =>
            {
                return Some(DecodeRefusal::NoDynKernel {
                    op: i,
                    kind: "AddressedF16WriteKv",
                });
            }
            Op::WriteKv {
                cache,
                src_off,
                src_stride,
                bias,
                ..
            } if (lower::attention::is_kv_inline_replay(graph.desc(*cache).dtype)
                || is_kv_dense_alt(graph.desc(*cache).dtype))
                && (*src_off != 0 || *src_stride != 0 || bias.is_some()) =>
            {
                return Some(DecodeRefusal::NoDynKernel {
                    op: i,
                    kind: "AddressedQuantWriteKv",
                });
            }
            // Any mask (SWA windows ride push constants + the window-aware prologue) and any
            // scale (gemma4 uses 1.0) — both are baked per-layer into the recorded dispatch.
            // hd%4 ≤ 512 keeps every layer on the self-chunking split path or the scalar
            // fallback, both of which take scale/window.
            Op::Attention {
                rows,
                n_kv,
                head_dim,
                k_cache,
                v_cache,
                kv_len,
                sinks,
                key_bias,
                comp,
                ..
            } => {
                has_attn = true;
                if *rows != 1 || *head_dim % 4 != 0 || *head_dim > 512 {
                    return Some(DecodeRefusal::AttentionShape {
                        op: i,
                        rows: *rows,
                        head_dim: *head_dim,
                    });
                }
                // Score bias (`key_bias`) and compressed key segments (`comp`) live on the
                // static `attn_kv.comp` builds and have no params-driven `_dyn` twin. Plain
                // per-head `sinks` replay via `attn_combine_live_sinks` / `attn_kv_dyn_sinks`.
                let _ = sinks;
                if key_bias.is_some() || comp.is_some() {
                    return Some(DecodeRefusal::AttentionSinksOrBias { op: i });
                }
                // Multi-position graph (see the comment above `attn_kv_len`): different kv_len across
                // attention ops ⟹ not a single-token decode ⟹ ineligible for record-once replay.
                match attn_kv_len {
                    Some(prev) if prev != *kv_len => {
                        return Some(DecodeRefusal::MixedKvLen {
                            op: i,
                            kv_len: *kv_len,
                            prev,
                        });
                    }
                    _ => attn_kv_len = Some(*kv_len),
                }
                // A COUPLED Q8_0 KV cache (K==V==Q8) replays: store_q8_dyn writes the row at
                // params' pos and the planar-Q8 dyn attention kernels (attn_kv_dyn_q8 /
                // attn_partial_dynac_q8) read it. (The historic "store_q8_dyn mis-decodes under
                // replay" was actually the Attention lowering passing the ROW capacity where the
                // Q8 kernels expect the ELEMENT capacity `cap` — the planar scales-region base —
                // see the `cap_rows` fix at the Dynamic Attention branch.) A DECOUPLED Q8 side
                // still forces static: the dyn kernels' q8 variant dequants BOTH sides, and the
                // per-side mixed read only exists on the static attn_partial/attn_kv path.
                // The dequant→f16 prepass dtypes (low-bit block quants, f32/bf16, turbo) force
                // static too — their WriteKv/prepass have no dyn kernels.
                // Coupled mainline low-bit KV caches (`Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `IQ4_NL`)
                // replay via `quant_kv_*_dyn` and `attn_partial_dynac_ml_*_bda` when
                // `kv.inline_decode` is enabled and the cache fits the split-K partial ceiling
                // (`ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS`, above which `replay_with` falls
                // back to scalar `attn_kv_dyn`, which has no inline low-bit decoder). All other
                // prepass dtypes (or decoupled sides) stay on the static path.
                let (kdt, vdt) = (graph.desc(*k_cache).dtype, graph.desc(*v_cache).dtype);
                let k_q8 = matches!(kdt, infr_core::DType::Q8_0);
                let v_q8 = matches!(vdt, infr_core::DType::Q8_0);
                let row_elems = (*n_kv as usize).saturating_mul(*head_dim as usize);
                let inline_replay = kv_inline_decode
                    && kdt == vdt
                    && lower::attention::is_kv_inline_replay(kdt)
                    && graph
                        .desc(*k_cache)
                        .numel()
                        .checked_div(row_elems)
                        .is_some_and(|cap_rows| {
                            cap_rows <= ATTN_PARTIAL_MAX_CHUNK * ATTN_MAX_CHUNKS
                        });
                let dense_alt_replay = kdt == vdt && is_kv_dense_alt(kdt);
                if !inline_replay
                    && !dense_alt_replay
                    && (k_q8 != v_q8 || is_kv_prepass(kdt) || is_kv_prepass(vdt))
                {
                    return Some(DecodeRefusal::KvDtype {
                        op: i,
                        k: kdt,
                        v: vdt,
                    });
                }
            }
            Op::LightningIndexer {
                k_cache,
                rows,
                kv_len,
                head_dim,
                top_k,
                block_ratio,
                ..
            } => {
                let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
                if *rows != 1
                    || *block_ratio == 0
                    || *kv_len == 0
                    || *top_k == 0
                    || !head_dim.is_multiple_of(2)
                    || graph.desc(*k_cache).dtype != infr_core::DType::F16
                    || cap_rows < *top_k
                {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "LightningIndexer",
                    });
                }
            }
            Op::LightningIndexerCand {
                k_cache,
                rows,
                kv_len,
                head_dim,
                top_k,
                cand_block_size,
                cand_top_k,
                block_ratio,
                ..
            } => {
                let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
                if *rows != 1
                    || *block_ratio == 0
                    || *kv_len == 0
                    || *top_k == 0
                    || *cand_block_size == 0
                    || *cand_top_k == 0
                    || !head_dim.is_multiple_of(2)
                    || graph.desc(*k_cache).dtype != infr_core::DType::F16
                    || cap_rows < *top_k
                    || cap_rows.div_ceil(*cand_block_size) < *cand_top_k
                {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "LightningIndexerCand",
                    });
                }
            }
            Op::MsaIndexer {
                k_cache,
                rows,
                kv_len,
                head_dim,
                block_size,
                top_k,
                ..
            } => {
                let cap_rows = (graph.desc(*k_cache).numel() / (*head_dim as usize).max(1)) as u32;
                if *rows != 1
                    || *kv_len == 0
                    || *block_size == 0
                    || *top_k == 0
                    || !head_dim.is_multiple_of(2)
                    || (*head_dim as usize) > lower::attention::ATTN_KV_MAX_HD
                    || graph.desc(*k_cache).dtype != infr_core::DType::F16
                    || cap_rows.div_ceil(*block_size) < *top_k
                {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "MsaIndexer",
                    });
                }
            }
            Op::MsaAttention {
                k_cache,
                v_cache,
                rows,
                kv_len,
                head_dim,
                block_size,
                top_k,
                ..
            } => {
                has_attn = true;
                if *rows != 1
                    || *kv_len == 0
                    || *block_size == 0
                    || *top_k == 0
                    || !head_dim.is_multiple_of(2)
                    || (*head_dim as usize) > lower::attention::ATTN_KV_MAX_HD
                {
                    return Some(DecodeRefusal::AttentionShape {
                        op: i,
                        rows: *rows,
                        head_dim: *head_dim,
                    });
                }
                let (kdt, vdt) = (graph.desc(*k_cache).dtype, graph.desc(*v_cache).dtype);
                if kdt != infr_core::DType::F16 || vdt != infr_core::DType::F16 {
                    return Some(DecodeRefusal::KvDtype {
                        op: i,
                        k: kdt,
                        v: vdt,
                    });
                }
                match attn_kv_len {
                    Some(prev) if prev != *kv_len => {
                        return Some(DecodeRefusal::MixedKvLen {
                            op: i,
                            kv_len: *kv_len,
                            prev,
                        });
                    }
                    _ => attn_kv_len = Some(*kv_len),
                }
            }
            Op::IndexPool {
                k_cache,
                ape,
                kpool,
                n_embd,
                ..
            } => {
                if *kpool == 0
                    || *n_embd == 0
                    || !n_embd.is_multiple_of(2)
                    || graph.desc(*k_cache).dtype != infr_core::DType::F16
                    || graph.desc(*ape).dtype != infr_core::DType::F32
                {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "IndexPool",
                    });
                }
            }
            Op::IndexPoolSelect {
                rows,
                kv_len,
                n_pool,
                kpool,
                n_head,
                head_dim,
                n_top_pool,
                ..
            } => {
                if *rows != 1
                    || *kv_len == 0
                    || *n_pool == 0
                    || *kpool == 0
                    || *n_head == 0
                    || *head_dim == 0
                    || *n_top_pool == 0
                    || *n_top_pool > *n_pool
                {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "IndexPoolSelect",
                    });
                }
            }
            // freq_factors (gemma4 proportional RoPE) binds via qk_norm_rope_dyn_ff.
            Op::QkNormRope { .. } => has_rope = true,
            // Standalone llama Rope replays via rope_f16_dyn (rope_f16_dyn_ff with freq_factors),
            // including sliding-window ring KV writes (pc.pos_offset carries cap_rows under
            // USE_PARAMS) — needs the f16-out forward non-NEOX builder shape.
            Op::Rope {
                dst,
                neox,
                backward,
                ..
            } => {
                if !matches!(graph.desc(*dst).dtype, infr_core::DType::F16) {
                    return Some(DecodeRefusal::F32Rope { op: i });
                }
                if *neox || *backward {
                    return Some(DecodeRefusal::NoDynKernel {
                        op: i,
                        kind: "Rope",
                    });
                }
                has_rope = true;
            }
            // MoeFfn is REPLAY-SAFE: router GEMV + GPU-side top-k + id-indexed expert GEMVs are
            // all push-constant/pos-independent, and its scratch is plan-held. QkNorm (gemma4
            // V-norm) and Softcap are pos-independent elementwise — replay-safe as recorded.
            // Conv1dSilu/DeltaNet (qwen35 recurrent state) are replay-safe too: decode (rows==1)
            // takes the sequential kernels, which are pure in-place RMW of the PERSISTENT state
            // bindings (kbufs/vbufs, stable across the decode loop) with no pos push constant —
            // the recorded tape re-reads the live state every replay, and the tape's leading
            // global barrier orders iteration i's state write before i+1's read under replay_n.
            // GatedRmsNorm (qwen35 DeltaNet z-gate) is pos-independent elementwise like QkNorm —
            // same replay-safety argument. ShortConv (LFM) is Conv1dSilu's argument again, and
            // HeadGate (LFM3) is pos-independent elementwise. Penalties replays via `penalties_dyn`
            // (reading `params[0]`) paired with `hist_log` at the end of the tape.
            Op::Ssmax { pos, .. } => match ssmax_pos {
                Some(prev) if prev != *pos => {
                    return Some(DecodeRefusal::MixedSsmaxPos {
                        op: i,
                        pos: *pos,
                        prev,
                    });
                }
                _ => ssmax_pos = Some(*pos),
            },
            Op::AttnTemp { pos, .. } => match attn_temp_pos {
                Some(prev) if prev != *pos => {
                    return Some(DecodeRefusal::MixedAttnTempPos {
                        op: i,
                        pos: *pos,
                        prev,
                    });
                }
                _ => attn_temp_pos = Some(*pos),
            },
            Op::MoeFfn { .. }
            | Op::ActQuant { .. }
            | Op::QkNorm { .. }
            | Op::GatedRmsNorm { .. }
            | Op::Softcap { .. }
            | Op::Silu { .. }
            | Op::ReluSquared { .. }
            | Op::Xielu { .. }
            | Op::Gelu { .. }
            | Op::GeluErf { .. }
            | Op::PleGate { .. }
            | Op::AttnRes { .. }
            | Op::GaussianTopk { .. }
            | Op::MatchMagnitude { .. }
            | Op::AltupPredict { .. }
            | Op::HyperConnectPreGated { .. }
            | Op::HyperConnectPostGated { .. }
            | Op::HyperConnectMixIndep { .. }
            | Op::HyperConnectPostIndep { .. }
            | Op::Penalties { .. }
            | Op::Conv1dSilu { .. }
            | Op::ShortConv { .. }
            | Op::HeadGate { .. }
            | Op::DeltaNet { .. }
            | Op::Kda { .. }
            | Op::Mamba2 { .. } => {}
            _ => {}
        }
    }
    match (has_rope, has_attn) {
        (true, true) => None,
        _ => Some(DecodeRefusal::NotADecode),
    }
}

/// The refusals that need no fusion plan, ahead of every other reason: the graph's opt-out, then
/// the first op that has no `_dyn` kernel at all.
fn unplanned_refusal(graph: &Graph) -> Option<DecodeRefusal> {
    // Producer opt-out (see `Graph::no_decode_replay`): the replay tape's `_dyn` kernels are only
    // reassociation-equivalent to the static recording, and some consumers (DiffusionGemma's
    // entropy-bound denoise, which chaotically amplifies a 1-ULP KV delta on the prefill frontier
    // row into different committed text) need the static path's exact arithmetic every execute.
    if graph.no_decode_replay {
        return Some(DecodeRefusal::GraphOptOut);
    }
    // Ahead of every per-op reason: a missing kernel is what has to be built first, and an op
    // refused for its shape or dtype can stand before it in the graph (latent attention's f32 key
    // rope before `Op::Mla`).
    graph.ops.iter().enumerate().find_map(|(op, o)| {
        let kind = match o {
            // MLA attention (DeepSeek V2/V3) uses its own non-standard kernel, not the split-K
            // record-once replay pipeline.
            Op::Mla { .. } => "Mla",
            _ => return None,
        };
        Some(DecodeRefusal::NoDynKernel { op, kind })
    })
}
