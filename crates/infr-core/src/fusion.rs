//! Shared peephole graph-rewrite fusion pass.
//!
//! The device-agnostic peephole rewrites over the [`Graph`] IR: matching adjacent ops and folding
//! them into one fused kernel dispatch. A backend supplies a [`FusionCfg`] naming which patterns
//! it fuses, with a dtype predicate (`LinearAddCfg::weight_ok`) where its fused-kernel coverage
//! varies. The result is a [`FusionPlan`]: the fused op indices and the absorbed ops the backend
//! skips.
//!
//! Patterns covered:
//!
//! 1. **`Linear(m==1) → Add(residual)`** ([`FusionCfg::linear_add`]) — fold a decode projection's
//!    following residual `Add` into the GEMV epilogue (`dst = gemv + residual`), killing the
//!    standalone `Add` kernel and the round-trip of the un-added projection. The decode
//!    `o_proj`/`down_proj` shape. Vulkan and Metal both do this.
//! 2. **`Rope/QkNormRope → WriteKv`, `QkNorm → WriteKv`, and `Rope → QkNorm → WriteKv`**
//!    ([`FusionCfg::kv_write`]) — redirect a rope/norm producer's row write straight into the KV
//!    cache (f16 or `Q8_0`), absorbing the standalone `WriteKv`; the Llama4 chain absorbs the
//!    unit-weight post-RoPE `QkNorm` too, and a Gemma4 `Copy` into a fused V-norm's input folds into
//!    its read. Skipped where an SWA ring cache's write would cross the ring's wrap boundary.
//! 3. **`MoeFfn → Add(residual)`** ([`FusionCfg::moe_add`]) — fold the routed FFN's residual add
//!    into its accumulate/scatter epilogue (`dst = residual + moe`), eliding the standalone `Add`.
//! 4. **`Add(a, b) → RmsNorm(add_dst)`** ([`FusionCfg::add_rms_norm`]) — the pre-norm residual add
//!    fused into one `add_rmsnorm` kernel (`norm_dst = rmsnorm(a+b)`, residual `add_dst` kept).
//! 5. **`RmsNorm(dst) → ActQuant(in-place on dst)`** ([`FusionCfg::rmsnorm_act_quant`]) — fold the
//!    per-token 8-bit absmax activation rounding into the RMSNorm kernel, eliding the standalone
//!    `ActQuant` (BitNet's per-layer norm + activation-quant pairs).
//! 6. **`MoeSharedExpertAdd → Add(residual)`** ([`FusionCfg::shared_expert_add`]) — fold the
//!    shared-expert combine's following residual add into its epilogue (`dst = residual +
//!    combine`), eliding the standalone `Add` (qwen35moe / llama4).
//! 7. **`Linear(dst) → Softcap(x = dst, dst = dst)`** ([`FusionCfg::softcap`]) — fold an in-place
//!    final-logit softcap (`cap · tanh(y / cap)`) into the matmul epilogue, eliding the standalone
//!    `Softcap` (Vulkan's warp-tile epilogue).
//!
//! ## Live-range bounding (a correctness fix, applied to ALL backends)
//!
//! The live-range bound guards that the fused `dst`'s scratch handle is not consumed
//! by anything other than the absorbing op before it is next rewritten.
//! On the graphs the seam emits a fused Linear `dst` is
//! single-use, so it never un-fuses a real pair — it only prevents an unsafe fold. Keeping it
//! everywhere means the shared pass is correct for any future graph, not just today's.

use crate::graph::{Graph, Op, TensorKind};
use crate::tensor::{DType, TensorId};
use std::collections::{HashMap, HashSet};

/// Per-pattern config for [`FusionCfg::linear_add`].
pub struct LinearAddCfg<'a> {
    /// Fuse only when the `Linear` weight's dtype passes this predicate — the backend's
    /// fused-residual-GEMV kernel coverage (e.g. Vulkan `native_dense_supported || F16`, Metal's
    /// legacy+Q4K/Q6K list).
    pub weight_ok: &'a dyn Fn(DType) -> bool,
    /// `false` disables this pass entirely — the backend's escape hatch, taken off ITS config
    /// (Vulkan `kernels.vulkan.fuse_add` / `INFR_FUSE_ADD`). A backend with no hatch passes `true`.
    pub enabled: bool,
    /// Fuse prefill (`m > 1`) `Linear → Add` pairs as well as decode (`m == 1`). Vulkan
    /// enables it (the multi-row GEMVs and supported tiled prefill GEMMs carry a residual
    /// epilogue, and any route without one keeps the pair unfused); the Metal backend keeps this
    /// `false` (its fused residual kernels are decode-only); the CPU backend sets it `true`.
    pub allow_prefill: bool,
}

/// Per-pattern config for [`FusionCfg::softcap`].
pub struct SoftcapCfg<'a> {
    /// Fuse only when the `Linear` weight's dtype passes this predicate — the backend's
    /// fused-softcap epilogue coverage (Vulkan's `native_gemm_warp` n128 A_GLOBAL builds).
    pub weight_ok: &'a dyn Fn(DType) -> bool,
    /// `false` disables this pass entirely — the backend's escape hatch (Vulkan
    /// `kernels.vulkan.fuse_softcap` / `INFR_FUSE_SOFTCAP`).
    pub enabled: bool,
}

/// Which KV-write fusion patterns a backend implements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvWriteMode {
    /// Fuse only f16 `Rope`/`QkNormRope → WriteKv` (Metal).
    RopeF16,
    /// Fuse f16 and Q8_0 `Rope`/`QkNormRope`, unit-weight V-norm `QkNorm`, and post-RoPE
    /// `Rope → QkNorm → WriteKv` (Vulkan).
    Full,
}

/// The DeepSeek MLA / V3.2 indexer folds. Each flag enables one pattern; all default
/// off, so a backend opts in only where its fused kernels cover it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MlaIndexerFolds {
    /// MLA `emit_kv_row`'s 7 post-`Linear` dispatches collapsed into `mla_kv_norm_rope_write`.
    pub mla_kv: bool,
    /// Indexer key chain `LayerNorm → Rope → WriteKv` collapsed into `indexer_kv_write`.
    pub indexer_kv: bool,
    /// Indexer query `Rope → MulVec` (in-place gain) collapsed into `rope_gain`.
    pub rope_gain: bool,
    /// `LightningIndexer → TopkMask` collapsed into one dispatch writing both outputs.
    pub indexer_mask: bool,
}

/// The MLA key-row fold: `CopyStrided → RmsNorm → CopyStrided × 3 → Rope → CopyStrided → WriteKv`
/// (plus the `CopyStrided` before the `RmsNorm`) collapsed into one `mla_kv_norm_rope_write`
/// dispatch, anchored at the `RmsNorm`. `src` is the preceding `Linear`'s f32 `dst`; `pos` is the
/// cache row of row 0 (ring-modded for an SWA cache).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MlaKvNormRope {
    pub src: TensorId,
    pub weight: TensorId,
    pub positions: TensorId,
    pub freq_factors: Option<TensorId>,
    pub cache: TensorId,
    pub pos: u32,
    pub rows: u32,
    pub key_len: u32,
    pub kv_lora: u32,
    pub qk_rope: u32,
    pub eps: f32,
    pub theta: f32,
}

/// The DeepSeek V3.2 indexer key fold: `LayerNorm → Rope(NEOX, in-place) → WriteKv`, anchored at
/// the `LayerNorm` and writing only the f16 cache (the intermediate f32 `x` need not be updated).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexerKvWrite {
    pub x: TensorId,
    pub weight: TensorId,
    pub bias: TensorId,
    pub positions: TensorId,
    pub freq_factors: Option<TensorId>,
    pub cache: TensorId,
    pub pos: u32,
    pub rows: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub eps: f32,
    pub theta: f32,
}

impl MlaKvNormRope {
    /// The absorbed `WriteKv` op index for the fold anchored at `anchor`.
    pub fn write_op(&self, anchor: usize) -> usize {
        anchor + 5
    }
}

impl IndexerKvWrite {
    /// The absorbed `WriteKv` op index for the fold anchored at `anchor`.
    pub fn write_op(&self, anchor: usize) -> usize {
        anchor + 2
    }
}

/// Which peephole rewrites a backend wants planned, and the per-pattern predicates/hatches.
/// A `None`/`false` field leaves that pattern un-planned (its ops stay split).
pub struct FusionCfg<'a> {
    /// `Linear(m==1) → Add` residual fusion.
    pub linear_add: Option<LinearAddCfg<'a>>,
    /// KV-cache write fusion (`FusionCfg::kv_write`).
    pub kv_write: Option<KvWriteMode>,
    /// `Add(a, b) → RmsNorm(add_dst)` pre-norm residual-add fusion.
    pub add_rms_norm: bool,
    /// `MoeFfn → Add(residual)` routed-FFN residual epilogue fusion.
    pub moe_add: bool,
    /// `MoeSharedExpertAdd → Add(residual)` shared-expert residual epilogue fusion.
    pub shared_expert_add: bool,
    /// `RmsNorm(dst) → ActQuant(in-place on dst)` fusion.
    pub rmsnorm_act_quant: bool,
    /// `Linear(dst) → Softcap(in-place on dst)` epilogue fusion.
    pub softcap: Option<SoftcapCfg<'a>>,
    /// The DeepSeek MLA/indexer folds.
    pub mla_indexer: MlaIndexerFolds,
}

/// Widest head the fused KV-write kernels stage in shared memory (matching the Vulkan
/// `qk_norm_rope` / post-RoPE norm-plus-write builds).
pub const KV_WRITE_MAX_HD: u32 = 512;

/// Widest indexer head `indexer_kv_write.comp`'s shared `ys[]` staging holds; a wider head stays
/// unfused.
pub const INDEXER_KV_WRITE_MAX_HD: u32 = 1024;

/// A KV-cache write fused into a producer op, with the write row already reduced modulo an SWA
/// ring cache's row capacity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvWrite {
    /// `QkNormRope`/`Rope` writes the K row into the cache (absorbing the `WriteKv` at producer+1).
    Rope { cache: TensorId, pos: usize },
    /// `QkNorm` writes the V row into the cache (absorbing the `WriteKv` at producer+1). `copy` is
    /// `Some((copy_idx, src))` when the preceding same-dtype `Op::Copy` into the norm's input is
    /// folded into its read; that Copy is absorbed too.
    Norm {
        cache: TensorId,
        pos: usize,
        copy: Option<(usize, TensorId)>,
    },
    /// `Rope` → in-place f16 `QkNorm` → `WriteKv`: the rope kernel applies the unit-weight post-RoPE
    /// L2 norm and writes the cache, absorbing the `QkNorm` at producer+1 and `WriteKv` at +2.
    RopeL2Norm { cache: TensorId, pos: usize },
}

impl KvWrite {
    /// The cache tensor this fused write targets.
    pub fn cache(self) -> TensorId {
        match self {
            Self::Rope { cache, .. }
            | Self::Norm { cache, .. }
            | Self::RopeL2Norm { cache, .. } => cache,
        }
    }

    /// The write row within the cache.
    pub fn pos(self) -> usize {
        match self {
            Self::Rope { pos, .. } | Self::Norm { pos, .. } | Self::RopeL2Norm { pos, .. } => pos,
        }
    }

    /// The absorbed `WriteKv` op index for the producer at `producer`.
    pub fn write_op(self, producer: usize) -> usize {
        match self {
            Self::RopeL2Norm { .. } => producer + 2,
            Self::Rope { .. } | Self::Norm { .. } => producer + 1,
        }
    }

    /// Whether this is the `Rope → QkNorm → WriteKv` chain.
    pub fn is_l2norm(self) -> bool {
        matches!(self, Self::RopeL2Norm { .. })
    }
}

/// The planned rewrites for one graph. Each map is keyed by the op index of the op that ABSORBS
/// its neighbour; `skip` holds every op index the executor must NOT dispatch (the absorbed ops).
#[derive(Default)]
pub struct FusionPlan {
    /// `Linear` op idx → (residual operand, final `Add` dst). The absorbed `Add` is at `idx + 1`.
    pub linear_add: HashMap<usize, (TensorId, TensorId)>,
    /// `Linear` op indices in [`Self::linear_add`] whose absorbed `Add` had the `Linear`'s `dst`
    /// as operand `a` (`linear_out + residual`); absent means operand `b` (`residual + linear_out`).
    /// Preserving operand order keeps IEEE-754 addition bit-identical even for NaNs.
    pub linear_add_dst_is_a: HashSet<usize>,
    /// Producer op idx → fused KV write. See [`KvWrite`] for which following op(s) are absorbed.
    pub kv_write: HashMap<usize, KvWrite>,
    /// `Add(a, b)` op idx → absorbed `RmsNorm` op idx. The absorbed `RmsNorm` is at `idx + 1`.
    pub add_rms_norm: HashMap<usize, usize>,
    /// `MoeFfn` op idx → (residual operand, final `Add` dst). The absorbed `Add` is at `idx + 1`.
    pub moe_add: HashMap<usize, (TensorId, TensorId)>,
    /// `MoeFfn` op indices in [`Self::moe_add`] whose absorbed `Add` had the `MoeFfn`'s `dst` as
    /// operand `a` (`moe_out + residual`); absent means operand `b` (`residual + moe_out`).
    pub moe_add_dst_is_a: HashSet<usize>,
    /// `MoeSharedExpertAdd` op idx → (residual operand, final `Add` dst). The absorbed `Add` is
    /// at `idx + 1`.
    pub shared_expert_add: HashMap<usize, (TensorId, TensorId)>,
    /// `MoeSharedExpertAdd` op indices in [`Self::shared_expert_add`] whose absorbed `Add` had
    /// the op's `dst` as operand `a`; absent means operand `b`.
    pub shared_expert_add_dst_is_a: HashSet<usize>,
    /// `RmsNorm` op idx → absorbed `ActQuant` op idx. The absorbed `ActQuant` is at `idx + 1`.
    pub rmsnorm_act_quant: HashMap<usize, usize>,
    /// `Linear` op idx → (softcap dst, cap) of the absorbed in-place `Op::Softcap` at `idx + 1`.
    pub softcap: HashMap<usize, (TensorId, f32)>,
    /// Op indices the executor elides (absorbed `Add`s, `WriteKv`s, `RmsNorm`s and `ActQuant`s).
    /// `RmsNorm` op idx → fused MLA key-row write (absorbs the preceding `CopyStrided` and the
    /// five following copies/Rope/WriteKv).
    pub mla_kv: HashMap<usize, MlaKvNormRope>,
    /// `LayerNorm` op idx → fused indexer key write (absorbs the following `Rope` and `WriteKv`).
    pub indexer_kv: HashMap<usize, IndexerKvWrite>,
    /// `Rope` op idx → absorbed `MulVec` op idx (`Rope → MulVec`, in-place gain).
    pub rope_gain: HashMap<usize, usize>,
    /// `LightningIndexer` op idx → absorbed `TopkMask` op idx (one dispatch writes both outputs).
    pub indexer_mask: HashMap<usize, usize>,
    pub skip: HashSet<usize>,
}

/// Plan the peephole fusions `cfg` enables over `graph`. Pure host logic over the IR — no device
/// types, and (since the config campaign) no environment: each pattern's escape hatch arrives
/// as the `enabled` flag its backend read off its own `Config`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn plan_fusions(graph: &Graph, cfg: &FusionCfg) -> FusionPlan {
    let mut plan = FusionPlan::default();
    let liveness = LivenessIndex::new(graph);
    if let Some(mode) = cfg.kv_write {
        plan_kv_write(graph, &liveness, mode, &mut plan);
    }
    if let Some(c) = cfg.linear_add.as_ref().filter(|c| c.enabled) {
        plan_linear_add(graph, &liveness, c, &mut plan);
    }
    if cfg.moe_add {
        plan_moe_add(graph, &liveness, &mut plan);
    }
    if cfg.shared_expert_add {
        plan_shared_expert_add(graph, &liveness, &mut plan);
    }
    if cfg.add_rms_norm {
        plan_add_rms_norm(graph, &mut plan);
    }
    if cfg.rmsnorm_act_quant {
        plan_rmsnorm_act_quant(graph, &mut plan);
    }
    if let Some(c) = cfg.softcap.as_ref().filter(|c| c.enabled) {
        plan_softcap(graph, c, &mut plan);
    }
    if cfg.mla_indexer.mla_kv {
        plan_mla_kv_norm_rope(graph, &liveness, &mut plan);
    }
    if cfg.mla_indexer.indexer_kv {
        plan_indexer_kv_write(graph, &liveness, &mut plan);
    }
    if cfg.mla_indexer.rope_gain {
        plan_rope_gain(graph, &mut plan);
    }
    if cfg.mla_indexer.indexer_mask {
        plan_indexer_mask(graph, &mut plan);
    }
    plan
}

/// `Linear(m >= 1, Internal dst, covered weight) → Add(residual)`: fold the following residual
/// `Add` into the matmul epilogue (`m == 1` only unless `cfg.allow_prefill`). Only the IMMEDIATELY
/// following op fuses (the seam emits the pair adjacent for non-gemma models; gemma's sandwich
/// norm sits between and correctly blocks it).
fn plan_linear_add(
    graph: &Graph,
    liveness: &LivenessIndex,
    cfg: &LinearAddCfg,
    plan: &mut FusionPlan,
) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::Linear {
            x,
            dst,
            m,
            weight,
            out_f,
            ..
        } = op
        else {
            continue;
        };
        if *m == 0 || (*m != 1 && !cfg.allow_prefill) {
            continue;
        }
        if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) {
            continue;
        }
        if !(cfg.weight_ok)(graph.desc(*weight).dtype) {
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
        if (*m as usize).checked_mul(*out_f as usize) != Some(*n as usize) {
            continue;
        }
        let (residual, dst_is_a) = if b == dst && a != dst {
            (*a, false)
        } else if a == dst && b != dst {
            (*b, true)
        } else {
            continue;
        };
        // The fused dispatch writes `add_dst` while it still reads `x`.
        if add_dst == x {
            continue;
        }
        // Live-range bound (see module docs): the Linear's `dst` must be consumed ONLY by this Add
        // before it is next rewritten — eliding the standalone write is unsafe if anything else
        // reads the un-added projection (the `dst` scratch may be recycled by a later layer).
        if !liveness.dst_only_read_by_next(i + 2, *dst) {
            continue;
        }
        plan.linear_add.insert(i, (residual, *add_dst));
        if dst_is_a {
            plan.linear_add_dst_is_a.insert(i);
        }
        plan.skip.insert(i + 1);
    }
}

/// `MoeFfn(Internal dst) → Add(residual)`: fold the residual add into the routed FFN's
/// accumulate/scatter epilogue (`dst = residual + moe`). The FFN's `dst` must be consumed only by
/// this `Add` before its next rewrite, since the fused epilogue writes the final dst directly.
fn plan_moe_add(graph: &Graph, liveness: &LivenessIndex, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::MoeFfn { dst, .. } = op else {
            continue;
        };
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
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
        if *n == 0 || *n as usize != graph.desc(*dst).numel() {
            continue;
        }
        let Some((residual, dst_is_a)) = match_add_operands(*a, *b, *dst) else {
            continue;
        };
        if graph.desc(*dst).dtype != DType::F32
            || graph.desc(residual).dtype != DType::F32
            || graph.desc(*add_dst).dtype != DType::F32
        {
            continue;
        }
        if !liveness.dst_only_read_by_next(i + 2, *dst) {
            continue;
        }
        plan.moe_add.insert(i, (residual, *add_dst));
        if dst_is_a {
            plan.moe_add_dst_is_a.insert(i);
        }
        plan.skip.insert(i + 1);
    }
}

/// `MoeSharedExpertAdd(Internal dst) → Add(residual)`: fold the residual add into the
/// shared-expert combine's epilogue (`dst = residual + combine`). The combine's `dst` must be
/// consumed only by this `Add` before its next rewrite, since the fused kernel writes the final
/// dst directly.
fn plan_shared_expert_add(graph: &Graph, liveness: &LivenessIndex, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows,
            n: moe_n,
        } = op
        else {
            continue;
        };
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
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
        if *n == 0 || *n as usize != graph.desc(*dst).numel() {
            continue;
        }
        let Some((residual, dst_is_a)) = match_add_operands(*a, *b, *dst) else {
            continue;
        };
        // The fused kernel reads `gate` while writing `add_dst`, and indexes `rows * moe_n`
        // elements; refuse a gate aliasing the output and a shape mismatch with the Add.
        if *gate == Some(*add_dst)
            || (*rows as usize).checked_mul(*moe_n as usize) != Some(*n as usize)
        {
            continue;
        }
        if graph.desc(*moe).dtype != DType::F32
            || graph.desc(*shexp).dtype != DType::F32
            || graph.desc(*dst).dtype != DType::F32
            || graph.desc(*add_dst).dtype != DType::F32
            || graph.desc(residual).dtype != DType::F32
            || gate.is_some_and(|g| graph.desc(g).dtype != DType::F32)
        {
            continue;
        }
        if !liveness.dst_only_read_by_next(i + 2, *dst) {
            continue;
        }
        plan.shared_expert_add.insert(i, (residual, *add_dst));
        if dst_is_a {
            plan.shared_expert_add_dst_is_a.insert(i);
        }
        plan.skip.insert(i + 1);
    }
}

/// `Add(a, b -> add_dst) → RmsNorm(x = add_dst, w -> norm_dst)`: fuse the pre-norm residual add
/// into one `add_rmsnorm` kernel that writes both the residual `add_dst` and the normalized
/// `norm_dst`. The aliasing rules mirror the CPU fusion: the norm must read the add's dst, and
/// the norm's dst must differ from the add's dst and both add operands; both operands, the
/// weight and both outputs are f32.
fn plan_add_rms_norm(graph: &Graph, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        } = op
        else {
            continue;
        };
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Some(Op::RmsNorm {
            x,
            weight,
            dst: norm_dst,
            rows,
            dim,
            ..
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *x != *add_dst || *add_dst == *norm_dst || *norm_dst == *a || *norm_dst == *b {
            continue;
        }
        if *n == 0 || (*rows as usize).checked_mul(*dim as usize) != Some(*n as usize) {
            continue;
        }
        if graph.desc(*a).dtype != DType::F32
            || graph.desc(*b).dtype != DType::F32
            || graph.desc(*weight).dtype != DType::F32
            || graph.desc(*add_dst).dtype != DType::F32
            || graph.desc(*norm_dst).dtype != DType::F32
        {
            continue;
        }
        plan.add_rms_norm.insert(i, i + 1);
        plan.skip.insert(i + 1);
    }
}

/// `RmsNorm(x, w -> dst) → ActQuant(x = dst, dst = dst)`: fold the per-token 8-bit absmax
/// activation rounding into the RMSNorm kernel, writing the quantized row in place. Only the
/// IMMEDIATELY following in-place `ActQuant` with the same shape on an `Internal` f32 scratch
/// fuses; `x` may alias `dst` (the in-place sub-norm shape).
fn plan_rmsnorm_act_quant(graph: &Graph, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::RmsNorm {
            x,
            weight,
            dst,
            rows,
            dim,
            ..
        } = op
        else {
            continue;
        };
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Some(Op::ActQuant {
            x: aq_x,
            dst: aq_dst,
            rows: aq_rows,
            dim: aq_dim,
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *aq_x != *dst
            || *aq_dst != *aq_x
            || *aq_rows != *rows
            || *aq_dim != *dim
            || *rows == 0
            || *dim == 0
        {
            continue;
        }
        if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) {
            continue;
        }
        if graph.desc(*x).dtype != DType::F32
            || graph.desc(*weight).dtype != DType::F32
            || graph.desc(*dst).dtype != DType::F32
        {
            continue;
        }
        plan.rmsnorm_act_quant.insert(i, i + 1);
        plan.skip.insert(i + 1);
    }
}

/// `Linear(dst) → Softcap(x = dst, dst = dst)`: fold an in-place final-logit softcap
/// (`y = cap · tanh(y / cap)`) into the matmul epilogue. Only the IMMEDIATELY following softcap
/// fuses, and it must read and write the Linear's own `dst` (in place): the fused dispatch then
/// writes the same tensor at the same point of the graph, so no consumer can observe an
/// un-softcapped value. The Linear's `dst` may be an `Internal` scratch or a graph `Output`.
fn plan_softcap(graph: &Graph, cfg: &SoftcapCfg, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Op::Linear {
            dst,
            weight,
            m,
            out_f,
            ..
        } = op
        else {
            continue;
        };
        let Some(Op::Softcap {
            x,
            dst: sc_dst,
            cap,
            n,
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        if *x != *dst || *sc_dst != *dst {
            continue;
        }
        if *m == 0 || (*m as usize).checked_mul(*out_f as usize) != Some(*n as usize) {
            continue;
        }
        if graph.desc(*dst).dtype != DType::F32 {
            continue;
        }
        if !(cfg.weight_ok)(graph.desc(*weight).dtype) {
            continue;
        }
        plan.softcap.insert(i, (*sc_dst, *cap));
        plan.skip.insert(i + 1);
    }
}

/// Which operand of an `Add(a, b -> add_dst)` is the matching producer output `dst`:
/// `(residual, dst_is_a)`. Requires exactly one operand to be `dst`.
fn match_add_operands(a: TensorId, b: TensorId, dst: TensorId) -> Option<(TensorId, bool)> {
    if b == dst && a != dst {
        Some((a, false))
    } else if a == dst && b != dst {
        Some((b, true))
    } else {
        None
    }
}

/// `Rope`/`QkNormRope → WriteKv`, `QkNorm → WriteKv` (optionally folding a preceding `Copy`),
/// and `Rope → QkNorm → WriteKv`: redirect the producer's cache write straight into the KV cache
/// (f16 or `Q8_0`), absorbing the standalone `WriteKv` (and the chain's `QkNorm` / the folded
/// `Copy`). A Q8_0 cache additionally requires a row width and head dim that are whole 32-element
/// Q8 blocks, and the head dim must fit the fused kernels' shared staging.
fn plan_kv_write(
    graph: &Graph,
    liveness: &LivenessIndex,
    mode: KvWriteMode,
    plan: &mut FusionPlan,
) {
    let q8_block = crate::decode_spec::block_layout(DType::Q8_0).0 as u32;
    let full = matches!(mode, KvWriteMode::Full);
    for i in 0..graph.ops.len() {
        // No skip check: this pass runs first, on an empty plan, and the one absorbed op it
        // can meet is the F16 `QkNorm` of a rope chain, which `plan_norm_write` refuses.
        match &graph.ops[i] {
            Op::QkNormRope {
                dst: kxx,
                rows,
                n_head,
                head_dim,
                x_stride,
                x_off,
                x_head_stride,
                ..
            } => {
                if !full && (*x_stride != 0 || *x_off != 0 || *x_head_stride != 0) {
                    continue;
                }
                plan_rope_write(
                    graph, liveness, plan, i, *kxx, *rows, *n_head, *head_dim, q8_block, full,
                );
            }
            Op::Rope {
                dst: kxx,
                rows,
                n_head,
                head_dim,
                neox,
                backward,
                x_stride,
                x_off,
                bias,
                ..
            } => {
                if !full && (*x_stride != 0 || *x_off != 0 || bias.is_some()) {
                    continue;
                }
                if full
                    && bias.is_none()
                    && *x_off == 0
                    && plan_rope_l2norm(
                        graph, liveness, plan, i, *kxx, *rows, *n_head, *head_dim, *neox,
                        *backward, *x_stride, q8_block,
                    )
                {
                    continue;
                }
                if !*neox && !*backward {
                    plan_rope_write(
                        graph, liveness, plan, i, *kxx, *rows, *n_head, *head_dim, q8_block, full,
                    );
                }
            }
            Op::QkNorm {
                x,
                weight,
                dst,
                rows,
                n_head,
                head_dim,
                x_stride,
                ..
            } if full => plan_norm_write(
                graph, liveness, plan, i, *x, *weight, *dst, *rows, *n_head, *head_dim, *x_stride,
                q8_block,
            ),
            _ => {}
        }
    }
}

/// The ring row `pos % cap_rows` when `rows` contiguous rows fit before the ring wraps, `None`
/// when the write would cross the wrap (or the cache/row geometry is degenerate). A full-context
/// cache never wraps (`pos < cap_rows`), so the result is `pos`.
fn kv_ring_row(
    graph: &Graph,
    cache: TensorId,
    pos: u32,
    rows: u32,
    row_stride: u32,
) -> Option<usize> {
    let rs = row_stride as usize;
    if rs == 0 || rows == 0 {
        return None;
    }
    let cap = graph.desc(cache).numel();
    if cap < rs || !cap.is_multiple_of(rs) {
        return None;
    }
    let cap_rows = cap / rs;
    let pos_r = pos as usize % cap_rows;
    (pos_r + rows as usize <= cap_rows).then_some(pos_r)
}

/// A Q8_0 cache write needs a row width and head dim that are whole 32-element Q8 blocks, and a
/// head dim within the fused kernels' shared staging bound.
fn q8_write_ok(row_stride: u32, head_dim: u32, q8_block: u32) -> bool {
    row_stride.is_multiple_of(q8_block)
        && head_dim.is_multiple_of(q8_block)
        && head_dim <= KV_WRITE_MAX_HD
}

/// `QkNormRope`/`Rope(Internal f16 dst) → WriteKv(cache)`. The producer must write a f16 scratch
/// row that only the absorbed `WriteKv` reads (`dst_only_read_by_next`).
#[expect(
    clippy::too_many_arguments,
    reason = "the producer's shape and the block size"
)]
fn plan_rope_write(
    graph: &Graph,
    liveness: &LivenessIndex,
    plan: &mut FusionPlan,
    i: usize,
    kxx: TensorId,
    rows: u32,
    n_head: u32,
    head_dim: u32,
    q8_block: u32,
    allow_q8: bool,
) {
    if !matches!(graph.tensors[kxx.0 as usize].kind, TensorKind::Internal) {
        return;
    }
    if graph.desc(kxx).dtype != DType::F16 {
        return;
    }
    let Some(Op::WriteKv {
        src,
        cache,
        pos,
        rows: wrows,
        row_stride,
        src_off: 0,
        src_stride: 0,
        bias: None,
    }) = graph.ops.get(i + 1)
    else {
        return;
    };
    if *src != kxx || *wrows != rows {
        return;
    }
    if (*row_stride as usize) != (n_head as usize) * (head_dim as usize) {
        return;
    }
    let cache_dt = graph.desc(*cache).dtype;
    let q8 = cache_dt == DType::Q8_0;
    if !matches!(cache_dt, DType::F16 | DType::Q8_0) {
        return;
    }
    if q8 && (!allow_q8 || !q8_write_ok(*row_stride, head_dim, q8_block)) {
        return;
    }
    let Some(pos_r) = kv_ring_row(graph, *cache, *pos, *wrows, *row_stride) else {
        return;
    };
    if !liveness.dst_only_read_by_next(i + 2, kxx) {
        return;
    }
    plan.kv_write.insert(
        i,
        KvWrite::Rope {
            cache: *cache,
            pos: pos_r,
        },
    );
    plan.skip.insert(i + 1);
}

/// `Rope(Internal f16 dst) → QkNorm(in-place, weighted f16) → WriteKv(cache)`: one fused rope +
/// post-RoPE L2-norm + cache write. Returns whether the chain was planned.
#[expect(
    clippy::too_many_arguments,
    reason = "the rope's shape and the Q8 block size"
)]
fn plan_rope_l2norm(
    graph: &Graph,
    liveness: &LivenessIndex,
    plan: &mut FusionPlan,
    i: usize,
    kxx: TensorId,
    rows: u32,
    n_head: u32,
    head_dim: u32,
    neox: bool,
    backward: bool,
    x_stride: u32,
    q8_block: u32,
) -> bool {
    if neox || backward || x_stride != 0 || head_dim > KV_WRITE_MAX_HD {
        return false;
    }
    if !matches!(graph.tensors[kxx.0 as usize].kind, TensorKind::Internal) {
        return false;
    }
    if graph.desc(kxx).dtype != DType::F16 {
        return false;
    }
    let Some(Op::QkNorm {
        x,
        weight: Some(weight),
        dst,
        rows: qrows,
        n_head: qn_head,
        head_dim: qhead_dim,
        x_stride: qx_stride,
        ..
    }) = graph.ops.get(i + 1)
    else {
        return false;
    };
    if *x != kxx
        || *dst != kxx
        || *qrows != rows
        || *qn_head != n_head
        || *qhead_dim != head_dim
        || *qx_stride != 0
        || graph.desc(*weight).dtype != DType::F32
    {
        return false;
    }
    let Some(Op::WriteKv {
        src,
        cache,
        pos,
        rows: wrows,
        row_stride,
        src_off: 0,
        src_stride: 0,
        bias: None,
    }) = graph.ops.get(i + 2)
    else {
        return false;
    };
    if *src != kxx
        || *wrows != rows
        || (*row_stride as usize) != (n_head as usize) * (head_dim as usize)
    {
        return false;
    }
    let cache_dt = graph.desc(*cache).dtype;
    if !matches!(cache_dt, DType::F16 | DType::Q8_0) {
        return false;
    }
    if cache_dt == DType::Q8_0 && !q8_write_ok(*row_stride, head_dim, q8_block) {
        return false;
    }
    let Some(pos_r) = kv_ring_row(graph, *cache, *pos, *wrows, *row_stride) else {
        return false;
    };
    if !liveness.dst_only_read_by_next(i + 3, kxx) {
        return false;
    }
    plan.kv_write.insert(
        i,
        KvWrite::RopeL2Norm {
            cache: *cache,
            pos: pos_r,
        },
    );
    plan.skip.insert(i + 1);
    plan.skip.insert(i + 2);
    true
}

/// `QkNorm → WriteKv(cache)`: the norm writes the row into the cache directly. When the norm
/// reads a same-dtype `Copy` output that only it consumes, the `Copy` folds into its read too.
#[expect(
    clippy::too_many_arguments,
    reason = "the norm's shape and the Q8 block size"
)]
fn plan_norm_write(
    graph: &Graph,
    liveness: &LivenessIndex,
    plan: &mut FusionPlan,
    i: usize,
    x: TensorId,
    weight: Option<TensorId>,
    dst: TensorId,
    rows: u32,
    n_head: u32,
    head_dim: u32,
    x_stride: u32,
    q8_block: u32,
) {
    if x_stride != 0 {
        return;
    }
    let Some(weight) = weight else {
        // The fused norm/write kernel multiplies by `w`; a weightless (`None`) norm has no kernel.
        return;
    };
    if graph.desc(weight).dtype != DType::F32
        || graph.desc(x).dtype != DType::F32
        || graph.desc(dst).dtype != DType::F32
    {
        return;
    }
    if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal) {
        return;
    }
    let Some(Op::WriteKv {
        src,
        cache,
        pos,
        rows: wrows,
        row_stride,
        src_off: 0,
        src_stride: 0,
        bias: None,
    }) = graph.ops.get(i + 1)
    else {
        return;
    };
    if *src != dst || *wrows != rows {
        return;
    }
    let row = (n_head as usize) * (head_dim as usize);
    if (*row_stride as usize) != row {
        return;
    }
    let cache_dt = graph.desc(*cache).dtype;
    if !matches!(cache_dt, DType::F16 | DType::Q8_0) {
        return;
    }
    if cache_dt == DType::Q8_0 && !q8_write_ok(*row_stride, head_dim, q8_block) {
        return;
    }
    let Some(pos_r) = kv_ring_row(graph, *cache, *pos, *wrows, *row_stride) else {
        return;
    };
    if !liveness.dst_only_read_by_next(i + 2, dst) {
        return;
    }
    // A preceding same-dtype Copy into this norm's input may fold when the norm is its only
    // reader and nothing reads the Copy output after the absorbed write.
    let mut copy = None;
    if i > 0
        && !plan.skip.contains(&(i - 1))
        && let Some(Op::Copy {
            src: csrc,
            src_off: 0,
            dst: cdst,
            dst_off: 0,
            n,
        }) = graph.ops.get(i - 1)
        && *cdst == x
        && matches!(graph.tensors[x.0 as usize].kind, TensorKind::Internal)
        && graph.desc(*csrc).dtype == DType::F32
        && graph.desc(*cdst).dtype == DType::F32
        && *n as usize == (rows as usize) * row
        && liveness.dst_only_read_by_next(i + 2, x)
    {
        copy = Some((i - 1, *csrc));
    }
    plan.kv_write.insert(
        i,
        KvWrite::Norm {
            cache: *cache,
            pos: pos_r,
            copy,
        },
    );
    if let Some((ci, _)) = copy {
        plan.skip.insert(ci);
    }
    plan.skip.insert(i + 1);
}

/// `Linear(f32 dst) → CopyStrided → RmsNorm(kv_cmpr) → CopyStrided → CopyStrided → Rope →
/// CopyStrided → WriteKv`: collapse the seven post-`Linear` dispatches into one fused
/// `mla_kv_norm_rope_write` at the `RmsNorm` (which raises the `Linear`'s output row directly).
fn plan_mla_kv_norm_rope(graph: &Graph, liveness: &LivenessIndex, plan: &mut FusionPlan) {
    let len = graph.ops.len();
    for a in 2..len {
        if a + 5 >= len {
            break;
        }
        let Op::RmsNorm {
            x: kv_cmpr,
            weight,
            dst: rms_dst,
            rows,
            dim: kv_lora,
            eps,
        } = &graph.ops[a]
        else {
            continue;
        };
        if (a - 1..=a + 5).any(|j| plan.skip.contains(&j)) {
            continue;
        }
        if kv_cmpr != rms_dst || *kv_lora == 0 || *rows == 0 {
            continue;
        }
        let Op::Linear {
            dst: linear_out,
            out_f: key_len,
            ..
        } = &graph.ops[a - 2]
        else {
            continue;
        };
        let Op::CopyStrided {
            src: c0s,
            src_off: 0,
            src_stride: c0ss,
            dst: c0d,
            dst_off: 0,
            dst_stride: c0ds,
            rows: c0r,
            n: c0n,
        } = &graph.ops[a - 1]
        else {
            continue;
        };
        if c0s != linear_out
            || c0d != kv_cmpr
            || c0ss != key_len
            || c0ds != kv_lora
            || c0r != rows
            || c0n != kv_lora
        {
            continue;
        }
        let Op::CopyStrided {
            src: c1s,
            src_off: 0,
            src_stride: c1ss,
            dst: c1d,
            dst_off: 0,
            dst_stride: c1ds,
            rows: c1r,
            n: c1n,
        } = &graph.ops[a + 1]
        else {
            continue;
        };
        if c1s != kv_cmpr
            || c1d != linear_out
            || c1ss != kv_lora
            || c1ds != key_len
            || c1r != rows
            || c1n != kv_lora
        {
            continue;
        }
        let Op::CopyStrided {
            src: c2s,
            src_off: c2so,
            src_stride: c2ss,
            dst: kv_rope,
            dst_off: 0,
            dst_stride: c2ds,
            rows: c2r,
            n: c2n,
        } = &graph.ops[a + 2]
        else {
            continue;
        };
        if c2s != linear_out || c2so != kv_lora || c2ss != key_len || c2r != rows {
            continue;
        }
        if kv_rope == linear_out || kv_rope == kv_cmpr || kv_cmpr == linear_out {
            continue;
        }
        let Op::Rope {
            x: r_x,
            positions,
            dst: r_dst,
            rows: r_rows,
            n_head: r_nh,
            head_dim: r_hd,
            rope_dim: r_rd,
            theta,
            freq_factors,
            x_stride: r_stride,
            x_off: r_off,
            neox: r_neox,
            backward: r_back,
            bias: r_bias,
        } = &graph.ops[a + 3]
        else {
            continue;
        };
        if r_x != kv_rope
            || r_dst != kv_rope
            || r_rows != rows
            || *r_nh != 1
            || r_hd != r_rd
            || *r_stride != 0
            || *r_off != 0
            || r_bias.is_some()
            || *r_neox
            || *r_back
        {
            continue;
        }
        let qk_rope = *r_rd;
        if qk_rope == 0
            || !qk_rope.is_multiple_of(2)
            || *key_len != *kv_lora + qk_rope
            || *c2ds != qk_rope
            || *c2n != qk_rope
        {
            continue;
        }
        let Op::CopyStrided {
            src: c4s,
            src_off: 0,
            src_stride: c4ss,
            dst: c4d,
            dst_off: c4do,
            dst_stride: c4ds,
            rows: c4r,
            n: c4n,
        } = &graph.ops[a + 4]
        else {
            continue;
        };
        if c4s != kv_rope
            || c4ss != &qk_rope
            || c4d != linear_out
            || *c4do != *kv_lora
            || c4ds != key_len
            || c4r != rows
            || *c4n != qk_rope
        {
            continue;
        }
        let Op::WriteKv {
            src: w_src,
            cache,
            rows: w_rows,
            row_stride: w_stride,
            pos: w_pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        } = &graph.ops[a + 5]
        else {
            continue;
        };
        if w_src != linear_out || w_rows != rows || w_stride != key_len {
            continue;
        }
        if !matches!(
            graph.tensors[linear_out.0 as usize].kind,
            TensorKind::Internal
        ) || !matches!(graph.tensors[kv_cmpr.0 as usize].kind, TensorKind::Internal)
            || !matches!(graph.tensors[kv_rope.0 as usize].kind, TensorKind::Internal)
        {
            continue;
        }
        if graph.desc(*linear_out).dtype != DType::F32
            || graph.desc(*kv_cmpr).dtype != DType::F32
            || graph.desc(*kv_rope).dtype != DType::F32
            || graph.desc(*weight).dtype != DType::F32
            || graph.desc(*positions).dtype != DType::I32
            || graph.desc(*cache).dtype != DType::F16
            || freq_factors.is_some_and(|f| graph.desc(f).dtype != DType::F32)
        {
            continue;
        }
        let Some(pos) = kv_ring_row(graph, *cache, *w_pos, *w_rows, *w_stride) else {
            continue;
        };
        if !liveness.dst_only_read_by_next(a + 6, *linear_out)
            || !liveness.dst_only_read_by_next(a + 6, *kv_cmpr)
            || !liveness.dst_only_read_by_next(a + 6, *kv_rope)
        {
            continue;
        }
        plan.mla_kv.insert(
            a,
            MlaKvNormRope {
                src: *linear_out,
                weight: *weight,
                positions: *positions,
                freq_factors: *freq_factors,
                cache: *cache,
                pos: pos as u32,
                rows: *rows,
                key_len: *key_len,
                kv_lora: *kv_lora,
                qk_rope,
                eps: *eps,
                theta: *theta,
            },
        );
        for j in [a - 1, a + 1, a + 2, a + 3, a + 4, a + 5] {
            plan.skip.insert(j);
        }
    }
}

/// `LayerNorm(in-place f32) → Rope(NEOX, in-place, first `rope_dim` of each head) → WriteKv`:
/// collapse into one `indexer_kv_write` at the `LayerNorm`. The write needs no `x` update (the
/// liveness check proves nothing reads the intermediate before its next write).
fn plan_indexer_kv_write(graph: &Graph, liveness: &LivenessIndex, plan: &mut FusionPlan) {
    let len = graph.ops.len();
    for a in 0..len {
        if a + 2 >= len {
            break;
        }
        let Op::LayerNorm {
            x,
            weight,
            bias,
            dst,
            rows,
            dim,
            eps,
        } = &graph.ops[a]
        else {
            continue;
        };
        if (a..=a + 2).any(|j| plan.skip.contains(&j)) {
            continue;
        }
        if x != dst || *dim == 0 || *rows == 0 || *dim > INDEXER_KV_WRITE_MAX_HD {
            continue;
        }
        let Op::Rope {
            x: r_x,
            positions,
            dst: r_dst,
            rows: r_rows,
            n_head: r_nh,
            head_dim: r_hd,
            rope_dim,
            theta,
            freq_factors,
            x_stride: r_stride,
            x_off: r_off,
            neox: r_neox,
            backward: r_back,
            bias: r_bias,
        } = &graph.ops[a + 1]
        else {
            continue;
        };
        if r_x != x
            || r_dst != x
            || r_rows != rows
            || *r_nh != 1
            || r_hd != dim
            || *rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > dim
            || *r_stride != 0
            || *r_off != 0
            || !*r_neox
            || *r_back
            || r_bias.is_some()
        {
            continue;
        }
        let Op::WriteKv {
            src: w_src,
            cache,
            rows: w_rows,
            row_stride: w_stride,
            pos: w_pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        } = &graph.ops[a + 2]
        else {
            continue;
        };
        if w_src != x || w_rows != rows || w_stride != dim {
            continue;
        }
        if !matches!(graph.tensors[x.0 as usize].kind, TensorKind::Internal)
            || graph.desc(*x).dtype != DType::F32
            || graph.desc(*weight).dtype != DType::F32
            || graph.desc(*bias).dtype != DType::F32
            || graph.desc(*positions).dtype != DType::I32
            || graph.desc(*cache).dtype != DType::F16
            || freq_factors.is_some_and(|f| graph.desc(f).dtype != DType::F32)
        {
            continue;
        }
        let Some(pos) = kv_ring_row(graph, *cache, *w_pos, *w_rows, *w_stride) else {
            continue;
        };
        if !liveness.dst_only_read_by_next(a + 3, *x) {
            continue;
        }
        plan.indexer_kv.insert(
            a,
            IndexerKvWrite {
                x: *x,
                weight: *weight,
                bias: *bias,
                positions: *positions,
                freq_factors: *freq_factors,
                cache: *cache,
                pos: pos as u32,
                rows: *rows,
                head_dim: *dim,
                rope_dim: *rope_dim,
                eps: *eps,
                theta: *theta,
            },
        );
        plan.skip.insert(a + 1);
        plan.skip.insert(a + 2);
    }
}

/// In-place NEOX f32 `Rope → MulVec` (same tensor, `rows*n_head == MulVec.rows`, `head_dim ==
/// MulVec.n`): fold the gain multiply into the rope dispatch (`rope_gain`).
fn plan_rope_gain(graph: &Graph, plan: &mut FusionPlan) {
    let len = graph.ops.len();
    for a in 0..len {
        if a + 1 >= len {
            break;
        }
        let Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            freq_factors,
            x_stride,
            x_off,
            neox,
            backward,
            bias,
            ..
        } = &graph.ops[a]
        else {
            continue;
        };
        if plan.skip.contains(&a) || plan.skip.contains(&(a + 1)) {
            continue;
        }
        if x != dst || !*neox || *backward || *x_stride != 0 || *x_off != 0 || bias.is_some() {
            continue;
        }
        if *rows == 0
            || *n_head == 0
            || *head_dim == 0
            || *rope_dim == 0
            || !rope_dim.is_multiple_of(2)
            || rope_dim > head_dim
        {
            continue;
        }
        let Op::MulVec {
            x: mx,
            vec,
            dst: mdst,
            rows: mrows,
            n: mn,
        } = &graph.ops[a + 1]
        else {
            continue;
        };
        if mx != dst
            || mdst != dst
            || vec == dst
            || *mn != *head_dim
            || rows.checked_mul(*n_head) != Some(*mrows)
        {
            continue;
        }
        if !matches!(graph.tensors[dst.0 as usize].kind, TensorKind::Internal)
            || graph.desc(*x).dtype != DType::F32
            || graph.desc(*positions).dtype != DType::I32
            || graph.desc(*vec).dtype != DType::F32
            || freq_factors.is_some_and(|f| graph.desc(f).dtype != DType::F32)
        {
            continue;
        }
        plan.rope_gain.insert(a, a + 1);
        plan.skip.insert(a + 1);
    }
}

/// Adjacent `LightningIndexer → TopkMask` with matching shapes: one fused dispatch writes the
/// indexer's `dst` indices and the mask, absorbing the `TopkMask`.
fn plan_indexer_mask(graph: &Graph, plan: &mut FusionPlan) {
    let len = graph.ops.len();
    for a in 0..len {
        if a + 1 >= len {
            break;
        }
        let Op::LightningIndexer {
            q,
            k_cache,
            weights,
            dst: idx_dst,
            rows,
            kv_len,
            top_k,
            ..
        } = &graph.ops[a]
        else {
            continue;
        };
        if plan.skip.contains(&a) || plan.skip.contains(&(a + 1)) {
            continue;
        }
        let Op::TopkMask {
            idx,
            dst: mask_dst,
            rows: mrows,
            kv_len: mkv,
            top_k: mtop,
            block_ratio: mratio,
            pos: _,
            select_tail: mselect_tail,
        } = &graph.ops[a + 1]
        else {
            continue;
        };
        if idx != idx_dst
            || mrows != rows
            || mtop != top_k
            || mask_dst == idx_dst
            || mask_dst == q
            || mask_dst == k_cache
            || mask_dst == weights
            || *kv_len == 0
            || *mkv == 0
            || *top_k == 0
            || *top_k > *kv_len
            || *mratio == 0
        {
            continue;
        }
        if *mratio == 1 {
            if *mselect_tail || mkv != kv_len {
                continue;
            }
        } else {
            let n_blocks = *mkv / *mratio;
            if n_blocks == 0 || *top_k > n_blocks || *kv_len > n_blocks {
                continue;
            }
        }
        if graph.desc(*idx_dst).dtype != DType::I32 || graph.desc(*mask_dst).dtype != DType::F32 {
            continue;
        }
        plan.indexer_mask.insert(a, a + 1);
        plan.skip.insert(a + 1);
    }
}

/// Per-tensor read/write op index, built in one pass over the graph (`Op::visit_io` visited once
/// per op instead of per live-range query). Answers [`Self::dst_only_read_by_next`] without touching
/// the ops again.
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
            let op_idx = idx as u32;
            op.visit_io(
                |t| read_events.push((t.0, op_idx)),
                |t| write_events.push((t.0, op_idx)),
            );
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

    /// Live-range check: from op index `start`, is `dst` read by NOTHING before it is next rewritten?
    /// Returns `true` if `dst` is dead until its next write (or graph end) — the fold is safe. An
    /// op at or after `start` that both reads and writes `dst` (an in-place op) counts as a read:
    /// the read is checked before the write, as the op-scanning form did.
    fn dst_only_read_by_next(&self, start: usize, dst: TensorId) -> bool {
        let start = start.min(u32::MAX as usize) as u32;
        let t = dst.0 as usize;
        let (Some(&r_lo), Some(&r_hi)) = (self.read_start.get(t), self.read_start.get(t + 1))
        else {
            return true;
        };
        let (Some(&w_lo), Some(&w_hi)) = (self.write_start.get(t), self.write_start.get(t + 1))
        else {
            return true;
        };
        let reads = &self.reads[r_lo as usize..r_hi as usize];
        let writes = &self.writes[w_lo as usize..w_hi as usize];
        let first_read = reads.get(reads.partition_point(|&op| op < start)).copied();
        let first_write = writes
            .get(writes.partition_point(|&op| op < start))
            .copied();
        match (first_read, first_write) {
            (Some(r), Some(w)) => w < r,
            (Some(_), None) => false,
            (None, _) => true,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::graph::{Activation, MoeGating, Op};
    use crate::tensor::TensorDesc;

    /// A minimal decode `Linear(m==1) -> Add(residual)` pair, the shape both `linear_add` backends
    /// fuse.
    fn linear_add_graph() -> Graph {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4, 4], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
        let res = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let out = g.output(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: 1,
            in_f: 4,
            out_f: 4,
            w_off: 0,
        });
        g.push(Op::Add {
            a: dst,
            b: res,
            dst: out,
            n: 4,
        });
        g
    }

    /// The escape hatch, driven through a `Config` rather than the process environment: the
    /// backend hands `plan_fusions` the POSITIVE `fuse_add` field, and a cleared field leaves the
    /// pair split (both ops dispatched) exactly as `INFR_FUSE_ADD=0` does.
    #[test]
    fn linear_add_hatch_comes_from_the_config() {
        let g = linear_add_graph();
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let plan_with = |enabled: bool| {
            plan_fusions(
                &g,
                &FusionCfg {
                    linear_add: Some(LinearAddCfg {
                        weight_ok: all,
                        enabled,
                        allow_prefill: false,
                    }),
                    kv_write: None,
                    add_rms_norm: false,
                    moe_add: false,
                    shared_expert_add: false,
                    rmsnorm_act_quant: false,
                    mla_indexer: MlaIndexerFolds::default(),
                    softcap: None,
                },
            )
        };

        // Shipped default: the fold is planned and the standalone `Add` is elided.
        let d = Config::default();
        assert!(d.kernels.vulkan.fuse_add);
        let on = plan_with(d.kernels.vulkan.fuse_add);
        assert_eq!(on.linear_add.len(), 1);
        assert!(on.skip.contains(&1));

        // An off word (`budget::parse_switch`) in `INFR_FUSE_ADD` clears its field; the empty
        // value and `0` are tried here.
        for raw in ["", "0"] {
            let layer =
                crate::config::env::parse(&|k| (k == "INFR_FUSE_ADD").then(|| raw.to_string()))
                    .expect("INFR_FUSE_ADD");
            let cfg = Config::load_from_layers(&[layer]);
            assert!(
                !cfg.kernels.vulkan.fuse_add,
                "INFR_FUSE_ADD={raw:?} must clear its fusion field"
            );
        }

        // Cleared field => nothing planned, nothing skipped: both ops dispatch.
        let off = plan_with(false);
        assert!(off.linear_add.is_empty());
        assert!(off.skip.is_empty());
    }

    #[test]
    fn linear_add_prefill_and_operand_order_are_tracked() {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![4, 8], DType::F32));
        let w = g.weight(TensorDesc::new(vec![6, 8], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
        let res = g.input(TensorDesc::new(vec![4, 6], DType::F32));
        let out = g.output(TensorDesc::new(vec![4, 6], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: 4,
            in_f: 8,
            out_f: 6,
            w_off: 0,
        });
        g.push(Op::Add {
            a: res,
            b: dst,
            dst: out,
            n: 24,
        });
        let all: &dyn Fn(DType) -> bool = &|_| true;

        let no_prefill = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: Some(LinearAddCfg {
                    weight_ok: all,
                    enabled: true,
                    allow_prefill: false,
                }),
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        );
        assert!(no_prefill.linear_add.is_empty());

        let with_prefill = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: Some(LinearAddCfg {
                    weight_ok: all,
                    enabled: true,
                    allow_prefill: true,
                }),
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        );
        assert_eq!(with_prefill.linear_add.get(&0), Some(&(res, out)));
        assert!(!with_prefill.linear_add_dst_is_a.contains(&0));
        assert!(with_prefill.skip.contains(&1));
    }

    /// The liveness index agrees with the op-scanning check it replaces: single-write, multi-write
    /// (a rewrite before a later read makes the earlier value dead) and a read-and-write in the
    /// same op (an in-place op counts as a read, not a rewrite).
    #[test]
    fn live_range_index_covers_single_write_rewrite_and_in_place_ops() {
        let mut g = Graph::new();
        let t0 = g.input(TensorDesc::new(vec![4], DType::F32));
        let t1 = g.internal(TensorDesc::new(vec![4], DType::F32));
        let t2 = g.internal(TensorDesc::new(vec![4], DType::F32));
        let t3 = g.output(TensorDesc::new(vec![4], DType::F32));
        // 0: write t1; 1: read t1 write t2; 2: read t2 rewrite t1; 3: in-place read+write t1;
        // 4: read t1 write t3; 5: read t2 write t3.
        g.push(Op::Copy {
            src: t0,
            src_off: 0,
            dst: t1,
            dst_off: 0,
            n: 4,
        });
        g.push(Op::Copy {
            src: t1,
            src_off: 0,
            dst: t2,
            dst_off: 0,
            n: 4,
        });
        g.push(Op::Copy {
            src: t2,
            src_off: 0,
            dst: t1,
            dst_off: 0,
            n: 4,
        });
        g.push(Op::Add {
            a: t1,
            b: t2,
            dst: t1,
            n: 4,
        });
        g.push(Op::Copy {
            src: t1,
            src_off: 0,
            dst: t3,
            dst_off: 0,
            n: 4,
        });
        g.push(Op::Copy {
            src: t2,
            src_off: 0,
            dst: t3,
            dst_off: 0,
            n: 4,
        });
        let liveness = LivenessIndex::new(&g);
        // Single-write: `t1` written at 0, first read at 1, so starting at 0 the write precedes
        // the read and `t1` is dead until rewritten.
        assert!(liveness.dst_only_read_by_next(0, t1));
        // Multi-write: the rewrite at 2 makes an earlier read (from 1) live, while starting at 2
        // hits the write before the in-place read at 3, and starting at 3 hits the in-place op.
        assert!(!liveness.dst_only_read_by_next(1, t1));
        assert!(liveness.dst_only_read_by_next(2, t1));
        // Read-and-write in the same op: the read is checked before the write, so `t1` is live
        // starting at the in-place op 3; `t2` is read at 3 with no later write.
        assert!(!liveness.dst_only_read_by_next(3, t1));
        assert!(!liveness.dst_only_read_by_next(3, t2));
        // A later read after the in-place op blocks the fold; past all ops the tensor is dead.
        assert!(!liveness.dst_only_read_by_next(4, t1));
        assert!(liveness.dst_only_read_by_next(6, t1));
        // Exhaustive agreement with the old op scan for every start and tensor.
        let naive = |start: usize, dst: TensorId| {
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
        };
        for start in 0..=g.ops.len() {
            for dst in [t0, t1, t2, t3] {
                assert_eq!(
                    liveness.dst_only_read_by_next(start, dst),
                    naive(start, dst),
                    "start = {start}, dst = {dst:?}"
                );
            }
        }
    }

    fn add_rms_norm_graph() -> (Graph, TensorId, TensorId, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let a = g.input(TensorDesc::new(vec![2, 4], DType::F32));
        let b = g.input(TensorDesc::new(vec![2, 4], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        let res = g.internal(TensorDesc::new(vec![2, 4], DType::F32));
        let y = g.internal(TensorDesc::new(vec![2, 4], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: res,
            n: 8,
        });
        g.push(Op::RmsNorm {
            x: res,
            weight: w,
            dst: y,
            rows: 2,
            dim: 4,
            eps: 1e-6,
        });
        (g, a, b, w, res, y)
    }

    fn plan_add_rms(g: &Graph, enabled: bool) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: enabled,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    }

    #[test]
    fn add_rms_norm_fuses_pre_norm_pair_and_keeps_the_residual_write() {
        let (g, _, _, _, _, _) = add_rms_norm_graph();
        let on = plan_add_rms(&g, true);
        assert_eq!(on.add_rms_norm.get(&0), Some(&1));
        assert!(on.skip.contains(&1), "the absorbed RmsNorm is skipped");
        assert!(!on.skip.contains(&0), "the Add stays as the fused op");

        let off = plan_add_rms(&g, false);
        assert!(off.add_rms_norm.is_empty());
        assert!(off.skip.is_empty());

        // The residual `add_dst` is still written by the fused kernel, so a later reader of it
        // does not block the fusion (unlike the elided intermediates of `Linear+Moe+Add`).
        let (mut g, _, _, _, res, _) = add_rms_norm_graph();
        let extra = g.output(TensorDesc::new(vec![2, 4], DType::F32));
        g.push(Op::Copy {
            src: res,
            src_off: 0,
            dst: extra,
            dst_off: 0,
            n: 8,
        });
        let on = plan_add_rms(&g, true);
        assert_eq!(on.add_rms_norm.get(&0), Some(&1));
        assert!(!on.skip.contains(&0));
    }

    #[test]
    fn add_rms_norm_rejects_bad_aliasing_shape_and_dtype() {
        // `x != add_dst`: the norm does not read the Add's output.
        let mut g = Graph::new();
        let a = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let b = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let other = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        let y = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: other,
            n: 4,
        });
        g.push(Op::RmsNorm {
            x: a,
            weight: w,
            dst: y,
            rows: 1,
            dim: 4,
            eps: 1e-6,
        });
        assert!(plan_add_rms(&g, true).add_rms_norm.is_empty());

        // `add_dst == norm_dst`: the residual and normalized outputs alias.
        let mut g = Graph::new();
        let a = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let b = g.input(TensorDesc::new(vec![1, 4], DType::F32));
        let same = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: same,
            n: 4,
        });
        g.push(Op::RmsNorm {
            x: same,
            weight: w,
            dst: same,
            rows: 1,
            dim: 4,
            eps: 1e-6,
        });
        assert!(plan_add_rms(&g, true).add_rms_norm.is_empty());

        // `norm_dst == a` / `norm_dst == b`: the fused kernel would write the norm output over
        // an operand it also reads.
        for norm_dst_is_a in [true, false] {
            let mut g = Graph::new();
            let a = g.input(TensorDesc::new(vec![1, 4], DType::F32));
            let b = g.input(TensorDesc::new(vec![1, 4], DType::F32));
            let res = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
            let w = g.weight(TensorDesc::new(vec![4], DType::F32));
            let norm_dst = if norm_dst_is_a { a } else { b };
            g.push(Op::Add {
                a,
                b,
                dst: res,
                n: 4,
            });
            g.push(Op::RmsNorm {
                x: res,
                weight: w,
                dst: norm_dst,
                rows: 1,
                dim: 4,
                eps: 1e-6,
            });
            assert!(
                plan_add_rms(&g, true).add_rms_norm.is_empty(),
                "norm_dst == {} must not fuse",
                if norm_dst_is_a { "a" } else { "b" }
            );
        }

        // `n != rows * dim`.
        let mut g = Graph::new();
        let a = g.input(TensorDesc::new(vec![2, 4], DType::F32));
        let b = g.input(TensorDesc::new(vec![2, 4], DType::F32));
        let res = g.internal(TensorDesc::new(vec![2, 4], DType::F32));
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        let y = g.internal(TensorDesc::new(vec![2, 4], DType::F32));
        g.push(Op::Add {
            a,
            b,
            dst: res,
            n: 8,
        });
        g.push(Op::RmsNorm {
            x: res,
            weight: w,
            dst: y,
            rows: 1,
            dim: 4,
            eps: 1e-6,
        });
        assert!(plan_add_rms(&g, true).add_rms_norm.is_empty());

        // Non-f32 output.
        let (mut g, _, _, w, res, _) = add_rms_norm_graph();
        let y16 = g.internal(TensorDesc::new(vec![2, 4], DType::F16));
        g.ops.pop();
        g.push(Op::RmsNorm {
            x: res,
            weight: w,
            dst: y16,
            rows: 2,
            dim: 4,
            eps: 1e-6,
        });
        assert!(plan_add_rms(&g, true).add_rms_norm.is_empty());
    }

    /// The `Add` a matmul epilogue absorbed never dispatches, so a norm folded into it would
    /// never run.
    #[test]
    fn an_add_absorbed_by_a_linear_does_not_take_the_following_norm() {
        let mut g = linear_add_graph();
        let out = TensorId(g.tensors.len() as u32 - 1);
        let w = g.weight(TensorDesc::new(vec![4], DType::F32));
        let y = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
        g.push(Op::RmsNorm {
            x: out,
            weight: w,
            dst: y,
            rows: 1,
            dim: 4,
            eps: 1e-6,
        });
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let p = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: Some(LinearAddCfg {
                    weight_ok: all,
                    enabled: true,
                    allow_prefill: false,
                }),
                kv_write: None,
                add_rms_norm: true,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        );
        assert_eq!(p.linear_add.keys().collect::<Vec<_>>(), [&0]);
        assert_eq!(p.add_rms_norm, HashMap::new());
        assert_eq!(p.skip, HashSet::from([1]));
    }

    /// The norm a fused `Add` absorbed never dispatches, so an activation quant folded into it
    /// would never run.
    #[test]
    fn a_norm_absorbed_by_an_add_does_not_take_the_following_act_quant() {
        let (mut g, _, _, _, _, y) = add_rms_norm_graph();
        g.push(Op::ActQuant {
            x: y,
            dst: y,
            rows: 2,
            dim: 4,
        });
        let p = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: true,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: true,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        );
        assert_eq!(p.add_rms_norm, HashMap::from([(0, 1)]));
        assert_eq!(p.rmsnorm_act_quant, HashMap::new());
        assert_eq!(p.skip, HashSet::from([1]));
    }

    fn rmsnorm_act_quant_graph(
        rows: u32,
        dim: u32,
        in_place: bool,
    ) -> (Graph, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![(rows * dim) as usize], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![(rows * dim) as usize], DType::F32));
        let x = if in_place { dst } else { src };
        let w = g.weight(TensorDesc::new(vec![dim as usize], DType::F32));
        g.push(Op::RmsNorm {
            x,
            weight: w,
            dst,
            rows,
            dim,
            eps: 1e-6,
        });
        g.push(Op::ActQuant {
            x: dst,
            dst,
            rows,
            dim,
        });
        (g, x, w, dst)
    }

    fn plan_rmsnorm_act(g: &Graph, enabled: bool) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: enabled,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    }

    #[test]
    fn rmsnorm_act_quant_fuses_adjacent_in_place_pair_and_skips_act_quant() {
        for in_place in [false, true] {
            for (rows, dim) in [(1u32, 64u32), (4, 128)] {
                let (g, _, _, _) = rmsnorm_act_quant_graph(rows, dim, in_place);
                let on = plan_rmsnorm_act(&g, true);
                assert_eq!(
                    on.rmsnorm_act_quant.get(&0),
                    Some(&1),
                    "in_place={in_place}"
                );
                assert!(on.skip.contains(&1), "the absorbed ActQuant is skipped");
                assert!(!on.skip.contains(&0), "the RmsNorm stays as the fused op");
                let off = plan_rmsnorm_act(&g, false);
                assert!(off.rmsnorm_act_quant.is_empty());
                assert!(off.skip.is_empty());
            }
        }
    }

    #[test]
    fn rmsnorm_act_quant_rejects_non_adjacent_out_of_place_mismatched_and_non_f32() {
        // Non-adjacent: a Copy sits between the norm and its activation quant.
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![64], DType::F32));
        let w = g.weight(TensorDesc::new(vec![64], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![64], DType::F32));
        let other = g.internal(TensorDesc::new(vec![64], DType::F32));
        g.push(Op::RmsNorm {
            x,
            weight: w,
            dst,
            rows: 1,
            dim: 64,
            eps: 1e-6,
        });
        g.push(Op::Copy {
            src: dst,
            src_off: 0,
            dst: other,
            dst_off: 0,
            n: 64,
        });
        g.push(Op::ActQuant {
            x: dst,
            dst,
            rows: 1,
            dim: 64,
        });
        assert!(plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty());

        // Out of place: ActQuant reads or writes a tensor other than the norm's dst.
        for out_of_place_read in [false, true] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![64], DType::F32));
            let w = g.weight(TensorDesc::new(vec![64], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![64], DType::F32));
            let other = g.internal(TensorDesc::new(vec![64], DType::F32));
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows: 1,
                dim: 64,
                eps: 1e-6,
            });
            let aq_x = if out_of_place_read { other } else { dst };
            g.push(Op::ActQuant {
                x: aq_x,
                dst: other,
                rows: 1,
                dim: 64,
            });
            assert!(
                plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty(),
                "out-of-place ActQuant must not fuse"
            );
        }

        // Mismatched rows or dim.
        for (aq_rows, aq_dim) in [(2u32, 64u32), (1, 32)] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![64], DType::F32));
            let w = g.weight(TensorDesc::new(vec![64], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![64], DType::F32));
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows: 1,
                dim: 64,
                eps: 1e-6,
            });
            g.push(Op::ActQuant {
                x: dst,
                dst,
                rows: aq_rows,
                dim: aq_dim,
            });
            assert!(plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty());
        }

        // Zero rows or dim.
        for (rows, dim) in [(0u32, 64u32), (1, 0)] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![64], DType::F32));
            let w = g.weight(TensorDesc::new(vec![64], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![64], DType::F32));
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows,
                dim,
                eps: 1e-6,
            });
            g.push(Op::ActQuant {
                x: dst,
                dst,
                rows,
                dim,
            });
            assert!(plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty());
        }

        // Every involved tensor must be f32; either of x, weight or dst being f16 refuses.
        for (x_dt, w_dt, dst_dt) in [
            (DType::F16, DType::F32, DType::F32),
            (DType::F32, DType::F16, DType::F32),
            (DType::F32, DType::F32, DType::F16),
        ] {
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![64], x_dt));
            let w = g.weight(TensorDesc::new(vec![64], w_dt));
            let dst = g.internal(TensorDesc::new(vec![64], dst_dt));
            g.push(Op::RmsNorm {
                x,
                weight: w,
                dst,
                rows: 1,
                dim: 64,
                eps: 1e-6,
            });
            g.push(Op::ActQuant {
                x: dst,
                dst,
                rows: 1,
                dim: 64,
            });
            assert!(
                plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty(),
                "non-f32 operands must not fuse"
            );
        }

        // A non-Internal dst is not scratch and never fuses.
        let (mut g, _, _, dst) = rmsnorm_act_quant_graph(1, 64, false);
        g.tensors[dst.0 as usize].kind = TensorKind::Output;
        assert!(plan_rmsnorm_act(&g, true).rmsnorm_act_quant.is_empty());
    }

    fn moe_graph() -> (Graph, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let router = g.weight(TensorDesc::new(vec![2, 8], DType::F32));
        let gate = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
        let moe_dst = g.internal(TensorDesc::new(vec![1, 8], DType::F32));
        let residual = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let out = g.output(TensorDesc::new(vec![1, 8], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst: moe_dst,
            ne: 8,
            n_expert: 2,
            n_used: 1,
            n_ff_exp: 8,
            scale: 1.0,
            act: Activation::Silu,
            swiglu_clamp: None,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            expert_ids: None,
        });
        (g, moe_dst, residual, out)
    }

    fn plan_moe(g: &Graph, enabled: bool) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: enabled,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    }

    #[test]
    fn moe_add_tracks_operand_order_and_rejects_bad_live_range() {
        // `a = moe_dst`, `b = residual`: dst_is_a = true, residual = b.
        let (mut g, moe_dst, residual, out) = moe_graph();
        g.push(Op::Add {
            a: moe_dst,
            b: residual,
            dst: out,
            n: 8,
        });
        let on = plan_moe(&g, true);
        assert_eq!(on.moe_add.get(&0), Some(&(residual, out)));
        assert!(on.moe_add_dst_is_a.contains(&0));
        assert!(on.skip.contains(&1));
        assert!(plan_moe(&g, false).moe_add.is_empty());

        // `a = residual`, `b = moe_dst`: dst_is_a = false.
        let (mut g, moe_dst, residual, out) = moe_graph();
        g.push(Op::Add {
            a: residual,
            b: moe_dst,
            dst: out,
            n: 8,
        });
        let on = plan_moe(&g, true);
        assert_eq!(on.moe_add.get(&0), Some(&(residual, out)));
        assert!(!on.moe_add_dst_is_a.contains(&0));

        // Both operands are the MoE dst: no residual can be named.
        let (mut g, moe_dst, _, out) = moe_graph();
        g.push(Op::Add {
            a: moe_dst,
            b: moe_dst,
            dst: out,
            n: 8,
        });
        assert!(plan_moe(&g, true).moe_add.is_empty());

        // Neither operand is the MoE dst.
        let (mut g, _, residual, out) = moe_graph();
        g.push(Op::Add {
            a: residual,
            b: residual,
            dst: out,
            n: 8,
        });
        assert!(plan_moe(&g, true).moe_add.is_empty());

        // A later op reads the MoE intermediate before it is rewritten: unfused.
        let (mut g, moe_dst, residual, out) = moe_graph();
        g.push(Op::Add {
            a: moe_dst,
            b: residual,
            dst: out,
            n: 8,
        });
        let extra = g.output(TensorDesc::new(vec![1, 8], DType::F32));
        g.push(Op::Copy {
            src: moe_dst,
            src_off: 0,
            dst: extra,
            dst_off: 0,
            n: 8,
        });
        assert!(plan_moe(&g, true).moe_add.is_empty());

        // Output (non-Internal) MoE dst is never folded.
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let router = g.weight(TensorDesc::new(vec![2, 8], DType::F32));
        let gate = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
        let down = g.weight(TensorDesc::new(vec![2, 8, 8], DType::Q8_0));
        let out = g.output(TensorDesc::new(vec![1, 8], DType::F32));
        let residual = g.input(TensorDesc::new(vec![1, 8], DType::F32));
        let final_out = g.output(TensorDesc::new(vec![1, 8], DType::F32));
        g.push(Op::MoeFfn {
            x,
            router_x: x,
            router,
            gate_exps: gate,
            up_exps: gate,
            down_exps: down,
            in_scale: None,
            down_scale: None,
            fused_gate_up: false,
            ungated: false,
            router_ne: 0,
            dst: out,
            ne: 8,
            n_expert: 2,
            n_used: 1,
            n_ff_exp: 8,
            scale: 1.0,
            act: Activation::Silu,
            swiglu_clamp: None,
            gating: MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            router_b: None,
            gate_exps_b: None,
            up_exps_b: None,
            down_exps_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            expert_ids: None,
        });
        g.push(Op::Add {
            a: out,
            b: residual,
            dst: final_out,
            n: 8,
        });
        assert!(plan_moe(&g, true).moe_add.is_empty());
    }

    /// A prefill `Linear(m > 1) → Add` with the Linear's output as operand `a` records the
    /// operand order, so a backend that requires exact IEEE order can keep it; and a residual
    /// read by a later op before the dst is rewritten blocks the fold (live-range bound).
    #[test]
    fn linear_add_prefill_operand_order_and_live_range_rejection() {
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let cfg = FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: all,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds::default(),
            softcap: None,
        };
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![4, 8], DType::F32));
        let w = g.weight(TensorDesc::new(vec![6, 8], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![4, 6], DType::F32));
        let res = g.input(TensorDesc::new(vec![4, 6], DType::F32));
        let out = g.output(TensorDesc::new(vec![4, 6], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: 4,
            in_f: 8,
            out_f: 6,
            w_off: 0,
        });
        g.push(Op::Add {
            a: dst,
            b: res,
            dst: out,
            n: 24,
        });
        let plan = plan_fusions(&g, &cfg);
        assert_eq!(plan.linear_add.get(&0), Some(&(res, out)));
        assert!(plan.linear_add_dst_is_a.contains(&0));
        assert!(plan.skip.contains(&1));

        // A later op reading the Linear's scratch `dst` before it is rewritten makes the fold
        // unsafe: the fused dispatch would never write the un-added projection there.
        let mut live = g.clone();
        let kept = live.output(TensorDesc::new(vec![4, 6], DType::F32));
        live.push(Op::Add {
            a: dst,
            b: res,
            dst: kept,
            n: 24,
        });
        let plan = plan_fusions(&live, &cfg);
        assert!(plan.linear_add.is_empty());
        assert!(!plan.skip.contains(&1));

        // A non-internal Linear dst is not scratch and never folds.
        let mut external = g.clone();
        external.tensors[dst.0 as usize].kind = TensorKind::Output;
        let plan = plan_fusions(&external, &cfg);
        assert!(plan.linear_add.is_empty());
    }

    /// `x = x + W·x` stays unfused: the fused dispatch would overwrite `x` while reading it.
    #[test]
    fn linear_add_into_its_own_input_is_not_fused() {
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let cfg = FusionCfg {
            linear_add: Some(LinearAddCfg {
                weight_ok: all,
                enabled: true,
                allow_prefill: true,
            }),
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds::default(),
            softcap: None,
        };
        let mut g = Graph::new();
        let x = g.internal(TensorDesc::new(vec![4, 8], DType::F32));
        let w = g.weight(TensorDesc::new(vec![8, 8], DType::F16));
        let dst = g.internal(TensorDesc::new(vec![4, 8], DType::F32));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m: 4,
            in_f: 8,
            out_f: 8,
            w_off: 0,
        });
        g.push(Op::Add {
            a: x,
            b: dst,
            dst: x,
            n: 32,
        });
        let plan = plan_fusions(&g, &cfg);
        assert!(plan.linear_add.is_empty());
        assert!(plan.skip.is_empty());
    }

    /// A prefill `Linear(m, out_f) → Softcap(x = dst, dst = dst)` pair — the final-logit softcap
    /// shape — with `dst` an `Output` tensor as the LM head writes it.
    fn softcap_graph(in_f: u32, out_f: u32, m: u32, dst_dtype: DType) -> Graph {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![m as usize, in_f as usize], DType::F32));
        let w = g.weight(TensorDesc::new(
            vec![out_f as usize, in_f as usize],
            DType::F16,
        ));
        let dst = g.output(TensorDesc::new(
            vec![m as usize * out_f as usize],
            dst_dtype,
        ));
        g.push(Op::Linear {
            x,
            weight: w,
            dst,
            m,
            in_f,
            out_f,
            w_off: 0,
        });
        g.push(Op::Softcap {
            x: dst,
            dst,
            cap: 30.0,
            n: m * out_f,
        });
        g
    }

    /// `Linear(dst) → Softcap(x = dst, dst = dst)` folds into the matmul epilogue: the plan records
    /// the softcap's cap under the Linear and elides the softcap, and a softcap that does not
    /// immediately follow the Linear, is not in place on the Linear's dst, writes a non-f32 dst, or
    /// covers another element count stays split.
    #[test]
    fn softcap_folds_an_in_place_pair_and_rejects_unsafe_shapes() {
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let cfg = |weight_ok: &'static dyn Fn(DType) -> bool, enabled: bool| FusionCfg {
            linear_add: None,
            kv_write: None,
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            softcap: Some(SoftcapCfg { weight_ok, enabled }),
            mla_indexer: MlaIndexerFolds::default(),
        };
        let g = softcap_graph(8, 8, 2, DType::F32);
        let dst = g.ops[0].io().1[0];
        let on = plan_fusions(&g, &cfg(all, true));
        assert_eq!(on.softcap.get(&0), Some(&(dst, 30.0)));
        assert!(on.skip.contains(&1));

        // Disabled, nothing is planned and both ops dispatch.
        let off = plan_fusions(&g, &cfg(all, false));
        assert!(off.softcap.is_empty());
        assert!(off.skip.is_empty());

        // A weight dtype without the backend's epilogue build stays split.
        let no_dtype: &'static dyn Fn(DType) -> bool = &|_| false;
        let none = plan_fusions(&g, &cfg(no_dtype, true));
        assert!(none.softcap.is_empty());
        assert!(none.skip.is_empty());

        // The softcap covering another element count than the Linear writes is not the pair.
        let mut bad_n = g.clone();
        if let Op::Softcap { n, .. } = &mut bad_n.ops[1] {
            *n -= 1;
        }
        assert!(plan_fusions(&bad_n, &cfg(all, true)).softcap.is_empty());

        // A softcap writing to another tensor than it reads is not in place on the Linear's dst.
        let mut out_of_place = g.clone();
        let other = out_of_place.output(TensorDesc::new(vec![16], DType::F32));
        if let Op::Softcap { dst, .. } = &mut out_of_place.ops[1] {
            *dst = other;
        }
        assert!(
            plan_fusions(&out_of_place, &cfg(all, true))
                .softcap
                .is_empty()
        );

        // A softcap reading a tensor other than the Linear's dst does not consume its output.
        let mut other_x = g.clone();
        let inp = other_x.input(TensorDesc::new(vec![16], DType::F32));
        if let Op::Softcap { x, dst, .. } = &mut other_x.ops[1] {
            *x = inp;
            *dst = inp;
        }
        assert!(plan_fusions(&other_x, &cfg(all, true)).softcap.is_empty());

        // A softcap not immediately following its Linear (another op between them) is not the pair.
        let mut non_adjacent = g.clone();
        let between = non_adjacent.output(TensorDesc::new(vec![16], DType::F32));
        let sc = non_adjacent.ops.remove(1);
        non_adjacent.push(Op::Add {
            a: dst,
            b: dst,
            dst: between,
            n: 16,
        });
        non_adjacent.push(sc);
        let split = plan_fusions(&non_adjacent, &cfg(all, true));
        assert!(split.softcap.is_empty());
        assert!(split.skip.is_empty());

        // A non-f32 dst (the epilogue writes f32 logits) stays split.
        let f16_dst = softcap_graph(8, 8, 2, DType::F16);
        let split = plan_fusions(&f16_dst, &cfg(all, true));
        assert!(split.softcap.is_empty());
        assert!(split.skip.is_empty());
    }

    /// The `softcap` hatch comes from the backend config (`INFR_FUSE_SOFTCAP`): the shipped
    /// default plans the fold, and `0` (or an empty value) clears the field so both ops dispatch.
    #[test]
    fn softcap_hatch_comes_from_the_config() {
        let all: &dyn Fn(DType) -> bool = &|_| true;
        let plan = |enabled: bool| {
            let g = softcap_graph(8, 8, 2, DType::F32);
            plan_fusions(
                &g,
                &FusionCfg {
                    linear_add: None,
                    kv_write: None,
                    add_rms_norm: false,
                    moe_add: false,
                    shared_expert_add: false,
                    rmsnorm_act_quant: false,
                    softcap: Some(SoftcapCfg {
                        weight_ok: all,
                        enabled,
                    }),
                    mla_indexer: MlaIndexerFolds::default(),
                },
            )
        };
        let d = Config::default();
        assert!(d.kernels.vulkan.fuse_softcap);
        assert_eq!(plan(d.kernels.vulkan.fuse_softcap).softcap.len(), 1);
        for raw in ["", "0"] {
            let layer =
                crate::config::env::parse(&|k| (k == "INFR_FUSE_SOFTCAP").then(|| raw.to_string()))
                    .expect("INFR_FUSE_SOFTCAP");
            let cfg = Config::load_from_layers(&[layer]);
            assert!(
                !cfg.kernels.vulkan.fuse_softcap,
                "INFR_FUSE_SOFTCAP={raw:?} must clear its fusion field"
            );
            let off = plan(cfg.kernels.vulkan.fuse_softcap);
            assert!(off.softcap.is_empty());
            assert!(off.skip.is_empty());
        }
    }

    fn plan_kv(g: &Graph) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: Some(KvWriteMode::Full),
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    }

    /// A K producer (`QkNormRope` when `rope` is false, else `Rope`) → `WriteKv` graph.
    fn kv_rope_graph(
        rope: bool,
        cache_dt: DType,
        head_dim: u32,
        n_head: u32,
        cap_rows: u32,
        pos: u32,
        rows: u32,
    ) -> (Graph, TensorId, TensorId) {
        let stride = n_head * head_dim;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![(rows * stride) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
        let positions = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let k16 = g.internal(TensorDesc::new(vec![(rows * stride) as usize], DType::F16));
        let cache = g.input(TensorDesc::new(
            vec![(cap_rows * stride) as usize],
            cache_dt,
        ));
        if rope {
            g.push(Op::Rope {
                x,
                positions,
                dst: k16,
                rows,
                n_head,
                head_dim,
                rope_dim: head_dim,
                theta: 1e4,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            });
        } else {
            g.push(Op::QkNormRope {
                x,
                weight: w,
                positions,
                dst: k16,
                rows,
                n_head,
                head_dim,
                rope_dim: head_dim,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
                x_off: 0,
                x_head_stride: 0,
            });
        }
        g.push(Op::WriteKv {
            src: k16,
            cache,
            rows,
            row_stride: stride,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        (g, k16, cache)
    }

    #[test]
    fn kv_write_fuses_f16_and_q8_rope_producers_and_rejects_bad_q8_layout() {
        // QkNormRope and Rope both fuse into an f16 cache (any head width).
        for rope in [false, true] {
            let (g, _, cache) = kv_rope_graph(rope, DType::F16, 48, 1, 4, 1, 1);
            let p = plan_kv(&g);
            assert_eq!(
                p.kv_write.get(&0),
                Some(&KvWrite::Rope { cache, pos: 1 }),
                "f16 rope={rope}"
            );
            assert!(p.skip.contains(&1));
        }
        // Q8_0 with a block-aligned head and row fuses.
        for rope in [false, true] {
            let (g, _, cache) = kv_rope_graph(rope, DType::Q8_0, 64, 2, 4, 1, 1);
            let p = plan_kv(&g);
            assert_eq!(
                p.kv_write.get(&0),
                Some(&KvWrite::Rope { cache, pos: 1 }),
                "q8 rope={rope}"
            );
            assert!(p.skip.contains(&1));
        }
        // A head that is not a whole 32-element block cannot fuse into Q8_0, but still fuses f16.
        for rope in [false, true] {
            let (g, _, _) = kv_rope_graph(rope, DType::Q8_0, 48, 1, 4, 1, 1);
            assert!(plan_kv(&g).kv_write.is_empty(), "unaligned Q8 rope={rope}");
            let (g, _, _) = kv_rope_graph(rope, DType::F16, 48, 1, 4, 1, 1);
            assert!(!plan_kv(&g).kv_write.is_empty(), "aligned f16 rope={rope}");
        }
        // A cache dtype the fused kernels do not write (f32) does not fuse.
        let (g, _, _) = kv_rope_graph(false, DType::F32, 64, 2, 4, 1, 1);
        assert!(plan_kv(&g).kv_write.is_empty());
        // A head past the shared staging bound does not fuse a Q8 or post-RoPE norm write.
        let (g, _, _) = kv_rope_graph(false, DType::Q8_0, KV_WRITE_MAX_HD + 32, 1, 2, 0, 1);
        assert!(plan_kv(&g).kv_write.is_empty());
    }

    #[test]
    fn kv_write_preserves_the_swa_ring_wrap_rule() {
        // cap_rows = 4: a batch of 2 rows at pos 3 crosses the wrap and must stay unfused.
        let (g, _, _) = kv_rope_graph(false, DType::F16, 64, 2, 4, 3, 2);
        assert!(plan_kv(&g).kv_write.is_empty());
        // The same batch at pos 2 fits contiguously and fuses at the pre-modded row.
        let (g, _, cache) = kv_rope_graph(false, DType::F16, 64, 2, 4, 2, 2);
        assert_eq!(
            plan_kv(&g).kv_write.get(&0),
            Some(&KvWrite::Rope { cache, pos: 2 })
        );
        // Decode at a wrapped position writes row pos % cap_rows (same for Q8).
        let (g, _, cache) = kv_rope_graph(true, DType::Q8_0, 64, 2, 4, 5, 1);
        assert_eq!(
            plan_kv(&g).kv_write.get(&0),
            Some(&KvWrite::Rope { cache, pos: 1 })
        );
    }

    #[test]
    fn kv_write_fuses_unit_weight_v_norm_and_folds_a_dead_copy() {
        let build = |cache_dt: DType, with_copy: bool, extra_reader: bool| {
            let (rows, n_head, head_dim, cap_rows) = (2u32, 2u32, 64u32, 8u32);
            let n = (rows * n_head * head_dim) as usize;
            let mut g = Graph::new();
            let k = g.input(TensorDesc::new(vec![n], DType::F32));
            let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
            let cache = g.input(TensorDesc::new(
                vec![(cap_rows * n_head * head_dim) as usize],
                cache_dt,
            ));
            let (x, dst) = if with_copy {
                let v = g.internal(TensorDesc::new(vec![n], DType::F32));
                g.push(Op::Copy {
                    src: k,
                    src_off: 0,
                    dst: v,
                    dst_off: 0,
                    n: n as u32,
                });
                (v, v)
            } else {
                let x = g.input(TensorDesc::new(vec![n], DType::F32));
                let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
                (x, dst)
            };
            g.push(Op::QkNorm {
                x,
                weight: Some(w),
                dst,
                rows,
                n_head,
                head_dim,
                eps: 1e-6,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows,
                row_stride: n_head * head_dim,
                pos: 1,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            if extra_reader {
                let out = g.output(TensorDesc::new(vec![n], DType::F32));
                g.push(Op::Copy {
                    src: dst,
                    src_off: 0,
                    dst: out,
                    dst_off: 0,
                    n: n as u32,
                });
            }
            (g, cache, dst)
        };
        for cache_dt in [DType::F16, DType::Q8_0] {
            let (g, cache, _) = build(cache_dt, false, false);
            assert_eq!(
                plan_kv(&g).kv_write.get(&0),
                Some(&KvWrite::Norm {
                    cache,
                    pos: 1,
                    copy: None
                })
            );
            // Gemma4's `aw.wv == None` Copy folds into the unit-weight V-norm read and both Copy
            // and WriteKv skip.
            let (g, cache, _) = build(cache_dt, true, false);
            let p = plan_kv(&g);
            assert_eq!(
                p.kv_write.get(&1),
                Some(&KvWrite::Norm {
                    cache,
                    pos: 1,
                    copy: Some((0, TensorId(0))),
                }),
                "copy folded for {cache_dt:?}"
            );
            assert!(p.skip.contains(&0) && p.skip.contains(&2));
            // A later reader of the norm's dst blocks the fusion.
            let (g, _, _) = build(cache_dt, false, true);
            assert!(plan_kv(&g).kv_write.is_empty());
            // A later reader of a Copy's dst keeps the Copy but still allows the norm when the
            // norm writes a different tensor.
            let n = 2 * 2 * 64;
            let mut g = Graph::new();
            let k = g.input(TensorDesc::new(vec![n], DType::F32));
            let w = g.weight(TensorDesc::new(vec![64], DType::F32));
            let cache = g.input(TensorDesc::new(vec![8 * 2 * 64], cache_dt));
            let x = g.internal(TensorDesc::new(vec![n], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
            g.push(Op::Copy {
                src: k,
                src_off: 0,
                dst: x,
                dst_off: 0,
                n: n as u32,
            });
            g.push(Op::QkNorm {
                x,
                weight: Some(w),
                dst,
                rows: 2,
                n_head: 2,
                head_dim: 64,
                eps: 1e-6,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows: 2,
                row_stride: 128,
                pos: 1,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            let extra = g.output(TensorDesc::new(vec![n], DType::F32));
            g.push(Op::Copy {
                src: x,
                src_off: 0,
                dst: extra,
                dst_off: 0,
                n: n as u32,
            });
            let p = plan_kv(&g);
            assert_eq!(
                p.kv_write.get(&1),
                Some(&KvWrite::Norm {
                    cache,
                    pos: 1,
                    copy: None
                })
            );
            assert!(!p.skip.contains(&0));
        }
    }

    #[test]
    fn kv_write_refuses_unaligned_q8_and_weightless_v_norm() {
        // A weightless (`None`) QkNorm and an unaligned Q8 row both stay unfused.
        let build = |with_weight: bool, cache_dt: DType, head_dim: u32| {
            let (rows, n_head, cap_rows) = (1u32, 1u32, 4u32);
            let n = (rows * n_head * head_dim) as usize;
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
            let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
            let cache = g.input(TensorDesc::new(
                vec![(cap_rows * n_head * head_dim) as usize],
                cache_dt,
            ));
            g.push(Op::QkNorm {
                x,
                weight: with_weight.then_some(w),
                dst,
                rows,
                n_head,
                head_dim,
                eps: 1e-6,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows,
                row_stride: n_head * head_dim,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g
        };
        // Head dim 40 is not a whole 32-element Q8 block: refused for Q8, while an aligned 64 fuses
        // (so the refusal is the alignment check, not a broken graph).
        assert!(
            plan_kv(&build(true, DType::Q8_0, 40)).kv_write.is_empty(),
            "unaligned Q8 row must not fuse"
        );
        assert!(
            plan_kv(&build(true, DType::Q8_0, 64))
                .kv_write
                .contains_key(&0),
            "aligned Q8 row must fuse"
        );
        // A `None`-weight norm has no fused build, for f16 and Q8 alike.
        assert!(
            plan_kv(&build(false, DType::F16, 64)).kv_write.is_empty(),
            "weightless f16 V-norm must not fuse"
        );
        assert!(
            plan_kv(&build(false, DType::Q8_0, 64)).kv_write.is_empty(),
            "weightless Q8 V-norm must not fuse"
        );
    }

    #[test]
    fn kv_write_does_not_fold_a_copy_into_an_output_tensor() {
        let (rows, n_head, head_dim, cap_rows) = (1u32, 2u32, 64u32, 8u32);
        let n = (rows * n_head * head_dim) as usize;
        let mut g = Graph::new();
        let k = g.input(TensorDesc::new(vec![n], DType::F32));
        let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
        let cache = g.input(TensorDesc::new(
            vec![(cap_rows * n_head * head_dim) as usize],
            DType::F16,
        ));
        let v = g.output(TensorDesc::new(vec![n], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
        g.push(Op::Copy {
            src: k,
            src_off: 0,
            dst: v,
            dst_off: 0,
            n: n as u32,
        });
        g.push(Op::QkNorm {
            x: v,
            weight: Some(w),
            dst,
            rows,
            n_head,
            head_dim,
            eps: 1e-6,
            x_stride: 0,
        });
        g.push(Op::WriteKv {
            src: dst,
            cache,
            rows,
            row_stride: n_head * head_dim,
            pos: 1,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let p = plan_kv(&g);
        assert_eq!(
            p.kv_write.get(&1),
            Some(&KvWrite::Norm {
                cache,
                pos: 1,
                copy: None,
            }),
            "a Copy into an Output tensor must not be folded into the norm read"
        );
        assert!(!p.skip.contains(&0), "the Copy into the output still runs");
        assert!(p.skip.contains(&2), "the WriteKv is absorbed");
    }

    /// A V-side `QkNorm → WriteKv` graph: weight is the unit weight Gemma4 uses.
    fn kv_v_norm_graph(
        cache_dt: DType,
        head_dim: u32,
        n_head: u32,
        cap_rows: u32,
        pos: u32,
        rows: u32,
    ) -> (Graph, TensorId) {
        let stride = n_head * head_dim;
        let n = (rows * stride) as usize;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![n], DType::F32));
        let cache = g.input(TensorDesc::new(
            vec![(cap_rows * stride) as usize],
            cache_dt,
        ));
        g.push(Op::QkNorm {
            x,
            weight: Some(w),
            dst,
            rows,
            n_head,
            head_dim,
            eps: 1e-6,
            x_stride: 0,
        });
        g.push(Op::WriteKv {
            src: dst,
            cache,
            rows,
            row_stride: stride,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        (g, cache)
    }

    /// A Llama4 `Rope → QkNorm(in-place) → WriteKv` chain graph.
    fn kv_l2norm_chain_graph(
        cache_dt: DType,
        head_dim: u32,
        n_head: u32,
        cap_rows: u32,
        pos: u32,
        rows: u32,
    ) -> (Graph, TensorId) {
        let stride = n_head * head_dim;
        let n = (rows * stride) as usize;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![n], DType::F32));
        let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
        let positions = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let k16 = g.internal(TensorDesc::new(vec![n], DType::F16));
        let cache = g.input(TensorDesc::new(
            vec![(cap_rows * stride) as usize],
            cache_dt,
        ));
        g.push(Op::Rope {
            x,
            positions,
            dst: k16,
            rows,
            n_head,
            head_dim,
            rope_dim: head_dim,
            theta: 1e4,
            freq_factors: None,
            neox: false,
            backward: false,
            x_stride: 0,
            x_off: 0,
            bias: None,
        });
        g.push(Op::QkNorm {
            x: k16,
            weight: Some(w),
            dst: k16,
            rows,
            n_head,
            head_dim,
            eps: 1e-6,
            x_stride: 0,
        });
        g.push(Op::WriteKv {
            src: k16,
            cache,
            rows,
            row_stride: stride,
            pos,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        (g, cache)
    }

    #[test]
    fn kv_write_preserves_swa_ring_wrap_for_v_norm_and_llama4_chain() {
        // V-side `QkNorm → WriteKv`: a batch of 2 at pos 3 crosses a 4-row ring and stays unfused.
        let (g, _) = kv_v_norm_graph(DType::F16, 64, 2, 4, 3, 2);
        assert!(plan_kv(&g).kv_write.is_empty());
        // The same batch at pos 2 fits contiguously and fuses at the pre-modded row.
        let (g, cache) = kv_v_norm_graph(DType::F16, 64, 2, 4, 2, 2);
        assert_eq!(
            plan_kv(&g).kv_write.get(&0),
            Some(&KvWrite::Norm {
                cache,
                pos: 2,
                copy: None,
            })
        );
        // Decode at a wrapped position writes row pos % cap_rows (Q8 too).
        let (g, cache) = kv_v_norm_graph(DType::Q8_0, 64, 2, 4, 5, 1);
        assert_eq!(
            plan_kv(&g).kv_write.get(&0),
            Some(&KvWrite::Norm {
                cache,
                pos: 1,
                copy: None,
            })
        );

        // Llama4 `Rope → QkNorm → WriteKv`: the same wrap rule on a multi-row batch.
        for dt in [DType::F16, DType::Q8_0] {
            let (g, _) = kv_l2norm_chain_graph(dt, 64, 2, 4, 3, 2);
            assert!(plan_kv(&g).kv_write.is_empty(), "wrapping chain {dt:?}");
            let (g, cache) = kv_l2norm_chain_graph(dt, 64, 2, 4, 2, 2);
            assert_eq!(
                plan_kv(&g).kv_write.get(&0),
                Some(&KvWrite::RopeL2Norm { cache, pos: 2 }),
                "contiguous chain {dt:?}"
            );
            let (g, cache) = kv_l2norm_chain_graph(dt, 64, 2, 4, 5, 1);
            assert_eq!(
                plan_kv(&g).kv_write.get(&0),
                Some(&KvWrite::RopeL2Norm { cache, pos: 1 }),
                "wrapped chain {dt:?}"
            );
        }
    }

    #[test]
    fn kv_write_fuses_the_llama4_post_rope_l2norm_chain() {
        let build = |cache_dt: DType, in_place: bool| {
            let (rows, n_head, head_dim, cap_rows) = (1u32, 2u32, 64u32, 4u32);
            let n = (rows * n_head * head_dim) as usize;
            let mut g = Graph::new();
            let x = g.input(TensorDesc::new(vec![n], DType::F32));
            let w = g.weight(TensorDesc::new(vec![head_dim as usize], DType::F32));
            let positions = g.input(TensorDesc::new(vec![1], DType::I32));
            let k16 = g.internal(TensorDesc::new(vec![n], DType::F16));
            let norm_dst = if in_place {
                k16
            } else {
                g.internal(TensorDesc::new(vec![n], DType::F16))
            };
            let cache = g.input(TensorDesc::new(
                vec![(cap_rows * n_head * head_dim) as usize],
                cache_dt,
            ));
            g.push(Op::Rope {
                x,
                positions,
                dst: k16,
                rows,
                n_head,
                head_dim,
                rope_dim: head_dim,
                theta: 1e4,
                freq_factors: None,
                neox: false,
                backward: false,
                x_stride: 0,
                x_off: 0,
                bias: None,
            });
            g.push(Op::QkNorm {
                x: k16,
                weight: Some(w),
                dst: norm_dst,
                rows,
                n_head,
                head_dim,
                eps: 1e-6,
                x_stride: 0,
            });
            g.push(Op::WriteKv {
                src: norm_dst,
                cache,
                rows,
                row_stride: n_head * head_dim,
                pos: 1,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            (g, cache)
        };
        for cache_dt in [DType::F16, DType::Q8_0] {
            let (g, cache) = build(cache_dt, true);
            let p = plan_kv(&g);
            assert_eq!(
                p.kv_write.get(&0),
                Some(&KvWrite::RopeL2Norm { cache, pos: 1 }),
                "chain for {cache_dt:?}"
            );
            assert!(p.skip.contains(&1) && p.skip.contains(&2));
            // A non-in-place norm writes a different tensor than the rope's dst: no chain.
            let (g, _) = build(cache_dt, false);
            assert!(plan_kv(&g).kv_write.is_empty());
        }
        // A later reader of the chain's f16 scratch blocks the collapse.
        let (mut g, _) = build(DType::F16, true);
        let out = g.output(TensorDesc::new(vec![64 * 2], DType::F32));
        g.push(Op::Copy {
            src: TensorId(3),
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 128,
        });
        assert!(plan_kv(&g).kv_write.is_empty());
    }

    #[test]
    fn strided_and_bias_kv_write_fusions_are_planned_only_where_supported() {
        use crate::graph::{Graph, Op};
        use crate::tensor::{DType, TensorDesc};
        let cfg = |mode| crate::fusion::FusionCfg {
            linear_add: None,
            kv_write: Some(mode),
            add_rms_norm: false,
            moe_add: false,
            shared_expert_add: false,
            rmsnorm_act_quant: false,
            mla_indexer: MlaIndexerFolds::default(),
            softcap: None,
        };
        let plan = |g: &Graph, mode| crate::fusion::plan_fusions(g, &cfg(mode));
        let rope_graph = |x_stride: u32,
                          x_off: u32,
                          rope_bias: bool,
                          wk_src_off: u32,
                          wk_src_stride: u32,
                          wk_bias: bool| {
            let mut g = Graph::new();
            let (rows, nh, hd) = (1u32, 2u32, 32u32);
            let row = (nh * hd) as usize;
            let x = g.input(TensorDesc::new(vec![rows as usize * 3 * row], DType::F32));
            let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
            let dst = g.internal(TensorDesc::new(vec![rows as usize * row], DType::F16));
            let cache = g.input(TensorDesc::new(vec![4 * row], DType::F16));
            let rb = rope_bias.then(|| g.weight(TensorDesc::new(vec![row], DType::F32)));
            g.push(Op::Rope {
                x,
                positions: pos,
                dst,
                rows,
                n_head: nh,
                head_dim: hd,
                rope_dim: hd,
                theta: 1e4,
                freq_factors: None,
                x_stride,
                x_off,
                bias: rb,
                neox: false,
                backward: false,
            });
            let wb = wk_bias.then(|| g.weight(TensorDesc::new(vec![row], DType::F32)));
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows,
                row_stride: nh * hd,
                pos: 0,
                src_off: wk_src_off,
                src_stride: wk_src_stride,
                bias: wb,
            });
            g
        };
        let full = crate::fusion::KvWriteMode::Full;
        let rf = crate::fusion::KvWriteMode::RopeF16;

        let g0 = rope_graph(0, 0, false, 0, 0, false);
        let p0 = plan(&g0, full);
        assert!(p0.kv_write.contains_key(&0) && p0.skip.contains(&1));
        assert!(plan(&g0, rf).kv_write.contains_key(&0));

        // Strided Rope (fused-QKV prefill) folds into the f16 cache write on Vulkan only.
        let g1 = rope_graph(192, 64, false, 0, 0, false);
        let p1 = plan(&g1, full);
        assert!(p1.kv_write.contains_key(&0) && p1.skip.contains(&1));
        assert!(
            plan(&g1, rf).kv_write.is_empty(),
            "Metal refuses strided Rope"
        );

        // Rope's own bias folds into the fused write, but only on Full backends.
        let g2 = rope_graph(192, 64, true, 0, 0, false);
        let p2 = plan(&g2, full);
        assert!(p2.kv_write.contains_key(&0) && p2.skip.contains(&1));
        assert!(plan(&g2, rf).kv_write.is_empty(), "Metal refuses bias Rope");

        // A WriteKv carrying its own bias, source offset, or source stride is never absorbed.
        for gx in [
            rope_graph(0, 0, false, 0, 0, true),
            rope_graph(0, 0, false, 4, 0, false),
            rope_graph(0, 0, false, 0, 128, false),
        ] {
            assert!(
                plan(&gx, full).kv_write.is_empty(),
                "WriteKv with bias/stride/off must not be silently fused away"
            );
        }

        // QkNormRope into a Q8_0 cache with x_stride is fused on Full (the shader supports it).
        let qkn = |x_stride: u32| {
            let mut g = Graph::new();
            let (rows, nh, hd) = (1u32, 2u32, 32u32);
            let row = (nh * hd) as usize;
            let x = g.input(TensorDesc::new(vec![rows as usize * 3 * row], DType::F32));
            let w = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
            let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
            let dst = g.internal(TensorDesc::new(vec![rows as usize * row], DType::F16));
            let cache = g.input(TensorDesc::new(vec![4 * row], DType::Q8_0));
            g.push(Op::QkNormRope {
                x,
                weight: w,
                positions: pos,
                dst,
                rows,
                n_head: nh,
                head_dim: hd,
                rope_dim: hd,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride,
                x_off: 0,
                x_head_stride: hd,
            });
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows,
                row_stride: nh * hd,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g
        };
        for x_stride in [0, 192] {
            let gq = qkn(x_stride);
            assert!(
                plan(&gq, full).kv_write.contains_key(&0),
                "Q8 QkNormRope x_stride={x_stride} must fuse on Full"
            );
            assert!(
                plan(&gq, rf).kv_write.is_empty(),
                "Q8 QkNormRope must not fuse on RopeF16"
            );
        }

        // Strided/offset QkNormRope into an f16 cache must not fuse on RopeF16 (Metal reads x
        // densely there); Full (Vulkan) still fuses it.
        let qkn_f16 = |x_stride: u32, x_off: u32, x_head_stride: u32| {
            let mut g = Graph::new();
            let (rows, nh, hd) = (1u32, 2u32, 32u32);
            let row = (nh * hd) as usize;
            let x = g.input(TensorDesc::new(vec![rows as usize * 3 * row], DType::F32));
            let w = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
            let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
            let dst = g.internal(TensorDesc::new(vec![rows as usize * row], DType::F16));
            let cache = g.input(TensorDesc::new(vec![4 * row], DType::F16));
            g.push(Op::QkNormRope {
                x,
                weight: w,
                positions: pos,
                dst,
                rows,
                n_head: nh,
                head_dim: hd,
                rope_dim: hd,
                theta: 1e4,
                eps: 1e-6,
                freq_factors: None,
                x_stride,
                x_off,
                x_head_stride,
            });
            g.push(Op::WriteKv {
                src: dst,
                cache,
                rows,
                row_stride: nh * hd,
                pos: 0,
                src_off: 0,
                src_stride: 0,
                bias: None,
            });
            g
        };
        for (x_stride, x_off, x_head_stride) in [(192, 0, 32), (0, 64, 0), (0, 0, 64)] {
            let gf = qkn_f16(x_stride, x_off, x_head_stride);
            assert!(
                plan(&gf, full).kv_write.contains_key(&0),
                "QkNormRope x_stride={x_stride} x_off={x_off} x_head_stride={x_head_stride} \
                 must fuse on Full"
            );
            assert!(
                plan(&gf, rf).kv_write.is_empty(),
                "QkNormRope x_stride={x_stride} x_off={x_off} x_head_stride={x_head_stride} \
                 must not fuse on RopeF16"
            );
        }

        // A biased Rope must not fold into the post-RoPE L2-norm + blob write chain.
        let mut g3 = Graph::new();
        let (rows, nh, hd) = (1u32, 2u32, 32u32);
        let row = (nh * hd) as usize;
        let x = g3.input(TensorDesc::new(vec![rows as usize * row], DType::F32));
        let pos = g3.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let k16 = g3.internal(TensorDesc::new(vec![rows as usize * row], DType::F16));
        let cache = g3.input(TensorDesc::new(vec![4 * row], DType::F16));
        let rb = g3.weight(TensorDesc::new(vec![row], DType::F32));
        let nw = g3.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        g3.push(Op::Rope {
            x,
            positions: pos,
            dst: k16,
            rows,
            n_head: nh,
            head_dim: hd,
            rope_dim: hd,
            theta: 1e4,
            freq_factors: None,
            x_stride: 0,
            x_off: 0,
            bias: Some(rb),
            neox: false,
            backward: false,
        });
        g3.push(Op::QkNorm {
            x: k16,
            weight: Some(nw),
            dst: k16,
            rows,
            n_head: nh,
            head_dim: hd,
            eps: 1e-6,
            x_stride: 0,
        });
        g3.push(Op::WriteKv {
            src: k16,
            cache,
            rows,
            row_stride: nh * hd,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        assert!(
            plan(&g3, full).kv_write.is_empty(),
            "Rope bias must not enter the L2-norm KV-write chain"
        );
    }

    fn shared_expert_add_graph(
        rows: u32,
        n: u32,
        gate: bool,
        unfused: bool,
    ) -> (Graph, TensorId, TensorId, TensorId) {
        let mut g = Graph::new();
        let moe = g.input(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
        let shexp = g.input(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
        let gate_id = gate.then(|| g.input(TensorDesc::new(vec![rows as usize], DType::F32)));
        let residual = g.input(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
        let dst = g.internal(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
        g.push(Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate: gate_id,
            dst,
            rows,
            n,
        });
        let out = g.output(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
        let add_in = if unfused {
            let tmp = g.internal(TensorDesc::new(vec![(rows * n) as usize], DType::F32));
            g.push(Op::Copy {
                src: dst,
                src_off: 0,
                dst: tmp,
                dst_off: 0,
                n: rows * n,
            });
            tmp
        } else {
            dst
        };
        g.push(Op::Add {
            a: residual,
            b: add_in,
            dst: out,
            n: rows * n,
        });
        (g, dst, residual, out)
    }

    fn plan_shared_expert(g: &Graph, enabled: bool) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: enabled,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds::default(),
                softcap: None,
            },
        )
    }

    fn plan_mla_indexer(g: &Graph, mla_indexer: MlaIndexerFolds) -> FusionPlan {
        plan_fusions(
            g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer,
                softcap: None,
            },
        )
    }

    #[test]
    fn shared_expert_add_tracks_gate_operand_order_and_rejects_bad_live_range() {
        for gate in [false, true] {
            // `a = residual`, `b = dst`: dst_is_a = false.
            let (g, _dst, residual, out) = shared_expert_add_graph(2, 8, gate, false);
            let on = plan_shared_expert(&g, true);
            assert_eq!(on.shared_expert_add.get(&0), Some(&(residual, out)));
            assert!(!on.shared_expert_add_dst_is_a.contains(&0));
            assert!(on.skip.contains(&1));
            assert!(plan_shared_expert(&g, false).shared_expert_add.is_empty());

            // `a = dst`, `b = residual`: dst_is_a = true.
            let (mut g, dst, residual, out) = shared_expert_add_graph(2, 8, gate, false);
            g.ops[1] = Op::Add {
                a: dst,
                b: residual,
                dst: out,
                n: 16,
            };
            let on = plan_shared_expert(&g, true);
            assert_eq!(on.shared_expert_add.get(&0), Some(&(residual, out)));
            assert!(on.shared_expert_add_dst_is_a.contains(&0));

            // A Copy between the op and Add blocks the fold.
            let (g, _, _, _) = shared_expert_add_graph(2, 8, gate, true);
            assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());

            // A later reader of the shared-expert scratch blocks the fold.
            let (mut g, dst, residual, _out) = shared_expert_add_graph(2, 8, gate, false);
            let out2 = g.output(TensorDesc::new(vec![16], DType::F32));
            g.push(Op::Add {
                a: dst,
                b: residual,
                dst: out2,
                n: 16,
            });
            assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());
        }
        // Both Add operands are the shared-expert dst: no residual to name.
        let (mut g, dst, _, out) = shared_expert_add_graph(2, 8, false, false);
        g.ops[1] = Op::Add {
            a: dst,
            b: dst,
            dst: out,
            n: 16,
        };
        assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());

        // A non-Internal shared-expert dst is never folded.
        let (mut g, dst, _, _) = shared_expert_add_graph(2, 8, false, false);
        g.tensors[dst.0 as usize].kind = TensorKind::Output;
        assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());

        // A gate aliasing the Add destination blocks the fold.
        let (mut g, _, _, out) = shared_expert_add_graph(2, 8, true, false);
        if let Op::MoeSharedExpertAdd { gate, .. } = &mut g.ops[0] {
            *gate = Some(out);
        } else {
            panic!("expected MoeSharedExpertAdd");
        }
        assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());

        // A `rows * n` that does not match the Add shape blocks the fold, including overflow.
        let (mut g, _, _, _) = shared_expert_add_graph(2, 8, false, false);
        if let Op::MoeSharedExpertAdd { n, .. } = &mut g.ops[0] {
            *n = 7;
        } else {
            panic!("expected MoeSharedExpertAdd");
        }
        assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());
        let (mut g, _, _, _) = shared_expert_add_graph(2, 8, false, false);
        if let Op::MoeSharedExpertAdd { rows, n, .. } = &mut g.ops[0] {
            *rows = u32::MAX;
            *n = 2;
        } else {
            panic!("expected MoeSharedExpertAdd");
        }
        assert!(plan_shared_expert(&g, true).shared_expert_add.is_empty());
    }

    fn mla_kv_norm_rope_graph(
        rows: u32,
        kv_lora: u32,
        qk_rope: u32,
        cache_dt: DType,
        neox: bool,
    ) -> Graph {
        let key_len = kv_lora + qk_rope;
        let mut g = Graph::new();
        let hn = g.input(TensorDesc::new(vec![rows as usize, 8], DType::F32));
        let wlin = g.weight(TensorDesc::new(vec![key_len as usize, 8], DType::F32));
        let mla_k16 = g.internal(TensorDesc::new(vec![(rows * key_len) as usize], DType::F32));
        let kv_cmpr = g.internal(TensorDesc::new(vec![(rows * kv_lora) as usize], DType::F32));
        let kv_rope = g.internal(TensorDesc::new(vec![(rows * qk_rope) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![kv_lora as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let ff = g.weight(TensorDesc::new(vec![(qk_rope / 2) as usize], DType::F32));
        let cache = g.input(TensorDesc::new(vec![8 * key_len as usize], cache_dt));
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
            freq_factors: Some(ff),
            neox,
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
            pos: 2,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g
    }

    #[test]
    fn mla_kv_norm_rope_fuses_chain_and_rejects_bad_shapes() {
        let all = MlaIndexerFolds {
            mla_kv: true,
            ..Default::default()
        };
        let g = mla_kv_norm_rope_graph(2, 8, 4, DType::F16, false);
        let p = plan_mla_indexer(&g, all);
        let plan = p.mla_kv.get(&2).expect("anchor RmsNorm at index 2");
        assert_eq!(
            (plan.rows, plan.key_len, plan.kv_lora, plan.qk_rope),
            (2, 12, 8, 4)
        );
        assert_eq!(plan.pos, 2);
        assert_eq!(plan.freq_factors, Some(TensorId(7)));
        for j in [1, 3, 4, 5, 6, 7] {
            assert!(p.skip.contains(&j), "skip op {j}");
        }
        assert!(!p.skip.contains(&0) && !p.skip.contains(&2));
        // Hatch off.
        assert!(
            plan_mla_indexer(&g, MlaIndexerFolds::default())
                .mla_kv
                .is_empty()
        );
        // Bad cache dtype.
        assert!(
            plan_mla_indexer(&mla_kv_norm_rope_graph(2, 8, 4, DType::F32, false), all)
                .mla_kv
                .is_empty()
        );
        // Wrong rope mode (NEOX instead of NORM).
        assert!(
            plan_mla_indexer(&mla_kv_norm_rope_graph(2, 8, 4, DType::F16, true), all)
                .mla_kv
                .is_empty()
        );
        // Extra reader after the WriteKv blocks the fold.
        let mut live = g.clone();
        let out = live.output(TensorDesc::new(vec![24], DType::F32));
        live.push(Op::Copy {
            src: TensorId(2),
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 24,
        });
        assert!(plan_mla_indexer(&live, all).mla_kv.is_empty());
        // Mismatched WriteKv row_stride.
        let mut bad = g.clone();
        if let Op::WriteKv { row_stride, .. } = &mut bad.ops[7] {
            *row_stride += 1;
        }
        assert!(plan_mla_indexer(&bad, all).mla_kv.is_empty());
        // Aliasing the rope scratch with kv_cmpr.
        let mut alias = g.clone();
        let kv_cmpr = TensorId(3);
        if let Op::CopyStrided { dst, .. } = &mut alias.ops[4] {
            *dst = kv_cmpr;
        }
        assert!(plan_mla_indexer(&alias, all).mla_kv.is_empty());
        // The real next-layer order rewrites the scratch before any later read: the fold holds.
        let mut next_layer = g.clone();
        let out = next_layer.output(TensorDesc::new(vec![24], DType::F32));
        let hn = TensorId(0);
        let mla_k16 = TensorId(2);
        next_layer.push(Op::Copy {
            src: hn,
            src_off: 0,
            dst: mla_k16,
            dst_off: 0,
            n: 2,
        });
        next_layer.push(Op::Copy {
            src: mla_k16,
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 24,
        });
        assert!(plan_mla_indexer(&next_layer, all).mla_kv.contains_key(&2));
    }

    fn indexer_kv_write_graph(cache_dt: DType, neox: bool) -> Graph {
        let (rows, hd, rd) = (2u32, 8u32, 4u32);
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let ix_k = g.internal(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let b = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let cache = g.input(TensorDesc::new(vec![8 * hd as usize], cache_dt));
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
            neox,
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
            pos: 3,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        g
    }

    #[test]
    fn indexer_kv_write_fuses_layernorm_rope_writekv_and_rejects_bad_cases() {
        let all = MlaIndexerFolds {
            indexer_kv: true,
            ..Default::default()
        };
        let g = indexer_kv_write_graph(DType::F16, true);
        let p = plan_mla_indexer(&g, all);
        let plan = p.indexer_kv.get(&1).expect("anchor LayerNorm at index 1");
        assert_eq!(
            (plan.rows, plan.head_dim, plan.rope_dim, plan.pos),
            (2, 8, 4, 3)
        );
        assert!(p.skip.contains(&2) && p.skip.contains(&3));
        assert!(
            plan_mla_indexer(&g, MlaIndexerFolds::default())
                .indexer_kv
                .is_empty()
        );
        assert!(
            plan_mla_indexer(&indexer_kv_write_graph(DType::F32, true), all)
                .indexer_kv
                .is_empty()
        );
        assert!(
            plan_mla_indexer(&indexer_kv_write_graph(DType::F16, false), all)
                .indexer_kv
                .is_empty()
        );
        // Extra reader of ix_k after WriteKv.
        let mut live = g.clone();
        let out = live.output(TensorDesc::new(vec![16], DType::F32));
        live.push(Op::Copy {
            src: TensorId(1),
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 16,
        });
        assert!(plan_mla_indexer(&live, all).indexer_kv.is_empty());
        // Non-in-place LayerNorm (dst != x).
        let mut inp = g.clone();
        let other = inp.internal(TensorDesc::new(vec![16], DType::F32));
        if let Op::LayerNorm { dst, .. } = &mut inp.ops[1] {
            *dst = other;
        }
        assert!(plan_mla_indexer(&inp, all).indexer_kv.is_empty());
        // The real next-layer order rewrites ix_k before reading it: the fold still plans.
        let mut next_layer = g.clone();
        let out = next_layer.output(TensorDesc::new(vec![16], DType::F32));
        let src = TensorId(0);
        let ix_k = TensorId(1);
        next_layer.push(Op::Copy {
            src,
            src_off: 0,
            dst: ix_k,
            dst_off: 0,
            n: 16,
        });
        next_layer.push(Op::Copy {
            src: ix_k,
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 16,
        });
        assert!(
            plan_mla_indexer(&next_layer, all)
                .indexer_kv
                .contains_key(&1)
        );
        // An indexer head past the kernel's shared staging stays unfused rather than erroring
        // at lowering.
        let (rows, hd, rd, cap) = (2u32, INDEXER_KV_WRITE_MAX_HD + 2, 4u32, 8u32);
        let mut wide = Graph::new();
        let src = wide.input(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let ix_k = wide.internal(TensorDesc::new(vec![(rows * hd) as usize], DType::F32));
        let w = wide.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let b = wide.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        let pos = wide.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let cache = wide.input(TensorDesc::new(vec![(cap * hd) as usize], DType::F16));
        wide.push(Op::Copy {
            src,
            src_off: 0,
            dst: ix_k,
            dst_off: 0,
            n: rows * hd,
        });
        wide.push(Op::LayerNorm {
            x: ix_k,
            weight: w,
            bias: b,
            dst: ix_k,
            rows,
            dim: hd,
            eps: 1e-6,
        });
        wide.push(Op::Rope {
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
        wide.push(Op::WriteKv {
            src: ix_k,
            cache,
            rows,
            row_stride: hd,
            pos: 3,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        assert!(plan_mla_indexer(&wide, all).indexer_kv.is_empty());
    }

    fn rope_gain_graph(neox: bool) -> Graph {
        let (rows, nh, hd, rd) = (2u32, 3u32, 8u32, 4u32);
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![(rows * nh * hd) as usize], DType::F32));
        let ix_q = g.internal(TensorDesc::new(vec![(rows * nh * hd) as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
        let gain = g.weight(TensorDesc::new(vec![hd as usize], DType::F32));
        g.push(Op::Copy {
            src,
            src_off: 0,
            dst: ix_q,
            dst_off: 0,
            n: rows * nh * hd,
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
            neox,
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
        g
    }

    #[test]
    fn rope_gain_fuses_in_place_rope_mulvec_and_rejects_bad_cases() {
        let all = MlaIndexerFolds {
            rope_gain: true,
            ..Default::default()
        };
        let g = rope_gain_graph(true);
        let p = plan_mla_indexer(&g, all);
        assert_eq!(p.rope_gain.get(&1), Some(&2));
        assert!(p.skip.contains(&2));
        assert!(
            plan_mla_indexer(&g, MlaIndexerFolds::default())
                .rope_gain
                .is_empty()
        );
        // Wrong rope mode.
        assert!(
            plan_mla_indexer(&rope_gain_graph(false), all)
                .rope_gain
                .is_empty()
        );
        // Mismatched rows.
        let mut bad = g.clone();
        if let Op::MulVec { rows, .. } = &mut bad.ops[2] {
            *rows += 1;
        }
        assert!(plan_mla_indexer(&bad, all).rope_gain.is_empty());
        // Non-in-place Rope (x != dst).
        let mut out_of_place = g.clone();
        let dst = out_of_place.internal(TensorDesc::new(vec![48], DType::F32));
        if let Op::Rope { dst: d, .. } = &mut out_of_place.ops[1] {
            *d = dst;
        }
        assert!(plan_mla_indexer(&out_of_place, all).rope_gain.is_empty());
        // A downstream reader of `dst` (the real emit's LightningIndexer reads ix_q next) does
        // not block the fold: the fused op writes the same tensor the MulVec would have.
        let mut live = g.clone();
        let out = live.output(TensorDesc::new(vec![48], DType::F32));
        live.push(Op::Copy {
            src: TensorId(1),
            src_off: 0,
            dst: out,
            dst_off: 0,
            n: 48,
        });
        let p = plan_mla_indexer(&live, all);
        assert_eq!(p.rope_gain.get(&1), Some(&2));
        assert!(p.skip.contains(&2));
    }

    fn indexer_mask_graph() -> Graph {
        let (rows, kv_len, nh, hd, top_k) = (2u32, 6u32, 2u32, 8u32, 3u32);
        let mut g = Graph::new();
        let q = g.input(TensorDesc::new(vec![(rows * nh * hd) as usize], DType::F32));
        let k_cache = g.input(TensorDesc::new(vec![(8 * hd) as usize], DType::F16));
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
            pos: 0,
            select_tail: false,
        });
        g
    }

    #[test]
    fn indexer_topk_mask_fuses_adjacent_pair_and_rejects_mismatch() {
        let all = MlaIndexerFolds {
            indexer_mask: true,
            ..Default::default()
        };
        let g = indexer_mask_graph();
        let p = plan_mla_indexer(&g, all);
        assert_eq!(p.indexer_mask.get(&0), Some(&1));
        assert!(p.skip.contains(&1));
        assert!(
            plan_mla_indexer(&g, MlaIndexerFolds::default())
                .indexer_mask
                .is_empty()
        );
        // Mismatched block_ratio.
        let mut bad = g.clone();
        if let Op::TopkMask { block_ratio, .. } = &mut bad.ops[1] {
            *block_ratio = 4;
        }
        assert!(plan_mla_indexer(&bad, all).indexer_mask.is_empty());
        // Mismatched top_k.
        let mut bad = g.clone();
        if let Op::TopkMask { top_k, .. } = &mut bad.ops[1] {
            *top_k -= 1;
        }
        assert!(plan_mla_indexer(&bad, all).indexer_mask.is_empty());
        // Mismatched rows.
        let mut bad = g.clone();
        if let Op::TopkMask { rows, .. } = &mut bad.ops[1] {
            *rows += 1;
        }
        assert!(plan_mla_indexer(&bad, all).indexer_mask.is_empty());
        // Non-adjacent (an op between them).
        let mut gap = g.clone();
        let tmp = gap.internal(TensorDesc::new(vec![6], DType::F32));
        let q = TensorId(0);
        gap.ops.insert(
            1,
            Op::Copy {
                src: q,
                src_off: 0,
                dst: tmp,
                dst_off: 0,
                n: 6,
            },
        );
        assert!(plan_mla_indexer(&gap, all).indexer_mask.is_empty());
        // Bad index dtype.
        let mut dt = g.clone();
        dt.tensors[3].desc.dtype = DType::F32;
        assert!(plan_mla_indexer(&dt, all).indexer_mask.is_empty());

        // Block-sparse TopkMask (`block_ratio > 1`) with matching block count fuses for both
        // `select_tail = false` and `select_tail = true`.
        for select_tail in [false, true] {
            let mut bs = g.clone();
            if let Op::TopkMask {
                kv_len,
                block_ratio,
                select_tail: st,
                ..
            } = &mut bs.ops[1]
            {
                *block_ratio = 4;
                *kv_len = 8 * 4 + 3;
                *st = select_tail;
            }
            let p = plan_mla_indexer(&bs, all);
            assert_eq!(p.indexer_mask.get(&0), Some(&1));
            assert!(p.skip.contains(&1));
        }
    }
    #[test]
    fn rope_gain_rejects_gain_vec_aliasing_its_destination() {
        let (rows, nh, hd, rd) = (2u32, 3u32, 8u32, 4u32);
        let n = (rows * nh * hd) as usize;
        let mut g = Graph::new();
        let src = g.input(TensorDesc::new(vec![n], DType::F32));
        let ix_q = g.internal(TensorDesc::new(vec![n], DType::F32));
        let pos = g.input(TensorDesc::new(vec![rows as usize], DType::I32));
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
            vec: ix_q,
            dst: ix_q,
            rows: rows * nh,
            n: hd,
        });
        let plan = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds {
                    rope_gain: true,
                    ..Default::default()
                },
                softcap: None,
            },
        );
        assert!(plan.rope_gain.is_empty());
    }

    #[test]
    fn mla_kv_norm_rope_rejects_kv_cmpr_aliasing_linear_out() {
        let (rows, kv_lora, qk_rope) = (2u32, 8u32, 4u32);
        let key_len = kv_lora + qk_rope;
        let r = rows as usize;
        let mut g = Graph::new();
        let hn = g.input(TensorDesc::new(vec![r * 8], DType::F32));
        let wlin = g.weight(TensorDesc::new(vec![key_len as usize, 8], DType::F16));
        let a = g.internal(TensorDesc::new(vec![r * key_len as usize], DType::F32));
        let c = g.internal(TensorDesc::new(vec![r * qk_rope as usize], DType::F32));
        let w = g.weight(TensorDesc::new(vec![kv_lora as usize], DType::F32));
        let pos = g.input(TensorDesc::new(vec![r], DType::I32));
        let cache = g.input(TensorDesc::new(vec![4 * key_len as usize], DType::F16));
        g.push(Op::Linear {
            x: hn,
            weight: wlin,
            dst: a,
            m: rows,
            in_f: 8,
            out_f: key_len,
            w_off: 0,
        });
        g.push(Op::CopyStrided {
            src: a,
            src_off: 0,
            src_stride: key_len,
            dst: a,
            dst_off: 0,
            dst_stride: kv_lora,
            rows,
            n: kv_lora,
        });
        g.push(Op::RmsNorm {
            x: a,
            weight: w,
            dst: a,
            rows,
            dim: kv_lora,
            eps: 1e-6,
        });
        g.push(Op::CopyStrided {
            src: a,
            src_off: 0,
            src_stride: kv_lora,
            dst: a,
            dst_off: 0,
            dst_stride: key_len,
            rows,
            n: kv_lora,
        });
        g.push(Op::CopyStrided {
            src: a,
            src_off: kv_lora,
            src_stride: key_len,
            dst: c,
            dst_off: 0,
            dst_stride: qk_rope,
            rows,
            n: qk_rope,
        });
        g.push(Op::Rope {
            x: c,
            positions: pos,
            dst: c,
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
            src: c,
            src_off: 0,
            src_stride: qk_rope,
            dst: a,
            dst_off: kv_lora,
            dst_stride: key_len,
            rows,
            n: qk_rope,
        });
        g.push(Op::WriteKv {
            src: a,
            cache,
            rows,
            row_stride: key_len,
            pos: 0,
            src_off: 0,
            src_stride: 0,
            bias: None,
        });
        let plan = plan_fusions(
            &g,
            &FusionCfg {
                linear_add: None,
                kv_write: None,
                add_rms_norm: false,
                moe_add: false,
                shared_expert_add: false,
                rmsnorm_act_quant: false,
                mla_indexer: MlaIndexerFolds {
                    mla_kv: true,
                    ..Default::default()
                },
                softcap: None,
            },
        );
        assert!(plan.mla_kv.is_empty());
    }

    #[test]
    fn indexer_mask_rejects_mask_dst_aliasing_an_indexer_input() {
        let (rows, kv_len, nh, hd, top_k, cap) = (2u32, 6u32, 2u32, 8u32, 3u32, 8u32);
        let build = |mask_is: u8| -> Graph {
            let mut g = Graph::new();
            let q = g.input(TensorDesc::new(vec![(rows * nh * hd) as usize], DType::F32));
            let k_cache = g.input(TensorDesc::new(vec![(cap * hd) as usize], DType::F32));
            let weights = g.input(TensorDesc::new(vec![(rows * nh) as usize], DType::F32));
            let topk = g.internal(TensorDesc::new(vec![(rows * top_k) as usize], DType::I32));
            let mask_dst = match mask_is {
                0 => q,
                1 => k_cache,
                _ => weights,
            };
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
                dst: mask_dst,
                rows,
                kv_len,
                top_k,
                block_ratio: 1,
                pos: 0,
                select_tail: false,
            });
            g
        };
        for mask_is in [0u8, 1, 2] {
            let g = build(mask_is);
            let plan = plan_fusions(
                &g,
                &FusionCfg {
                    linear_add: None,
                    kv_write: None,
                    add_rms_norm: false,
                    moe_add: false,
                    shared_expert_add: false,
                    rmsnorm_act_quant: false,
                    mla_indexer: MlaIndexerFolds {
                        indexer_mask: true,
                        ..Default::default()
                    },
                    softcap: None,
                },
            );
            assert!(
                plan.indexer_mask.is_empty(),
                "mask_dst alias {mask_is} must not fuse"
            );
        }
    }
}
