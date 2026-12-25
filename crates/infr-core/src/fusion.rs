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
//! 2. **`Rope/QkNormRope → WriteKv`** ([`FusionCfg::kv_write`]) — redirect a fused rope kernel's
//!    f16 K-row write straight into an f16 KV cache, absorbing the standalone `WriteKv`. Skipped
//!    where an SWA ring cache's write would cross the ring's wrap boundary.
//! 3. **`MoeFfn → Add(residual)`** ([`FusionCfg::moe_add`]) — fold the routed FFN's residual add
//!    into its accumulate/scatter epilogue (`dst = residual + moe`), eliding the standalone `Add`.
//! 4. **`Add(a, b) → RmsNorm(add_dst)`** ([`FusionCfg::add_rms_norm`]) — the pre-norm residual add
//!    fused into one `add_rmsnorm` kernel (`norm_dst = rmsnorm(a+b)`, residual `add_dst` kept).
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

/// Which peephole rewrites a backend wants planned, and the per-pattern predicates/hatches.
/// A `None`/`false` field leaves that pattern un-planned (its ops stay split).
pub struct FusionCfg<'a> {
    /// `Linear(m==1) → Add` residual fusion.
    pub linear_add: Option<LinearAddCfg<'a>>,
    /// `Rope/QkNormRope → WriteKv` fusion (f16 cache only; predicate is fixed f16, so a plain flag).
    pub kv_write: bool,
    /// `Add(a, b) → RmsNorm(add_dst)` pre-norm residual-add fusion.
    pub add_rms_norm: bool,
    /// `MoeFfn → Add(residual)` routed-FFN residual epilogue fusion.
    pub moe_add: bool,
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
    /// `Rope`/`QkNormRope` op idx → (KV cache tensor, write row). The absorbed `WriteKv` is at
    /// `idx + 1`.
    pub kv_write: HashMap<usize, (TensorId, usize)>,
    /// `Add(a, b)` op idx → absorbed `RmsNorm` op idx. The absorbed `RmsNorm` is at `idx + 1`.
    pub add_rms_norm: HashMap<usize, usize>,
    /// `MoeFfn` op idx → (residual operand, final `Add` dst). The absorbed `Add` is at `idx + 1`.
    pub moe_add: HashMap<usize, (TensorId, TensorId)>,
    /// `MoeFfn` op indices in [`Self::moe_add`] whose absorbed `Add` had the `MoeFfn`'s `dst` as
    /// operand `a` (`moe_out + residual`); absent means operand `b` (`residual + moe_out`).
    pub moe_add_dst_is_a: HashSet<usize>,
    /// Op indices the executor elides (absorbed `Add`s, `WriteKv`s and `RmsNorm`s).
    pub skip: HashSet<usize>,
}

/// Plan the peephole fusions `cfg` enables over `graph`. Pure host logic over the IR — no device
/// types, and (since the config campaign) no environment: each pattern's escape hatch arrives
/// as the `enabled` flag its backend read off its own `Config`.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn plan_fusions(graph: &Graph, cfg: &FusionCfg) -> FusionPlan {
    let mut plan = FusionPlan::default();
    if cfg.kv_write {
        plan_kv_write(graph, &mut plan);
    }
    if let Some(c) = cfg.linear_add.as_ref().filter(|c| c.enabled) {
        plan_linear_add(graph, c, &mut plan);
    }
    if cfg.moe_add {
        plan_moe_add(graph, &mut plan);
    }
    if cfg.add_rms_norm {
        plan_add_rms_norm(graph, &mut plan);
    }
    plan
}

/// `Linear(m >= 1, Internal dst, covered weight) → Add(residual)`: fold the following residual
/// `Add` into the matmul epilogue (`m == 1` only unless `cfg.allow_prefill`). Only the IMMEDIATELY
/// following op fuses (the seam emits the pair adjacent for non-gemma models; gemma's sandwich
/// norm sits between and correctly blocks it).
fn plan_linear_add(graph: &Graph, cfg: &LinearAddCfg, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::Linear {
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
        // Live-range bound (see module docs): the Linear's `dst` must be consumed ONLY by this Add
        // before it is next rewritten — eliding the standalone write is unsafe if anything else
        // reads the un-added projection (the `dst` scratch may be recycled by a later layer).
        if !dst_only_read_by_next(graph, i + 2, *dst) {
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
fn plan_moe_add(graph: &Graph, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Op::MoeFfn { dst, .. } = op else {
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
        if !dst_only_read_by_next(graph, i + 2, *dst) {
            continue;
        }
        plan.moe_add.insert(i, (residual, *add_dst));
        if dst_is_a {
            plan.moe_add_dst_is_a.insert(i);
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
        if plan.skip.contains(&i) || plan.skip.contains(&(i + 1)) {
            continue;
        }
        let Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        } = op
        else {
            continue;
        };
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

/// `Rope`/`QkNormRope(Internal f16 dst) → WriteKv(f16 cache)`: redirect the fused rope kernel's f16
/// K-row write straight into the KV cache, absorbing the standalone `WriteKv`.
fn plan_kv_write(graph: &Graph, plan: &mut FusionPlan) {
    for (i, op) in graph.ops.iter().enumerate() {
        // QkNormRope (qwen/gemma) or f16-out Rope (llama) — both write the f16 K row the peephole
        // can redirect straight into the KV cache.
        let (Op::QkNormRope { dst: kxx, .. } | Op::Rope { dst: kxx, .. }) = op else {
            continue;
        };
        // Only fuse an Internal (scratch) dst (we redirect the write into the KV cache). The output
        // must be f16 (the shader casts f32→f16); WriteKv of an f16 src is a plain copy.
        if !matches!(graph.tensors[kxx.0 as usize].kind, TensorKind::Internal) {
            continue;
        }
        if !matches!(graph.desc(*kxx).dtype, DType::F16) {
            continue;
        }
        let Some(Op::WriteKv {
            src,
            cache,
            pos,
            rows,
            row_stride,
        }) = graph.ops.get(i + 1)
        else {
            continue;
        };
        // A Q8_0 cache needs a real quantizing WriteKv (store_q8), so DON'T fuse the f16 rope write
        // into it — leave the standalone WriteKv to run.
        if src == kxx && matches!(graph.desc(*cache).dtype, DType::F16) {
            // SWA ring cache (row capacity < full context): the write row is pos % cap_rows. The
            // fused rope kernels write `rows` CONTIGUOUS rows from out_base, so a batched prefill
            // write that would cross the ring's wrap boundary can't fuse — leave the standalone
            // WriteKv, whose lowering splits the write at the wrap. Decode (rows == 1) always fuses;
            // a full-context cache never wraps (pos < cap_rows).
            let cap_rows = graph.desc(*cache).numel() / (*row_stride as usize).max(1);
            let pos_r = if cap_rows > 0 {
                *pos as usize % cap_rows
            } else {
                *pos as usize
            };
            if cap_rows == 0 || pos_r + *rows as usize <= cap_rows {
                plan.kv_write.insert(i, (*cache, pos_r));
                plan.skip.insert(i + 1);
            }
        }
    }
}

/// Live-range check: from op index `start`, is `dst` read by NOTHING before it is next rewritten?
/// Returns `true` if `dst` is dead until its next write (or graph end) — the fold is safe.
fn dst_only_read_by_next(graph: &Graph, start: usize, dst: TensorId) -> bool {
    for op in graph.ops.iter().skip(start) {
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
                    kv_write: false,
                    add_rms_norm: false,
                    moe_add: false,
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
                kv_write: false,
                add_rms_norm: false,
                moe_add: false,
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
                kv_write: false,
                add_rms_norm: false,
                moe_add: false,
            },
        );
        assert_eq!(with_prefill.linear_add.get(&0), Some(&(res, out)));
        assert!(!with_prefill.linear_add_dst_is_a.contains(&0));
        assert!(with_prefill.skip.contains(&1));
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
                kv_write: false,
                add_rms_norm: enabled,
                moe_add: false,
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
            down_scale: None,
            fused_gate_up: false,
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
                kv_write: false,
                add_rms_norm: false,
                moe_add: enabled,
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
            down_scale: None,
            fused_gate_up: false,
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
            kv_write: false,
            add_rms_norm: false,
            moe_add: false,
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
}
