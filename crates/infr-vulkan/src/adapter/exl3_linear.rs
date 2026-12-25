//! `Op::Linear` on an EXL3 trellis weight : the middle op of the graph `Hadamard(forward, suh)`,
//! `Linear`, `Hadamard(inverse, svh / HADAMARD_BLOCK)`, so `x` is already rotated and `dst` stays
//! in the rotated basis. One row runs the trellis GEMV, `2..=EXL3_MROW_MAX` rows run the multi-row
//! trellis GEMV (`exl3_mmv_mrow`), and larger batches dequantize the trellis once into a scratch
//! `W_hat` and take the f16 GEMM the weight would take as an F16 one.

use super::*;

/// Check that every `Linear` on an EXL3 trellis weight of `graph` sits between the rotations of the
/// native graph shape: the op before it the forward `Hadamard` that writes its `x`, the op after it
/// the inverse `Hadamard` that reads its `dst`. This backend computes the product with the
/// rotated `W_hat` alone, so a trellis `Linear` a builder emitted without them (an architecture or
/// a path the native graph does not wrap) would silently compute in the wrong basis. Run by
/// `compile`, which every graph of this backend passes through.
pub(super) fn check_rotated(graph: &Graph) -> Result<()> {
    for (i, op) in graph.ops.iter().enumerate() {
        let Op::Linear { x, weight, dst, .. } = op else {
            continue;
        };
        if graph.desc(*weight).dtype != infr_core::DType::Exl3 {
            continue;
        }
        let before = i.checked_sub(1).and_then(|j| graph.ops.get(j));
        let rotated = matches!(
            (before, graph.ops.get(i + 1)),
            (
                Some(Op::Hadamard { dst: fwd, inverse: false, .. }),
                Some(Op::Hadamard { x: inv, inverse: true, .. }),
            ) if fwd == x && inv == dst
        );
        if !rotated {
            return Err(be(format!(
                "vulkan adapter: an EXL3 trellis weight is read by a Linear (op {i}) outside its \
                 rotations: this architecture's or path's graph is not one the native EXL3 path \
                 wraps; run the model on the CPU backend, or set `exl3.native` \
                 to false"
            )));
        }
    }
    Ok(())
}

/// A decode projection whose two rotations (and optional trailing residual `Op::Add`) the GEMV
/// folds in: the tensors the fused kernels read and write in place of the `Hadamard`, `Linear`,
/// `Hadamard` (and optional `Add`) ops' intermediate ones.
#[derive(Clone, Copy)]
pub(super) struct RotatedGemv {
    /// The un-rotated activation (the forward `Hadamard`'s `x`).
    pub x: TensorId,
    /// The forward rotation's signs.
    pub suh: TensorId,
    /// The inverse rotation's signs, with the normalization folded in.
    pub svh: TensorId,
    /// Optional residual tensor added in `exl3_reduce_had_res` when a trailing `Op::Add` folds
    /// into the projection.
    pub res: Option<TensorId>,
    /// What the projection writes (the inverse `Hadamard`'s `dst`, or the folded `Add`'s `dst`).
    pub dst: TensorId,
}

/// What an op is to the fused decode projection of a trellis `Linear`.
pub(super) enum Fold {
    /// One of the two `Hadamard` ops (or the trailing residual `Add`): the fused `Linear` does its
    /// work.
    Skip,
    /// The `Linear` itself, which runs the whole sequence.
    Linear(RotatedGemv),
}

/// The width of the block the fused kernels rotate (`infr_gguf::exl3::HADAMARD_BLOCK`).
const ROTATION_BLOCK: u32 = infr_gguf::exl3::HADAMARD_BLOCK as u32;

/// Whether the op at `op_idx` is part of a decode projection the fused kernels take: `fuse_had`
/// (`exl3_mmv.fuse_had`) is on, a trellis `Linear` of one row (`m == 1`) sits between its
/// rotations, each of one row and one 128-wide block that passes the host geometry check, and the
/// rotated tensors `x_hat` and `y_hat` are internal and read by nothing else, since the fused
/// kernels write neither. When `fuse_add` (`kernels.vulkan.fuse_add`) is also on and the op
/// immediately after the inverse `Hadamard` is a single-consumer residual `Op::Add` over `out_f`
/// elements, that `Add` folds into `exl3_reduce_had_res` as well.
pub(super) fn fold_of(
    graph: &Graph,
    op_idx: usize,
    fuse_had: bool,
    fuse_add: bool,
) -> Option<Fold> {
    if !fuse_had {
        return None;
    }
    match graph.ops.get(op_idx)? {
        Op::Linear { .. } => rotated_gemv(graph, op_idx, fuse_add).map(Fold::Linear),
        Op::Hadamard { inverse: false, .. } => {
            rotated_gemv(graph, op_idx + 1, fuse_add).map(|_| Fold::Skip)
        }
        Op::Hadamard { inverse: true, .. } => {
            rotated_gemv(graph, op_idx.checked_sub(1)?, fuse_add).map(|_| Fold::Skip)
        }
        Op::Add { .. } => op_idx
            .checked_sub(2)
            .and_then(|lin| rotated_gemv(graph, lin, fuse_add))
            .filter(|r| r.res.is_some())
            .map(|_| Fold::Skip),
        _ => None,
    }
}

/// Whether `t` is `TensorKind::Internal` and not read by any op from `from` onwards before being
/// written again.
fn is_dead_internal_after(graph: &Graph, from: usize, t: TensorId) -> bool {
    if graph.tensors[t.0 as usize].kind != TensorKind::Internal {
        return false;
    }
    for op in &graph.ops[from..] {
        let (reads, writes) = op.io();
        if reads.contains(&t) {
            return false;
        }
        if writes.contains(&t) {
            break;
        }
    }
    true
}

fn rotated_gemv(graph: &Graph, linear: usize, fuse_add: bool) -> Option<RotatedGemv> {
    let Op::Linear {
        x: x_hat,
        weight,
        dst: y_hat,
        m: 1,
        in_f,
        out_f,
        w_off: 0,
    } = graph.ops.get(linear)?
    else {
        return None;
    };
    if graph.desc(*weight).dtype != infr_core::DType::Exl3 || x_hat == y_hat {
        return None;
    }
    let Op::Hadamard {
        x,
        signs: suh,
        dst: fwd_dst,
        rows: 1,
        n: n_in,
        block: ROTATION_BLOCK,
        inverse: false,
    } = graph.ops.get(linear.checked_sub(1)?)?
    else {
        return None;
    };
    let Op::Hadamard {
        x: inv_x,
        signs: svh,
        dst,
        rows: 1,
        n: n_out,
        block: ROTATION_BLOCK,
        inverse: true,
    } = graph.ops.get(linear + 1)?
    else {
        return None;
    };
    // The fused GEMV reads `x` while it writes the planes (`y_hat`'s buffer at one plane), so the
    // forward input may not be the GEMV's output.
    if x == y_hat || fwd_dst != x_hat || inv_x != y_hat || n_in != in_f || n_out != out_f {
        return None;
    }
    for at in [linear - 1, linear + 1] {
        infr_core::graph::check_hadamard(graph, &graph.ops[at]).ok()?;
    }
    // `x_hat` and `y_hat` are written by the unfused path alone: nothing after the triple may read
    // either before the op that writes it next, and neither is a tensor the caller reads back.
    for t in [*x_hat, *y_hat] {
        if !is_dead_internal_after(graph, linear + 2, t) {
            return None;
        }
    }
    let mut res = None;
    let mut final_dst = *dst;
    if fuse_add
        && let Some(Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        }) = graph.ops.get(linear + 2)
        && *n == *out_f
        && is_dead_internal_after(graph, linear + 3, *dst)
    {
        let residual = if b == dst && a != dst {
            Some(*a)
        } else if a == dst && b != dst {
            Some(*b)
        } else {
            None
        };
        if let Some(r) = residual {
            // An Internal residual with no write before `linear` would need an arena zero-fill at
            // `linear + 2`, which runs after `linear` — leave such an Add unfused.
            let res_ready = graph.tensors[r.0 as usize].kind != TensorKind::Internal
                || graph.ops[..linear].iter().any(|op| op.io().1.contains(&r));
            if res_ready {
                res = Some(r);
                final_dst = *add_dst;
            }
        }
    }
    Some(RotatedGemv {
        x: *x,
        suh: *suh,
        svh: *svh,
        res,
        dst: final_dst,
    })
}

/// The buffers of a [`RotatedGemv`].
pub(super) struct RotatedBufs<'a> {
    pub x: &'a dyn Buffer,
    pub suh: &'a dyn Buffer,
    pub svh: &'a dyn Buffer,
    pub res: Option<&'a dyn Buffer>,
    pub dst: &'a dyn Buffer,
}

/// The packed bit width of a trellis weight `[in_f, out_f]` held in `weight`: the format stores
/// `bits` bits per weight, so the buffer's bytes name it.
fn trellis_bits(weight: &dyn Buffer, in_f: usize, out_f: usize) -> Result<usize> {
    let numel = in_f * out_f;
    let bits = (weight.len_bytes() * 8).checked_div(numel).unwrap_or(0);
    if numel == 0
        || bits * numel != weight.len_bytes() * 8
        || !infr_gguf::exl3::BITS.contains(&bits)
    {
        return Err(be(format!(
            "vulkan adapter: an EXL3 Linear [{in_f}, {out_f}] holds {} trellis bytes, which is \
             no whole bit width of {:?} per weight",
            weight.len_bytes(),
            infr_gguf::exl3::BITS
        )));
    }
    Ok(bits)
}

/// The bytes of the largest `W_hat` any EXL3 `Linear` of `graph` past `EXL3_MROW_MAX` rows
/// dequantizes: the one scratch buffer every such op shares.
fn what_scratch_bytes(graph: &Graph) -> usize {
    graph
        .ops
        .iter()
        .filter_map(|op| match op {
            Op::Linear {
                weight,
                m,
                in_f,
                out_f,
                ..
            } if *m as usize > crate::recorder::EXL3_MROW_MAX
                && graph.desc(*weight).dtype == infr_core::DType::Exl3 =>
            {
                Some(*in_f as usize * *out_f as usize * 2)
            }
            _ => None,
        })
        .max()
        .unwrap_or(0)
}

/// Provision the backend's `W_hat` scratch for `graph`, at compile time, so the allocation can fail
/// before any recording and `execute` only looks the buffer up.
pub(super) fn provision_scratch(be_: &VulkanBackend, graph: &Graph) -> Result<()> {
    match what_scratch_bytes(graph) {
        0 => Ok(()),
        bytes => be_.provision_exl3_scratch(bytes),
    }
}

pub(super) fn exl3_linear(
    call: LinearCall<'_, '_, &dyn Buffer>,
    pool: &mut ScratchPool,
    transient: &mut Vec<Box<dyn Buffer>>,
    mmv_memo: &mut Option<MmvMemo>,
    rotated: Option<RotatedBufs<'_>>,
) -> Result<()> {
    let LinearCall {
        be_,
        graph,
        w: weight,
        w_off,
        xb,
        y,
        m,
        in_f,
        out_f,
        rec,
        ..
    } = call;
    if w_off != 0 {
        return Err(be(
            "vulkan adapter: Linear w_off on an EXL3 weight (no fused EXL3 groups)",
        ));
    }
    let bits = trellis_bits(weight, in_f, out_f)?;
    if m == 1 {
        let splits = rec.exl3_mmv_splits(in_f);
        let partials = if splits > 1 {
            Some(pooled(pool, be_, "exl3_part", splits * out_f * 4)?)
        } else {
            None
        };
        let part = partials.map_or(y, |k| pool[&k].as_ref());
        // The fused kernels write the planes whatever their number, so one plane lands in `y`,
        // the rotated output no other op reads (`rotated_gemv`).
        if let Some(r) = rotated {
            if let Some(res) = r.res {
                return rec.exl3_mmv_rotated_res(
                    weight, r.x, r.suh, part, r.svh, res, r.dst, in_f, out_f, bits, splits,
                );
            }
            return rec.exl3_mmv_rotated(
                weight, r.x, r.suh, part, r.svh, r.dst, in_f, out_f, bits, splits,
            );
        }
        return rec.exl3_mmv(weight, xb, part, y, in_f, out_f, bits, splits);
    }
    if (2..=crate::recorder::EXL3_MROW_MAX).contains(&m) {
        let splits = rec.exl3_mmv_splits(in_f);
        let partials = if splits > 1 {
            Some(pooled(pool, be_, "exl3_part", splits * m * out_f * 4)?)
        } else {
            None
        };
        let part = partials.map_or(y, |k| pool[&k].as_ref());
        return rec.exl3_mmv_mrow(weight, xb, None, part, y, m, in_f, out_f, bits, splits);
    }
    // The scratch is a device-address buffer (the f16 GEMM reads its weight by address), sized for
    // the largest multi-row linear of the graph so every one of them shares it, and provisioned by
    // `compile` (`VulkanBackend::provision_exl3_scratch` says what keeps its use exclusive).
    let what = be_.exl3_scratch(what_scratch_bytes(graph).max(in_f * out_f * 2))?;
    let what = what.as_ref();
    let Some(addr) = what.device_addr() else {
        return Err(be(
            "vulkan adapter: the EXL3 W_hat scratch has no device address",
        ));
    };
    rec.exl3_dequant(weight, what, in_f, out_f, bits)?;
    // The GEMM reads the scratch by address: say so, so the dequantizer orders before it and after it.
    rec.read_by_address(what);
    float_linear(
        LinearCall {
            dt: infr_core::DType::F16,
            w_off: 0,
            ..call.with_weight(addr)
        },
        pool,
        transient,
        mmv_memo,
        be_.tuning().exl3_prefill_coopmat,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::TensorDesc;

    fn f32d(n: usize) -> TensorDesc {
        TensorDesc::new(vec![n], infr_core::DType::F32)
    }

    fn linear(g: &mut Graph, x: TensorId, weight: TensorId, dst: TensorId) {
        g.push(Op::Linear {
            x,
            weight,
            dst,
            m: 1,
            in_f: 128,
            out_f: 128,
            w_off: 0,
        });
    }

    fn hadamard(g: &mut Graph, x: TensorId, signs: TensorId, dst: TensorId, inverse: bool) {
        g.push(Op::Hadamard {
            x,
            signs,
            dst,
            rows: 1,
            n: 128,
            block: 128,
            inverse,
        });
    }

    /// A trellis `Linear` between its rotations passes; a bare one, one whose rotations are another
    /// tensor's, and one with the inverse missing are refused, and a dense `Linear` is none of its
    /// business. Every graph of this backend is checked in `compile`.
    #[test]
    fn a_trellis_linear_outside_its_rotations_is_refused() {
        let build = |wrap: u8, dtype| {
            let mut g = Graph::new();
            let (x, y) = (g.input(f32d(128)), g.output(f32d(128)));
            let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
            let signs = g.weight(f32d(128));
            let w = g.weight(TensorDesc::new(vec![128 * 128], dtype));
            match wrap {
                // Rotated on both sides.
                0 => {
                    hadamard(&mut g, x, signs, xr, false);
                    linear(&mut g, xr, w, yr);
                    hadamard(&mut g, yr, signs, y, true);
                }
                // Bare.
                1 => linear(&mut g, x, w, y),
                // The inverse rotation missing.
                2 => {
                    hadamard(&mut g, x, signs, xr, false);
                    linear(&mut g, xr, w, y);
                }
                // The forward rotation writes another tensor than the Linear reads.
                _ => {
                    hadamard(&mut g, x, signs, yr, false);
                    linear(&mut g, xr, w, yr);
                    hadamard(&mut g, yr, signs, y, true);
                }
            }
            g
        };
        assert!(check_rotated(&build(0, infr_core::DType::Exl3)).is_ok());
        for wrap in 1..=3 {
            let why = check_rotated(&build(wrap, infr_core::DType::Exl3))
                .expect_err("an unrotated trellis Linear")
                .to_string();
            assert!(why.contains("outside its rotations"), "wrap {wrap}: {why}");
            assert!(check_rotated(&build(wrap, infr_core::DType::F16)).is_ok());
        }
    }

    /// `fold_of` folds a plain one-row rotated EXL3 projection when `fuse_had` is true and leaves
    /// all three ops untouched when `fuse_had` is false.
    #[test]
    fn fold_of_respects_fuse_had() {
        let mut g = Graph::new();
        let (x, y) = (g.input(f32d(128)), g.output(f32d(128)));
        let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = g.weight(TensorDesc::new(vec![128 * 128], infr_core::DType::Exl3));
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y, true);

        assert!(matches!(fold_of(&g, 0, true, true), Some(Fold::Skip)));
        assert!(matches!(
            fold_of(&g, 1, true, true),
            Some(Fold::Linear(r)) if r.x == x && r.suh == suh && r.svh == svh && r.res.is_none() && r.dst == y
        ));
        assert!(matches!(fold_of(&g, 2, true, true), Some(Fold::Skip)));

        for op_idx in 0..3 {
            assert!(fold_of(&g, op_idx, false, true).is_none(), "op {op_idx}");
        }
    }

    /// `fold_of` also absorbs a trailing residual `Op::Add` into `exl3_reduce_had_res` when both
    /// `fuse_had` and `fuse_add` are true, and leaves the `Add` alone when `fuse_add` is false.
    #[test]
    fn fold_of_absorbs_trailing_residual_add() {
        let mut g = Graph::new();
        let (x, res, out) = (g.input(f32d(128)), g.input(f32d(128)), g.output(f32d(128)));
        let (xr, yr, y) = (
            g.internal(f32d(128)),
            g.internal(f32d(128)),
            g.internal(f32d(128)),
        );
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = g.weight(TensorDesc::new(vec![128 * 128], infr_core::DType::Exl3));
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y, true);
        g.push(Op::Add {
            a: res,
            b: y,
            dst: out,
            n: 128,
        });

        assert!(matches!(fold_of(&g, 0, true, true), Some(Fold::Skip)));
        assert!(matches!(
            fold_of(&g, 1, true, true),
            Some(Fold::Linear(r)) if r.x == x && r.res == Some(res) && r.dst == out
        ));
        assert!(matches!(fold_of(&g, 2, true, true), Some(Fold::Skip)));
        assert!(matches!(fold_of(&g, 3, true, true), Some(Fold::Skip)));

        // With fuse_add = false, the triple still folds without the Add.
        assert!(matches!(
            fold_of(&g, 1, true, false),
            Some(Fold::Linear(r)) if r.x == x && r.res.is_none() && r.dst == y
        ));
        assert!(fold_of(&g, 3, true, false).is_none());
    }
}
