//! `Op::Linear` on an EXL3 trellis weight : the middle op of the graph `Hadamard(forward, suh)`,
//! `Linear`, `Hadamard(inverse, svh / HADAMARD_BLOCK)`, so `x` is already rotated and `dst` stays
//! in the rotated basis. One row runs the trellis GEMV, `2..=EXL3_MROW_MAX` rows run the multi-row
//! trellis GEMV (`exl3_mmv_mrow`), and larger batches dequantize the trellis once into a scratch
//! `W_hat` and take the route of an f16 `Linear`: the multi-row f16 GEMV up to
//! `GEMV_MROW_M16_ROWS` rows, the f16 GEMM beyond.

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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Fold {
    /// One of the two `Hadamard` ops (or the trailing residual `Add`): the fused `Linear` does its
    /// work.
    Skip,
    /// The `Linear` itself, which runs the whole sequence.
    Linear(RotatedGemv),
}

/// The width of the block the fused kernels rotate (`infr_gguf::exl3::HADAMARD_BLOCK`).
const ROTATION_BLOCK: u32 = infr_gguf::exl3::HADAMARD_BLOCK as u32;

/// Precomputed [`Fold`] decisions for every op of one `Graph`, built once per forward/recording so
/// scratch planning and lowering look a fold up in `O(1)` instead of rescanning the rest of the
/// graph per candidate projection.
pub(in crate::adapter) struct Exl3Folds {
    folds: HashMap<usize, Fold>,
}

impl Exl3Folds {
    /// Plan the folds of `graph` for the two fusion switches. Returns an empty table without
    /// scanning op I/O when `fuse_had` is off or no one-row EXL3 `Linear` exists.
    ///
    /// `add_rms_norm` is the fusion plan's ([`infr_core::fusion::FusionPlan::add_rms_norm`]). An
    /// `Add` it fuses with the `RmsNorm` after it stays out of the projection: absorbed by both,
    /// the add would run a second time and read a `dst` that the projection no longer writes. Such
    /// a pair costs as many dispatches either way, unless the arena then unfuses it
    /// (`unfuse_arena_aliasing_adds`): the add keeps a dispatch of its own.
    pub(in crate::adapter) fn plan(
        graph: &Graph,
        fuse_had: bool,
        fuse_add: bool,
        add_rms_norm: &HashMap<usize, usize>,
    ) -> Self {
        if !fuse_had {
            return Self {
                folds: HashMap::new(),
            };
        }
        let mut candidates: Vec<usize> = Vec::new();
        for (i, op) in graph.ops.iter().enumerate() {
            if let Op::Linear { weight, m: 1, .. } = op
                && graph.desc(*weight).dtype == infr_core::DType::Exl3
            {
                candidates.push(i);
            }
        }
        if candidates.is_empty() {
            return Self {
                folds: HashMap::new(),
            };
        }
        let liveness = TouchLiveness::build(graph, &candidates);
        let mut folds = HashMap::new();
        for lin in candidates {
            let Some(gemv) = rotated_gemv(graph, &liveness, lin, fuse_add, add_rms_norm) else {
                continue;
            };
            folds.insert(lin, Fold::Linear(gemv));
            // `rotated_gemv` verified both rotations sit directly around `lin`.
            folds.insert(lin - 1, Fold::Skip);
            folds.insert(lin + 1, Fold::Skip);
            if gemv.res.is_some() {
                folds.insert(lin + 2, Fold::Skip);
            }
        }
        Self { folds }
    }

    /// What `op_idx` is to its fused decode projection, or `None` when it stays unfused.
    pub(in crate::adapter) fn fold(&self, op_idx: usize) -> Option<Fold> {
        self.folds.get(&op_idx).copied()
    }

    /// `skip` with the ops each fused projection absorbs after its `Linear`, as
    /// [`infr_core::graph::ArenaPlan::verify_absorbed_writes`] takes them. The forward rotation
    /// is left out: nobody writes its `dst`.
    pub(in crate::adapter) fn with_absorbed_writes(
        &self,
        skip: &std::collections::HashSet<usize>,
    ) -> std::collections::HashSet<usize> {
        let mut absorbed = skip.clone();
        for (&lin, fold) in &self.folds {
            if let Fold::Linear(f) = fold {
                absorbed.extend(lin + 1..=lin + 1 + usize::from(f.res.is_some()));
            }
        }
        absorbed
    }
}

/// Liveness queries a fold candidate needs beyond its local four-op window.
trait FoldLiveness {
    /// Whether `t` is `TensorKind::Internal` and not read by any op from `from` onwards before
    /// being written again.
    fn dead_internal_after(&self, from: usize, t: TensorId) -> bool;
    /// Whether any op strictly before `linear` writes `t`.
    fn written_before(&self, linear: usize, t: TensorId) -> bool;
}

const TOUCH_READ: u8 = 1;
const TOUCH_WRITE: u8 = 2;

/// One op that reads and/or writes a tracked tensor.
#[derive(Clone, Copy)]
struct Touch {
    op: usize,
    flags: u8,
}

/// Single-pass touch index over the tensors the fold checks query: each tensor's sorted
/// `(op, read/write)` events and its first write, so every liveness query is a binary search
/// instead of an op scan.
struct TouchLiveness<'a> {
    graph: &'a Graph,
    /// Tensor id → slot in `events`/`first_write`, or `u32::MAX` when untracked.
    slot: Vec<u32>,
    /// Per tracked tensor, ascending op indices touching it, flags merged per op.
    events: Vec<Vec<Touch>>,
    /// Per tracked tensor, the first op index that writes it.
    first_write: Vec<usize>,
}

impl<'a> TouchLiveness<'a> {
    fn build(graph: &'a Graph, candidates: &[usize]) -> Self {
        let mut tracked: Vec<TensorId> = Vec::new();
        for &lin in candidates {
            if let Some(Op::Linear { x, dst, .. }) = graph.ops.get(lin) {
                tracked.push(*x);
                tracked.push(*dst);
            }
            if let Some(Op::Hadamard { dst, .. }) = graph.ops.get(lin + 1) {
                tracked.push(*dst);
            }
            if let Some(Op::Add { a, b, .. }) = graph.ops.get(lin + 2) {
                tracked.push(*a);
                tracked.push(*b);
            }
        }
        tracked.sort_unstable_by_key(|t| t.0);
        tracked.dedup();
        let mut slot = vec![u32::MAX; graph.tensors.len()];
        for (i, t) in tracked.iter().enumerate() {
            slot[t.0 as usize] = i as u32;
        }
        let mut events: Vec<Vec<Touch>> = vec![Vec::new(); tracked.len()];
        let mut first_write = vec![usize::MAX; tracked.len()];
        for (op_idx, op) in graph.ops.iter().enumerate() {
            let (reads, writes) = op.io();
            for &t in &reads {
                Self::record(&slot, &mut events, &mut first_write, t, op_idx, TOUCH_READ);
            }
            for &t in &writes {
                Self::record(&slot, &mut events, &mut first_write, t, op_idx, TOUCH_WRITE);
            }
        }
        Self {
            graph,
            slot,
            events,
            first_write,
        }
    }

    fn record(
        slot: &[u32],
        events: &mut [Vec<Touch>],
        first_write: &mut [usize],
        t: TensorId,
        op_idx: usize,
        flags: u8,
    ) {
        let s = slot[t.0 as usize];
        if s == u32::MAX {
            return;
        }
        let s = s as usize;
        let evs = &mut events[s];
        if let Some(last) = evs.last_mut()
            && last.op == op_idx
        {
            last.flags |= flags;
        } else {
            evs.push(Touch { op: op_idx, flags });
        }
        if flags & TOUCH_WRITE != 0 {
            first_write[s] = first_write[s].min(op_idx);
        }
    }
}

impl FoldLiveness for TouchLiveness<'_> {
    fn dead_internal_after(&self, from: usize, t: TensorId) -> bool {
        if self.graph.tensors[t.0 as usize].kind != TensorKind::Internal {
            return false;
        }
        let s = self.slot[t.0 as usize];
        debug_assert_ne!(
            s,
            u32::MAX,
            "TouchLiveness::dead_internal_after queried an untracked tensor"
        );
        if s == u32::MAX {
            return true;
        }
        let events = &self.events[s as usize];
        let next = events.partition_point(|ev| ev.op < from);
        match events.get(next) {
            Some(ev) => ev.flags & TOUCH_READ == 0,
            None => true,
        }
    }

    fn written_before(&self, linear: usize, t: TensorId) -> bool {
        let s = self.slot[t.0 as usize];
        s != u32::MAX && self.first_write[s as usize] < linear
    }
}

/// Full-scan liveness oracle for the naive [`fold_of`] test reference.
#[cfg(test)]
struct ScanLiveness<'a>(&'a Graph);

#[cfg(test)]
impl FoldLiveness for ScanLiveness<'_> {
    fn dead_internal_after(&self, from: usize, t: TensorId) -> bool {
        let graph = self.0;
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

    fn written_before(&self, linear: usize, t: TensorId) -> bool {
        self.0.ops[..linear].iter().any(|op| op.io().1.contains(&t))
    }
}

/// Naive per-op fold reference, rescanning the graph on every call. Production paths use
/// [`Exl3Folds::plan`]; tests compare its table against this.
#[cfg(test)]
fn fold_of(graph: &Graph, op_idx: usize, fuse_had: bool, fuse_add: bool) -> Option<Fold> {
    if !fuse_had {
        return None;
    }
    let (liveness, none) = (ScanLiveness(graph), HashMap::new());
    match graph.ops.get(op_idx)? {
        Op::Linear { .. } => {
            rotated_gemv(graph, &liveness, op_idx, fuse_add, &none).map(Fold::Linear)
        }
        Op::Hadamard { inverse: false, .. } => {
            rotated_gemv(graph, &liveness, op_idx + 1, fuse_add, &none).map(|_| Fold::Skip)
        }
        Op::Hadamard { inverse: true, .. } => {
            rotated_gemv(graph, &liveness, op_idx.checked_sub(1)?, fuse_add, &none)
                .map(|_| Fold::Skip)
        }
        Op::Add { .. } => op_idx
            .checked_sub(2)
            .and_then(|lin| rotated_gemv(graph, &liveness, lin, fuse_add, &none))
            .filter(|r| r.res.is_some())
            .map(|_| Fold::Skip),
        _ => None,
    }
}

fn rotated_gemv(
    graph: &Graph,
    liveness: &impl FoldLiveness,
    linear: usize,
    fuse_add: bool,
    add_rms_norm: &HashMap<usize, usize>,
) -> Option<RotatedGemv> {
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
    // An `x` that is also the GEMV's output is overwritten by the unfused path: left to it.
    if x == y_hat || fwd_dst != x_hat || inv_x != y_hat || n_in != in_f || n_out != out_f {
        return None;
    }
    for at in [linear - 1, linear + 1] {
        infr_core::graph::check_hadamard(graph, &graph.ops[at]).ok()?;
    }
    // `x_hat` and `y_hat` are written by the unfused path alone: nothing after the triple may read
    // either before the op that writes it next, and neither is a tensor the caller reads back.
    for t in [*x_hat, *y_hat] {
        if !liveness.dead_internal_after(linear + 2, t) {
            return None;
        }
    }
    let mut res = None;
    let mut final_dst = *dst;
    if fuse_add
        && !add_rms_norm.contains_key(&(linear + 2))
        && let Some(Op::Add {
            a,
            b,
            dst: add_dst,
            n,
        }) = graph.ops.get(linear + 2)
        && *n == *out_f
        && liveness.dead_internal_after(linear + 3, *dst)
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
                || liveness.written_before(linear, r);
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
        // The fused kernels write the planes whatever their number. One plane does not go to `y`:
        // the arena may have placed `y` on the `x` they are reading, which the graph reads for the
        // last time at the op before this one. The scratch is booked clear of it.
        let partials = if splits > 1 || rotated.is_some() {
            Some(pooled(pool, be_, "exl3_part", splits * out_f * 4)?)
        } else {
            None
        };
        let part = partials.map_or(y, |k| pool[&k].as_ref());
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
    // the largest linear of the graph that gets here so every one of them shares it, and
    // provisioned by `compile` (`VulkanBackend::provision_exl3_scratch` says what keeps its use
    // exclusive).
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
            ..call.with_weight(QuantWeight {
                addr,
                buffer: Some(what),
            })
        },
        pool,
        mmv_memo,
        be_.tuning().exl3_prefill_coopmat,
    )?;
    // A barrier recorded inside the GEMM forgets the read noted above: note it again, so that the
    // next dequantizer still waits for this one.
    rec.read_by_address(what);
    Ok(())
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

    fn exl3_w(g: &mut Graph) -> TensorId {
        g.weight(TensorDesc::new(vec![128 * 128], infr_core::DType::Exl3))
    }

    /// Compare `Exl3Folds::plan` with the naive `fold_of` reference for every op and selector;
    /// returns whether any op folded.
    fn assert_plan_matches_fold_of(g: &Graph, fuse_had: bool, fuse_add: bool) -> bool {
        let plan = Exl3Folds::plan(g, fuse_had, fuse_add, &HashMap::new());
        let mut any = false;
        for op_idx in 0..g.ops.len() {
            let want = fold_of(g, op_idx, fuse_had, fuse_add);
            let got = plan.fold(op_idx);
            assert_eq!(
                got, want,
                "op {op_idx} (fuse_had={fuse_had}, fuse_add={fuse_add})"
            );
            any |= got.is_some();
        }
        any
    }

    /// The precomputed fold table matches the naive `fold_of` reference across plain, seeded
    /// internal-residual and input-residual projections, in both fusion-selector combinations.
    #[test]
    fn exl3_folds_plan_matches_fold_of_on_foldable_projections() {
        let mut g = Graph::new();
        // Projection 0: plain triple.
        let (x0, y0) = (g.input(f32d(128)), g.output(f32d(128)));
        let (xr0, yr0) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh0, svh0) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w0 = exl3_w(&mut g);
        hadamard(&mut g, x0, suh0, xr0, false);
        linear(&mut g, xr0, w0, yr0);
        hadamard(&mut g, yr0, svh0, y0, true);

        // Projection 1: trailing Add over an Internal residual written before the projection.
        let seed = g.input(f32d(128));
        let res = g.internal(f32d(128));
        g.push(Op::Copy {
            src: seed,
            src_off: 0,
            dst: res,
            dst_off: 0,
            n: 128,
        });
        let x1 = g.input(f32d(128));
        let join1 = g.output(f32d(128));
        let (xr1, yr1, y1i) = (
            g.internal(f32d(128)),
            g.internal(f32d(128)),
            g.internal(f32d(128)),
        );
        let (suh1, svh1) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w1 = exl3_w(&mut g);
        hadamard(&mut g, x1, suh1, xr1, false);
        linear(&mut g, xr1, w1, yr1);
        hadamard(&mut g, yr1, svh1, y1i, true);
        g.push(Op::Add {
            a: res,
            b: y1i,
            dst: join1,
            n: 128,
        });

        // Projection 2: trailing Add over an Input residual.
        let (x2, res_in, out2) = (g.input(f32d(128)), g.input(f32d(128)), g.output(f32d(128)));
        let (xr2, yr2, y2i) = (
            g.internal(f32d(128)),
            g.internal(f32d(128)),
            g.internal(f32d(128)),
        );
        let (suh2, svh2) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w2 = exl3_w(&mut g);
        hadamard(&mut g, x2, suh2, xr2, false);
        linear(&mut g, xr2, w2, yr2);
        hadamard(&mut g, yr2, svh2, y2i, true);
        g.push(Op::Add {
            a: res_in,
            b: y2i,
            dst: out2,
            n: 128,
        });

        assert!(assert_plan_matches_fold_of(&g, true, true));
        assert!(assert_plan_matches_fold_of(&g, true, false));
        assert!(!assert_plan_matches_fold_of(&g, false, true));
        assert!(!assert_plan_matches_fold_of(&g, false, false));

        let folded = Exl3Folds::plan(&g, true, true, &HashMap::new());
        assert!(matches!(folded.fold(0), Some(Fold::Skip)));
        assert!(matches!(
            folded.fold(1),
            Some(Fold::Linear(r))
                if r.x == x0 && r.suh == suh0 && r.svh == svh0 && r.res.is_none() && r.dst == y0
        ));
        assert!(matches!(folded.fold(2), Some(Fold::Skip)));
        assert!(folded.fold(3).is_none());
        assert!(matches!(folded.fold(4), Some(Fold::Skip)));
        assert!(matches!(
            folded.fold(5),
            Some(Fold::Linear(r))
                if r.x == x1 && r.suh == suh1 && r.svh == svh1 && r.res == Some(res) && r.dst == join1
        ));
        assert!(matches!(folded.fold(6), Some(Fold::Skip)));
        assert!(matches!(folded.fold(7), Some(Fold::Skip)));
        assert!(matches!(folded.fold(8), Some(Fold::Skip)));
        assert!(matches!(
            folded.fold(9),
            Some(Fold::Linear(r))
                if r.x == x2 && r.suh == suh2 && r.svh == svh2 && r.res == Some(res_in) && r.dst == out2
        ));
        assert!(matches!(folded.fold(10), Some(Fold::Skip)));
        assert!(matches!(folded.fold(11), Some(Fold::Skip)));

        let no_add = Exl3Folds::plan(&g, true, false, &HashMap::new());
        assert!(matches!(
            no_add.fold(5),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y1i
        ));
        assert!(no_add.fold(7).is_none());
        assert!(matches!(
            no_add.fold(9),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y2i
        ));
        assert!(no_add.fold(11).is_none());

        // A graph with no one-row EXL3 Linear yields an empty table.
        let mut dense = Graph::new();
        let (dx, dy) = (dense.input(f32d(128)), dense.output(f32d(128)));
        let dw = dense.weight(TensorDesc::new(vec![128 * 128], infr_core::DType::F16));
        linear(&mut dense, dx, dw, dy);
        assert!(
            Exl3Folds::plan(&dense, true, true, &HashMap::new())
                .folds
                .is_empty()
        );
        assert!(!assert_plan_matches_fold_of(&dense, true, true));
    }

    /// The precomputed fold table matches the naive `fold_of` reference on every blocked shape:
    /// wrong weight dtype or row count, offset weight, other rotation block, non-internal or
    /// aliased intermediates, later reads, and unfusable trailing Adds.
    #[test]
    fn exl3_folds_plan_matches_fold_of_on_blocked_projections() {
        let exl3 = infr_core::DType::Exl3;
        let rotated = |weight: infr_core::DType, m: u32, w_off: u32, block: u32| {
            let mut g = Graph::new();
            let (x, y) = (g.input(f32d(128)), g.output(f32d(128)));
            let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
            let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
            let w = g.weight(TensorDesc::new(vec![128 * 128], weight));
            g.push(Op::Hadamard {
                x,
                signs: suh,
                dst: xr,
                rows: 1,
                n: 128,
                block,
                inverse: false,
            });
            g.push(Op::Linear {
                x: xr,
                weight: w,
                dst: yr,
                m,
                in_f: 128,
                out_f: 128,
                w_off,
            });
            g.push(Op::Hadamard {
                x: yr,
                signs: svh,
                dst: y,
                rows: 1,
                n: 128,
                block,
                inverse: true,
            });
            g
        };
        for g in [
            rotated(infr_core::DType::F16, 1, 0, 128),
            rotated(exl3, 2, 0, 128),
            rotated(exl3, 1, 1, 128),
            rotated(exl3, 1, 0, 64),
        ] {
            assert!(!assert_plan_matches_fold_of(&g, true, true));
            assert!(!assert_plan_matches_fold_of(&g, true, false));
            assert!(
                Exl3Folds::plan(&g, true, true, &HashMap::new())
                    .folds
                    .is_empty()
            );
        }

        // `x_hat` not Internal.
        let mut g = Graph::new();
        let x = g.input(f32d(128));
        let xr = g.output(f32d(128));
        let (yr, y) = (g.internal(f32d(128)), g.output(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = exl3_w(&mut g);
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y, true);
        assert!(!assert_plan_matches_fold_of(&g, true, true));

        // Forward input aliases the Linear output.
        let mut g = Graph::new();
        let t = g.internal(f32d(128));
        let xr = g.internal(f32d(128));
        let y = g.output(f32d(128));
        let signs = g.weight(f32d(128));
        let w = exl3_w(&mut g);
        hadamard(&mut g, t, signs, xr, false);
        linear(&mut g, xr, w, t);
        hadamard(&mut g, t, signs, y, true);
        assert!(!assert_plan_matches_fold_of(&g, true, true));

        // Later reads of `x_hat` or of `y_hat`.
        for read_x_hat in [true, false] {
            let mut g = Graph::new();
            let (x, y) = (g.input(f32d(128)), g.output(f32d(128)));
            let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
            let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
            let w = exl3_w(&mut g);
            hadamard(&mut g, x, suh, xr, false);
            linear(&mut g, xr, w, yr);
            hadamard(&mut g, yr, svh, y, true);
            let spy = g.internal(f32d(128));
            g.push(Op::Scale {
                x: if read_x_hat { xr } else { yr },
                dst: spy,
                s: 1.0,
                n: 128,
            });
            assert!(!assert_plan_matches_fold_of(&g, true, true));
        }

        // Bare EXL3 Linear without its rotations.
        let mut g = Graph::new();
        let (x, y) = (g.input(f32d(128)), g.output(f32d(128)));
        let w = exl3_w(&mut g);
        linear(&mut g, x, w, y);
        assert!(!assert_plan_matches_fold_of(&g, true, true));

        // Residual Add cases: n != out_f, an unwritten Internal residual, both Add operands equal
        // to the inverse output, and a later read of the inverse output. In each, the Linear still
        // folds without the Add; the Add does not.
        let mut g = Graph::new();
        let (res, x, y, y_inv) = (
            g.input(f32d(128)),
            g.input(f32d(128)),
            g.output(f32d(128)),
            g.internal(f32d(128)),
        );
        let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = exl3_w(&mut g);
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y_inv, true);
        g.push(Op::Add {
            a: res,
            b: y_inv,
            dst: y,
            n: 64,
        });
        assert!(assert_plan_matches_fold_of(&g, true, true));
        let plan = Exl3Folds::plan(&g, true, true, &HashMap::new());
        assert!(matches!(
            plan.fold(1),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y_inv
        ));
        assert!(plan.fold(3).is_none());

        // Unwritten Internal residual.
        let mut g = Graph::new();
        let res = g.internal(f32d(128));
        let (x, y, y_inv) = (
            g.input(f32d(128)),
            g.output(f32d(128)),
            g.internal(f32d(128)),
        );
        let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = exl3_w(&mut g);
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y_inv, true);
        g.push(Op::Add {
            a: res,
            b: y_inv,
            dst: y,
            n: 128,
        });
        assert!(assert_plan_matches_fold_of(&g, true, true));
        let plan = Exl3Folds::plan(&g, true, true, &HashMap::new());
        assert!(matches!(
            plan.fold(1),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y_inv
        ));
        assert!(plan.fold(3).is_none());

        // Both Add operands equal the inverse output.
        let mut g = Graph::new();
        let (x, y, y_inv) = (
            g.input(f32d(128)),
            g.output(f32d(128)),
            g.internal(f32d(128)),
        );
        let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = exl3_w(&mut g);
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y_inv, true);
        g.push(Op::Add {
            a: y_inv,
            b: y_inv,
            dst: y,
            n: 128,
        });
        assert!(assert_plan_matches_fold_of(&g, true, true));
        let plan = Exl3Folds::plan(&g, true, true, &HashMap::new());
        assert!(matches!(
            plan.fold(1),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y_inv
        ));
        assert!(plan.fold(3).is_none());

        // Later read of the inverse output blocks the Add.
        let mut g = Graph::new();
        let (res, x, y, y_inv) = (
            g.input(f32d(128)),
            g.input(f32d(128)),
            g.output(f32d(128)),
            g.internal(f32d(128)),
        );
        let tail = g.output(f32d(128));
        let (xr, yr) = (g.internal(f32d(128)), g.internal(f32d(128)));
        let (suh, svh) = (g.weight(f32d(128)), g.weight(f32d(128)));
        let w = exl3_w(&mut g);
        hadamard(&mut g, x, suh, xr, false);
        linear(&mut g, xr, w, yr);
        hadamard(&mut g, yr, svh, y_inv, true);
        g.push(Op::Add {
            a: res,
            b: y_inv,
            dst: y,
            n: 128,
        });
        g.push(Op::Scale {
            x: y_inv,
            dst: tail,
            s: 1.0,
            n: 128,
        });
        assert!(assert_plan_matches_fold_of(&g, true, true));
        let plan = Exl3Folds::plan(&g, true, true, &HashMap::new());
        assert!(matches!(
            plan.fold(1),
            Some(Fold::Linear(r)) if r.res.is_none() && r.dst == y_inv
        ));
        assert!(plan.fold(3).is_none());
    }
}
