//! The device-free lowering of a graph into the per-rank sharded graph and its segments.

use super::*;

/// Shard state of an ACTIVATION tensor as the lowering forward-propagates through the op list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Shard {
    /// Full dims, identical on every rank (the residual stream, norms' output, logits, and a
    /// row-parallel Linear's output after its immediate segment cut + all-reduce).
    Rep,
    /// Split along its feature dim by `W` (q/k/v/attn = by head; gate/up/act = by intermediate dim;
    /// KV = by head). Each rank holds `feat/W`.
    Sharded,
}

/// Pure (device-free) result of lowering a TP graph: per-rank rewritten graph, segment end
/// indices with each segment's all-reduce boundary (including a trailing row-parallel cut),
/// internal boundaries promoted to `Input` for persistent buffer allocation, and the validated
/// uniform `(bytes, dtype)` of the all-reduce boundaries.
pub(super) struct LoweredTp {
    pub(super) lowered: Graph,
    pub(super) segments: Vec<(usize, Option<TensorId>)>,
    pub(super) promoted_boundary: Vec<TensorId>,
    pub(super) reduce_spec: Option<(usize, DType)>,
}

/// Pure (device-free) TP graph lowering, extracted so every sharding, segmentation, and boundary
/// validation rule is unit-tested on CPU without opening a Vulkan device.
pub(super) fn lower_tp_graph(
    full: &Graph,
    w: usize,
    weight_role: impl Fn(TensorId) -> TpRole,
    is_kv: impl Fn(TensorId) -> bool,
) -> Result<LoweredTp> {
    let n_ops = full.ops.len();

    // ── forward-propagate each tensor's shard state + record dim rewrites ──────────────────
    // Seed: bound tensors take their state from their TpBuffer kind (KV shard ⇒ Sharded, else
    // Rep). Unbound activations get Rep and are refined as ops write them.
    let mut state: HashMap<TensorId, Shard> = HashMap::new();
    for (i, decl) in full.tensors.iter().enumerate() {
        let tid = TensorId(i as u32);
        let s = match decl.kind {
            TensorKind::Input | TensorKind::Weight if is_kv(tid) => Shard::Sharded,
            _ => Shard::Rep,
        };
        state.insert(tid, s);
    }

    // The lowered graph starts as a clone; we rewrite op dims + shrink Sharded scratch decls.
    let mut lowered = full.clone();
    // Boundary tensors (a row-parallel Linear's dst), kept in deterministic first-seen order.
    let mut boundary_set: HashSet<TensorId> = HashSet::new();
    let mut boundary_order: Vec<TensorId> = Vec::new();
    // op indices AFTER which a segment cut + all-reduce happens (the row-parallel Linears).
    let mut cuts: Vec<usize> = Vec::new();

    let wu = w as u32;
    for (i, op) in lowered.ops.iter_mut().enumerate() {
        // Read the branch operands + their input shard states up front (immutable), then take a
        // fresh `&mut *op` for the dim rewrite, then record the output state. Keeping
        // the reads/writes disjoint avoids aliasing `state` while mutating it.
        match op.clone() {
            Op::Linear { x, weight, dst, .. } => {
                let sx = shard_of(&state, x);
                let role = weight_role(weight);
                match role {
                    TpRole::Column => {
                        require(
                            sx == Shard::Rep,
                            i,
                            "column-parallel Linear needs a replicated input",
                        )?;
                        if let Op::Linear {
                            in_f, out_f, w_off, ..
                        } = &mut *op
                        {
                            *out_f = shard_dim(*out_f, wu, i, "column-parallel out_f")?;
                            if *w_off != 0 {
                                require(
                                    *in_f > 0 && (*w_off).is_multiple_of(*in_f),
                                    i,
                                    "column-parallel Linear w_off must be row-aligned (multiple of in_f) under TP",
                                )?;
                                let row_off =
                                    shard_dim(*w_off / *in_f, wu, i, "column-parallel w_off rows")?;
                                *w_off = row_off * *in_f;
                            }
                        }
                        state.insert(dst, Shard::Sharded);
                    }
                    TpRole::Row => {
                        require(
                            sx == Shard::Sharded,
                            i,
                            "row-parallel Linear needs a sharded input",
                        )?;
                        if let Op::Linear { in_f, .. } = &mut *op {
                            *in_f = shard_dim(*in_f, wu, i, "row-parallel in_f")?;
                        }
                        state.insert(dst, Shard::Rep); // Rep AFTER the all-reduce recorded below
                        if boundary_set.insert(dst) {
                            boundary_order.push(dst);
                        }
                        cuts.push(i);
                    }
                    TpRole::Replicated => {
                        require(
                            sx == Shard::Rep,
                            i,
                            "replicated Linear needs a replicated input",
                        )?;
                        state.insert(dst, Shard::Rep);
                    }
                }
            }
            Op::ActQuant { x, dst, .. }
            | Op::RmsNorm { x, dst, .. }
            | Op::RmsNormAdd { x, dst, .. } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "RmsNorm on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            Op::QkNorm { x, dst, .. }
            | Op::QkNormRope { x, dst, .. }
            | Op::Rope { x, dst, .. }
            | Op::GatedRmsNorm { x, dst, .. } => {
                let sx = shard_of(&state, x);
                if sx == Shard::Sharded {
                    shard_n_head(&mut *op, wu, i)?;
                }
                state.insert(dst, sx);
            }
            Op::WriteKv { src, cache, .. } => {
                if shard_of(&state, src) == Shard::Sharded
                    && let Op::WriteKv { row_stride, .. } = &mut *op
                {
                    *row_stride = shard_dim(*row_stride, wu, i, "WriteKv row_stride")?;
                }
                // The cache tensor is a per-rank KV shard (state already Sharded from binding).
                state.insert(cache, Shard::Sharded);
            }
            Op::Attention {
                q,
                dst,
                comp,
                sinks,
                ..
            } => {
                // The compressed cache would need the same per-rank head split as the raw
                // one, which nothing allocates.
                require(
                    comp.is_none(),
                    i,
                    "an Attention compressed segment is unsupported under TP",
                )?;
                let sq = shard_of(&state, q);
                if let Some(sk) = sinks {
                    let want = if sq == Shard::Sharded {
                        TpRole::Column
                    } else {
                        TpRole::Replicated
                    };
                    require(
                        weight_role(sk) == want,
                        i,
                        if sq == Shard::Sharded {
                            "Attention sinks must be column-sharded by head under TP"
                        } else {
                            "replicated Attention sinks must be replicated under TP"
                        },
                    )?;
                }
                if sq == Shard::Sharded
                    && let Op::Attention { n_head, n_kv, .. } = &mut *op
                {
                    *n_head = shard_dim(*n_head, wu, i, "Attention n_head")?;
                    *n_kv = shard_dim(*n_kv, wu, i, "Attention n_kv")?;
                }
                state.insert(dst, sq);
            }
            Op::GatedAct { gate, dst, .. } => {
                let sg = shard_of(&state, gate);
                if sg == Shard::Sharded
                    && let Op::GatedAct { nff, .. } = &mut *op
                {
                    *nff = shard_dim(*nff, wu, i, "GatedAct nff")?;
                }
                state.insert(dst, sg);
            }
            Op::GatedActFused { gu, dst, .. } => {
                let sg = shard_of(&state, gu);
                if sg == Shard::Sharded
                    && let Op::GatedActFused { nff, .. } = &mut *op
                {
                    *nff = shard_dim(*nff, wu, i, "GatedActFused nff")?;
                }
                state.insert(dst, sg);
            }
            Op::AttnTemp { x, dst, .. } => {
                let sx = shard_of(&state, x);
                if sx == Shard::Sharded
                    && let Op::AttnTemp { n, .. } = &mut *op
                {
                    *n = shard_dim(*n, wu, i, "AttnTemp n")?;
                }
                state.insert(dst, sx);
            }
            Op::Add { a, b, dst, .. } => {
                require(
                    shard_of(&state, a) == Shard::Rep && shard_of(&state, b) == Shard::Rep,
                    i,
                    "residual Add on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            Op::CopyStrided { src, dst, .. } => {
                let sx = shard_of(&state, src);
                if sx == Shard::Sharded
                    && let Op::CopyStrided {
                        src_off,
                        src_stride,
                        dst_off,
                        dst_stride,
                        n,
                        ..
                    } = &mut *op
                {
                    *src_off = shard_dim(*src_off, wu, i, "CopyStrided src_off")?;
                    *src_stride = shard_dim(*src_stride, wu, i, "CopyStrided src_stride")?;
                    *dst_off = shard_dim(*dst_off, wu, i, "CopyStrided dst_off")?;
                    *dst_stride = shard_dim(*dst_stride, wu, i, "CopyStrided dst_stride")?;
                    *n = shard_dim(*n, wu, i, "CopyStrided n")?;
                }
                state.insert(dst, sx);
            }
            Op::AddBias { x, dst, .. }
            | Op::Scale { x, dst, .. }
            | Op::MulVec { x, dst, .. }
            | Op::Hadamard { x, dst, .. }
            | Op::HadamardPerm { x, dst, .. }
            | Op::Softcap { x, dst, .. }
            | Op::Softmax { x, dst, .. }
            | Op::Copy { src: x, dst, .. } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "elementwise/copy op on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            // LM-head tail sampling ops (the greedy device argmax / device sample / penalties):
            // the logits they read are Rep (the LM head is replicated), so they run identically
            // on every rank and their id/prob outputs are Rep (the runner reads rank 0's).
            Op::Penalties { x, .. } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "penalties on a sharded tensor is unsupported under TP",
                )?;
            }
            Op::Argmax { x, dst, .. } | Op::Sample { x, dst, .. } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "argmax/sample on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            Op::EbSample {
                x,
                dst_argmax,
                dst_entropy,
                dst_sampled,
                dst_max,
                dst_z,
                ..
            } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "eb-sample on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst_argmax, Shard::Rep);
                state.insert(dst_entropy, Shard::Rep);
                state.insert(dst_sampled, Shard::Rep);
                if let Some(id) = dst_max {
                    state.insert(id, Shard::Rep);
                }
                if let Some(id) = dst_z {
                    state.insert(id, Shard::Rep);
                }
            }
            Op::ExpSparseSoft {
                x,
                table,
                dst,
                dst_dropped,
                ..
            } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "exp-sparse-soft on a sharded tensor is unsupported under TP",
                )?;
                require(
                    weight_role(table) == TpRole::Replicated,
                    i,
                    "ExpSparseSoft table must be replicated under TP",
                )?;
                state.insert(dst, Shard::Rep);
                if let Some(id) = dst_dropped {
                    state.insert(id, Shard::Rep);
                }
            }
            Op::SoftmaxLinear {
                x,
                weight,
                max,
                z,
                dst,
                ..
            } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "softmax-linear on a sharded tensor is unsupported under TP",
                )?;
                require(
                    weight_role(weight) == TpRole::Replicated,
                    i,
                    "SoftmaxLinear weight must be replicated under TP",
                )?;
                require(
                    shard_of(&state, max) == Shard::Rep && shard_of(&state, z) == Shard::Rep,
                    i,
                    "SoftmaxLinear row statistics must be replicated under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            Op::ArgmaxProb {
                x,
                dst_id,
                dst_prob,
                ..
            } => {
                require(
                    shard_of(&state, x) == Shard::Rep,
                    i,
                    "argmax-prob on a sharded tensor is unsupported under TP",
                )?;
                state.insert(dst_id, Shard::Rep);
                state.insert(dst_prob, Shard::Rep);
            }
            Op::EmbedGather {
                ids, table, dst, ..
            } => {
                require(
                    shard_of(&state, ids) == Shard::Rep,
                    i,
                    "EmbedGather ids must be replicated under TP",
                )?;
                require(
                    weight_role(table) == TpRole::Replicated,
                    i,
                    "EmbedGather table must be replicated under TP",
                )?;
                state.insert(dst, Shard::Rep);
            }
            other => {
                return Err(be(format!(
                    "tp: op {i} ({}) is not supported by tensor parallelism (dense attention \
                     models only — MoE / DeltaNet / conv are rejected)",
                    other.kind()
                )));
            }
        }
    }

    let segments = segment_specs(&lowered, &cuts, n_ops);
    let promoted_replicated =
        collect_cross_cut_replicated_scratch(&lowered, &state, &boundary_set, &segments);
    let promoted_boundary = resize_sharded_decls(
        &mut lowered,
        &state,
        &boundary_set,
        &promoted_replicated,
        w,
        &weight_role,
        &is_kv,
    )?;
    let bounds: Vec<usize> = segments.iter().map(|&(hi, _)| hi).collect();
    crate::multi::refuse_scratch_across_cuts(&lowered, &bounds, "INFR_TENSOR_PARALLEL")?;
    let reduce_spec = boundary_reduce_spec(&lowered, &boundary_order)?;

    Ok(LoweredTp {
        lowered,
        segments,
        promoted_boundary,
        reduce_spec,
    })
}

/// Collect any replicated `Internal` tensor written before a segment cut and read after it before
/// being overwritten (e.g. `hidden` when `Op::EmbedGather` materializes it as `Internal`). These
/// are promoted to persistent per-rank `Input` buffers alongside the all-reduced boundaries, but
/// need no all-reduce because every rank holds the identical value. Sharded `Internal` tensors are
/// intentionally left unpromoted so `refuse_scratch_across_cuts` still rejects them.
fn collect_cross_cut_replicated_scratch(
    lowered: &Graph,
    state: &HashMap<TensorId, Shard>,
    boundary_set: &HashSet<TensorId>,
    segments: &[(usize, Option<TensorId>)],
) -> HashSet<TensorId> {
    let mut earlier: HashSet<TensorId> = HashSet::new();
    let mut promoted: HashSet<TensorId> = HashSet::new();
    let mut lo = 0usize;
    for &(hi, _) in segments {
        let mut here: HashSet<TensorId> = HashSet::new();
        for op in &lowered.ops[lo..hi] {
            let (reads, writes) = op.io();
            for t in reads {
                if lowered.tensors[t.0 as usize].kind == TensorKind::Internal
                    && !here.contains(&t)
                    && earlier.contains(&t)
                    && !boundary_set.contains(&t)
                    && shard_of(state, t) == Shard::Rep
                {
                    promoted.insert(t);
                }
            }
            here.extend(writes);
        }
        earlier.extend(here);
        lo = hi;
    }
    promoted
}

/// Shrink the decls of the sharded scratch, weight and KV tensors to one rank's share, and promote
/// each internal boundary (and cross-cut replicated scratch) to `Input`; returns the promoted ones.
fn resize_sharded_decls(
    lowered: &mut Graph,
    state: &HashMap<TensorId, Shard>,
    boundary_set: &HashSet<TensorId>,
    promoted_replicated: &HashSet<TensorId>,
    w: usize,
    weight_role: &impl Fn(TensorId) -> TpRole,
    is_kv: &impl Fn(TensorId) -> bool,
) -> Result<Vec<TensorId>> {
    // ── resize sharded scratch + weight + KV decls, promote Internal boundaries to Input ─────
    // A sharded scratch tensor's buffer is `numel/W` (the rank's feature slice); a column/row
    // weight's bound buffer is `numel/W` (the rank's weight slice); a per-rank KV shard's bound
    // buffer is `numel/W` (the rank's heads' KV — `alloc(KvCache)` splits `bytes/W`). Shrink all
    // three decls to match the buffers the binder/backend actually provide, so the sub-backend's
    // size math agrees AND any KV-capacity/overflow guard reading `desc.numel()`/`row_stride`
    // sees the true per-rank capacity (not W× it).
    let mut promoted_boundary = Vec::new();
    for (i, decl) in lowered.tensors.iter_mut().enumerate() {
        let tid = TensorId(i as u32);
        if boundary_set.contains(&tid) {
            match decl.kind {
                TensorKind::Internal => {
                    // An internal boundary crosses segment/execute boundaries and is written by
                    // the all-reduce, so promote it to Input and supply per-rank persistent
                    // buffers in `prepare`.
                    decl.kind = TensorKind::Input;
                    promoted_boundary.push(tid);
                }
                TensorKind::Input | TensorKind::Output => {
                    // Caller-bound tensor (e.g. a trailing row-parallel Linear writing directly
                    // to a graph Output): keep its kind so `execute` writes and all-reduces the
                    // caller's bound Replica buffer in place instead of shadowing it.
                }
                TensorKind::Weight => {
                    return Err(be(format!(
                        "tp: row-parallel boundary tensor {i} cannot have TensorKind::Weight"
                    )));
                }
            }
            continue;
        }
        if promoted_replicated.contains(&tid) {
            decl.kind = TensorKind::Input;
            promoted_boundary.push(tid);
            continue;
        }
        let sharded_weight = decl.kind == TensorKind::Weight
            && matches!(weight_role(tid), TpRole::Column | TpRole::Row);
        let sharded_scratch =
            decl.kind == TensorKind::Internal && state.get(&tid) == Some(&Shard::Sharded);
        // A per-rank KV shard (bound TpBuffer of kind Kv) — its decl was left full-width.
        let sharded_kv = is_kv(tid);
        if sharded_weight || sharded_scratch || sharded_kv {
            let n = decl.desc.numel();
            if !n.is_multiple_of(w) {
                return Err(be(format!(
                    "tp: sharded tensor {i} numel={n} not divisible by world {w}"
                )));
            }
            decl.desc = TensorDesc::new(vec![n / w], decl.desc.dtype);
        }
    }
    Ok(promoted_boundary)
}

/// Each segment's end index and the boundary to all-reduce after it, with a cut after every op
/// in `cuts`.
fn segment_specs(lowered: &Graph, cuts: &[usize], n_ops: usize) -> Vec<(usize, Option<TensorId>)> {
    // ── build segments (cut AFTER every row-parallel Linear, including a trailing one) ───────
    let mut segments: Vec<(usize, Option<TensorId>)> = Vec::with_capacity(cuts.len() + 1);
    for &c in cuts {
        let dst = match &lowered.ops[c] {
            Op::Linear { dst, .. } => *dst,
            other => unreachable!("cut op {c} must be Linear, got {}", other.kind()),
        };
        segments.push((c + 1, Some(dst)));
    }
    if segments.last().map(|&(hi, _)| hi) != Some(n_ops) {
        segments.push((n_ops, None));
    }
    segments
}

/// The one `(bytes, dtype)` every boundary in `boundary_order` shares, or `None` without one.
fn boundary_reduce_spec(
    lowered: &Graph,
    boundary_order: &[TensorId],
) -> Result<Option<(usize, DType)>> {
    // ── validate uniform boundary byte size AND dtype across all reduced boundaries ──────────
    let reduce_spec = if boundary_order.is_empty() {
        None
    } else {
        let mut sizes = Vec::with_capacity(boundary_order.len());
        let mut dtypes = Vec::with_capacity(boundary_order.len());
        for &tid in boundary_order {
            let desc = lowered.desc(tid);
            dtypes.push(desc.dtype);
            sizes.push(desc.numel() * crate::tp_allreduce::dtype_bytes(desc.dtype));
        }
        let reduce_bytes = crate::tp_allreduce::uniform_boundary_bytes(&sizes)?;
        let reduce_dtype = crate::tp_allreduce::uniform_boundary_dtype(&dtypes)?;
        Some((reduce_bytes, reduce_dtype))
    };
    Ok(reduce_spec)
}

/// The shard state of a tensor (defaults to Rep for a tensor no op has written yet).
fn shard_of(state: &HashMap<TensorId, Shard>, t: TensorId) -> Shard {
    *state.get(&t).unwrap_or(&Shard::Rep)
}

/// Divide the `n_head` field of a per-head op (QkNorm / QkNormRope / Rope / GatedRmsNorm) by the
/// world — the shared "shard a head-parallel op" rewrite.
fn shard_n_head(op: &mut Op, w: u32, i: usize) -> Result<()> {
    let (Op::QkNorm { n_head: nh, .. }
    | Op::QkNormRope { n_head: nh, .. }
    | Op::Rope { n_head: nh, .. }
    | Op::GatedRmsNorm { n_head: nh, .. }) = op
    else {
        return Err(be(format!("tp: op {i}: shard_n_head on a non-head op")));
    };
    *nh = shard_dim(*nh, w, i, "n_head")?;
    Ok(())
}

/// Divide a dim field by the world, erroring (not truncating) on a non-divisible dim.
fn shard_dim(v: u32, w: u32, op: usize, what: &str) -> Result<u32> {
    if !v.is_multiple_of(w) {
        return Err(be(format!(
            "tp: op {op}: {what}={v} not divisible by world {w}"
        )));
    }
    Ok(v / w)
}

fn require(cond: bool, op: usize, msg: &str) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(be(format!("tp: op {op}: {msg}")))
    }
}
