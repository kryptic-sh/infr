//! The mixture-of-experts router, FFN and shared-expert add.

use super::*;
use crate::buffer::Bank;
use crate::moe;
use crate::pool::SpinPool;
use crate::repack::PackedTile;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
/// Whether this CPU takes the fused Q4_K expert path whose packs fill the repack cache
/// (`kernels.cpu.repack_mb`): the VNNI GEMM, which needs the AVX-512 VNNI tier (under the
/// `kernels.cpu.max_tier` ceiling the backends built so far set). A model with a fused Q4_K
/// gate_up bank can then hold up to that budget in packs on top of its weights, which the seam
/// prices when it sizes a host weight arena.
pub fn q4k_expert_repack_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        simd::vnni::<true>()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl CpuBackend {
    /// Note a staged `Op::MoeFfn` GEMM task's [`moe::expert_gemm_range`] result: the route it
    /// ran cache blocked on, or [`moe::ExpertRoute::Fixed`] where it did not.
    #[inline]
    fn note_expert_task(&self, route: moe::ExpertRoute) {
        if route == moe::ExpertRoute::Fixed {
            return;
        }
        self.moe_blocked_tasks
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(test)]
        {
            *self
                .moe_blocked_routes
                .lock()
                .unwrap()
                .entry(route)
                .or_default() += 1;
        }
    }
}

/// One row's routing.
struct RouteRow {
    /// Selected experts, sorted by DESCENDING router prob — the same order the
    /// original per-row loop accumulated in. On a HASH-routed layer these are
    /// the supplied ids in their table order instead (nothing sorts them).
    idx: Vec<usize>,
    /// Final per-expert weight (renormalized top-k prob × `scale`), aligned to `idx`.
    w: Vec<f32>,
}

/// The rest of what [`route_rows`] selects and weighs by: the `Op::MoeFfn` fields of one name.
struct Selection {
    n_expert: usize,
    n_used: usize,
    gating: infr_core::graph::MoeGating,
    n_expert_groups: u32,
    n_expert_groups_used: u32,
    norm_w: bool,
    scale: f32,
}

/// The (row, expert) pairs of one `Op::MoeFfn`, grouped contiguously by expert.
struct ExpertPairs {
    /// (expert, first pair, pair count)
    buckets: Vec<(usize, usize, usize)>,
    pair_row: Vec<usize>,
    pair_bucket: Vec<u32>,
    pair_local: Vec<u32>,
    pair_w: Vec<f32>,
    /// `slot_pair[r][rank]` = flat pair index.
    slot_pair: Vec<Vec<usize>>,
}

/// The activations of a stage's pairs: of `q8`, `q832` and `raw`, those its stage's banks take are
/// filled.
struct PairActs {
    q8: Vec<Q8>,
    q832: Vec<Q8x32>,
    raw: Vec<f32>,
    /// An emulated reference's min-term corrections of the `raw` rows.
    corr: Option<Vec<f32>>,
}

impl PairActs {
    /// One bucket's activations, `width` inputs a row.
    fn bucket(&self, kind: ActsKind, p0: usize, count: usize, width: usize) -> ExpertActs<'_> {
        match kind {
            ActsKind::Super => ExpertActs::Super(&self.q8[p0..p0 + count]),
            ActsKind::Blk32 => ExpertActs::Blk32(&self.q832[p0..p0 + count]),
            ActsKind::Raw => ExpertActs::Raw {
                x: &self.raw[p0 * width..(p0 + count) * width],
                min_corr: emulation::corr_rows(&self.corr, width, p0, count),
            },
        }
    }

    /// The bytes of one token's activation in a stage's `kind`, which size its token blocks. The
    /// f32 activations' sizing is never used: `Raw` is not blocked.
    fn token_bytes(&self, kind: ActsKind, in_f: usize) -> usize {
        match kind {
            ActsKind::Super => self.q8.first().map_or(0, Q8::bytes),
            ActsKind::Blk32 => self.q832.first().map_or(0, Q8x32::bytes),
            ActsKind::Raw => 4 * in_f,
        }
    }
}

/// The gate/up stage's activations: the gate GEMM's, and where a split up GEMM's differ, its own
/// raw rows and corrections.
struct GateUpActs {
    g_kind: ActsKind,
    u_kind: ActsKind,
    gate: PairActs,
    up_raw: Option<Vec<f32>>,
    up_corr: Option<Vec<f32>>,
}

/// What the stages of one `Op::MoeFfn` share.
struct FfnStage<'a> {
    pairs: &'a ExpertPairs,
    /// Each bucket's token count.
    counts: &'a [usize],
    emu: Option<EmuForward<'a>>,
    op_idx: usize,
    ne: usize,
    nffx: usize,
    gdt: DType,
    udt: DType,
    ddt: DType,
    fused_gate_up: bool,
    int8_ok: bool,
    moe_blocking: bool,
    largest_first: bool,
    tile: PackedTile,
}

/// DeepSeek V4's hash routing: the gathered `[rows, n_used]` ids, checked.
fn hash_expert_ids(
    cpu: &CpuBackend,
    v: &[f32],
    rows: usize,
    n_used: usize,
    n_expert: usize,
) -> Result<Vec<usize>> {
    let need = rows.checked_mul(n_used).ok_or_else(|| {
        cpu.refuse(format!(
            "cpu Op::MoeFfn: rows ({rows}) * n_used ({n_used}) overflows"
        ))
    })?;
    if v.len() < need {
        return Err(cpu.refuse(format!(
            "cpu Op::MoeFfn: expert_ids holds {} slots but the op routes \
                 {rows} rows × {n_used} experts",
            v.len(),
        )));
    }
    let mut parsed = Vec::with_capacity(need);
    for r in 0..rows {
        for k in 0..n_used {
            let e = checked_row_index(
                v[r * n_used + k],
                n_expert,
                "cpu Op::MoeFfn: hash-routed expert id",
            )
            .map_err(|m| {
                cpu.refuse(format!(
                    "{m} at (row {r}, slot {k}) — the ids did not come from a \
                         matching ffn_gate_tid2eid table"
                ))
            })?;
            parsed.push(e);
        }
    }
    Ok(parsed)
}

/// Each row's experts and their weights: the router softmax and top-`n_used`, or the hash ids.
fn route_rows(
    pool: &SpinPool,
    logits_all: &[f32],
    rows: usize,
    hash_ids: Option<&[usize]>,
    sel: &Selection,
    bias: &(impl Fn() -> Option<std::sync::Arc<Vec<f32>>> + Sync),
) -> Vec<RouteRow> {
    let Selection {
        n_expert,
        n_used,
        gating,
        n_expert_groups,
        n_expert_groups_used,
        norm_w,
        scale,
    } = *sel;
    pool.collect(rows, &|r| {
        let logits = &logits_all[r * n_expert..r * n_expert + n_expert];
        let probs = moe::router_probs(logits, gating);
        let idx: Vec<usize> = if let Some(hids) = &hash_ids {
            // Hash-routed (V4): the token's table row IS the selection. Everything
            // the `else` branch computes — the biased copy, the group scores, the
            // sort — exists only to RANK experts, so on this path none of it runs
            // at all rather than running and being overwritten.
            hids[r * n_used..(r + 1) * n_used].to_vec()
        } else {
            let bias = bias();
            let scores = moe::selection_scores(
                &probs,
                bias.as_ref().map(|b| &b[..]),
                n_expert_groups,
                n_expert_groups_used,
            );
            moe::top_experts(&scores, n_used)
        };
        // `norm_w`: renormalize the selected weights to sum to 1 before scaling
        // (softmax MoE); llama4 uses the raw sigmoid prob × scale (no renorm).
        // Hash routing changes nothing here — llama.cpp reads the weights out of
        // the same unbiased `probs` at the selected ids on either path.
        let w: Vec<f32> = if norm_w {
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            idx.iter().map(|&e| probs[e] / wsum * scale).collect()
        } else {
            idx.iter().map(|&e| probs[e] * scale).collect()
        };
        RouteRow { idx, w }
    })
}

/// Groups the routed (row, rank) slots by expert.
fn pair_experts(routes: &[RouteRow], n_expert: usize) -> ExpertPairs {
    let mut buckets: Vec<(usize, usize, usize)> = Vec::new(); // (expert, p0, count)
    let mut pair_row: Vec<usize> = Vec::new();
    let mut pair_bucket: Vec<u32> = Vec::new();
    let mut pair_local: Vec<u32> = Vec::new();
    // llama4 `weight_before_ffn`: the routing weight per (row→expert) pair, folded
    // into that pair's gate/up activations (stage C) instead of the output (stage E).
    let mut pair_w: Vec<f32> = Vec::new();
    // slot_pair[r][rank] = flat pair index — stage E's replay map.
    let mut slot_pair: Vec<Vec<usize>> = routes
        .iter()
        .map(|rr| vec![usize::MAX; rr.idx.len()])
        .collect();
    {
        let mut expert_tasks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
        for (r, rr) in routes.iter().enumerate() {
            for (rank, &e) in rr.idx.iter().enumerate() {
                expert_tasks[e].push((r, rank));
            }
        }
        for (e, tasks) in expert_tasks.iter().enumerate() {
            if tasks.is_empty() {
                continue;
            }
            let p0 = pair_row.len();
            for (i, &(r, rank)) in tasks.iter().enumerate() {
                slot_pair[r][rank] = pair_row.len();
                pair_row.push(r);
                pair_bucket.push(buckets.len() as u32);
                pair_local.push(i as u32);
                pair_w.push(routes[r].w[rank]);
            }
            buckets.push((e, p0, pair_row.len() - p0));
        }
    }
    ExpertPairs {
        buckets,
        pair_row,
        pair_bucket,
        pair_local,
        pair_w,
        slot_pair,
    }
}

/// `debug.moe_counts`: the per-expert row counts of one `Op::MoeFfn`.
fn log_expert_counts(
    buckets: &[(usize, usize, usize)],
    rows: usize,
    n_expert: usize,
    n_used: usize,
    n_pairs: usize,
    moe_counts_dump: bool,
) {
    let mut counts = vec![0usize; n_expert];
    for &(e, _, c) in buckets.iter() {
        counts[e] = c;
    }
    let mut sorted = counts.clone();
    sorted.sort_unstable();
    let sum: usize = counts.iter().sum();
    let max = *sorted.last().unwrap_or(&0);
    let min = *sorted.first().unwrap_or(&0);
    let mean = sum as f64 / n_expert as f64;
    let p50 = sorted[n_expert / 2];
    let p90 = sorted[(n_expert * 9) / 10];
    let nz = counts.iter().filter(|&&c| c > 0).count();
    let buckets_hist = [0usize, 4, 8, 16, 24, 32, 48, 64, usize::MAX];
    let mut hist = vec![0usize; buckets_hist.len() - 1];
    for &c in counts.iter() {
        for w in 0..buckets_hist.len() - 1 {
            if c >= buckets_hist[w] && c < buckets_hist[w + 1] {
                hist[w] += 1;
                break;
            }
        }
    }
    let waste = |bm: usize| -> usize {
        counts
            .iter()
            .map(|&c| c.div_ceil(bm).max(1) * bm - c)
            .sum::<usize>()
    };
    let real_tiles = |bm: usize| -> usize { counts.iter().map(|&c| c.div_ceil(bm)).sum::<usize>() };
    // per-expert OPTIMAL tile from {16,32,64} (min waste, tie -> larger BM
    // for fewer real tiles / less fixed per-workgroup overhead):
    let opt_waste: usize = counts
        .iter()
        .map(|&c| {
            [16usize, 32, 64]
                .iter()
                .map(|&bm| c.div_ceil(bm).max(1) * bm - c)
                .min()
                .unwrap()
        })
        .sum();
    tracing::info!(
        "MOE_COUNTS rows={rows} n_expert={n_expert} n_used={n_used} \
             n_pairs={n_pairs} nonzero={nz} min={min} max={max} mean={mean:.2} \
             p50={p50} p90={p90} hist(0-3,4-7,8-15,16-23,24-31,32-47,48-63,64+)={hist:?} \
             waste16={} waste32={} waste64={} waste_opt={opt_waste} \
             tiles16={} tiles32={} tiles64={}",
        waste(16),
        waste(32),
        waste(64),
        real_tiles(16),
        real_tiles(32),
        real_tiles(64),
    );
    if moe_counts_dump {
        tracing::info!("MOE_COUNTS_RAW {counts:?}");
    }
}

/// `prof.prof_ops`: the stage times and bucket sizes of one `Op::MoeFfn`.
fn log_stage_times(
    buckets: &[(usize, usize, usize)],
    [t_gather, t_gate_up, t_act, t_down]: [std::time::Duration; 4],
) {
    let (mut bmin, mut bmax, mut single) = (usize::MAX, 0usize, 0usize);
    for &(_, _, c) in buckets {
        bmin = bmin.min(c);
        bmax = bmax.max(c);
        single += (c == 1) as usize;
    }
    tracing::info!(
            "[prof-moe] gather {:.2}ms gate_up {:.2}ms act {:.2}ms down {:.2}ms  bucket[min={},max={}] active={} single={}",
            t_gather.as_secs_f64() * 1e3,
            t_gate_up.as_secs_f64() * 1e3,
            t_act.as_secs_f64() * 1e3,
            t_down.as_secs_f64() * 1e3,
            bmin,
            bmax,
            buckets.len(),
            single,
        );
}

/// Stage E: adds each row's expert outputs in rank order.
fn add_expert_rows(
    pool: &SpinPool,
    out: &mut [f32],
    routes: &[RouteRow],
    slot_pair: &[Vec<usize>],
    y_pairs: &[f32],
    ne: usize,
    weight_before: bool,
) {
    pool.for_chunks_mut(out, ne, 1, &|r, orow| {
        let rr = &routes[r];
        for (rank, &p) in slot_pair[r].iter().enumerate() {
            debug_assert_ne!(p, usize::MAX);
            // weight_before already folded the routing weight into stage C.
            let w_e = if weight_before { 1.0 } else { rr.w[rank] };
            let y = &y_pairs[p * ne..p * ne + ne];
            for (o, &yv) in orow.iter_mut().zip(y) {
                *o += w_e * yv;
            }
        }
    });
}

impl CpuBackend {
    // qwen35moe shared-expert combine: `moe` (routed-MoE output) + sigmoid(`gate[r]`) *
    // `shexp` (the shared expert's own dense FFN output), row-broadcast — see the
    // `Op::MoeSharedExpertAdd` doc. Rows independent — spin-pool over rows, mirrors
    // `Op::MulVec` in `exec/arithmetic.rs` (bit-identical, no whole-input clone).
    pub(super) fn op_moe_shared_expert_add(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx { vals, rc, .. } = cx;
        let Op::MoeSharedExpertAdd {
            moe,
            shexp,
            gate,
            dst,
            rows,
            n,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeSharedExpertAdd` here")
        };
        let (rows, n) = (rows as usize, n as usize);
        let mv = &vals[moe.0 as usize];
        let sv = &vals[shexp.0 as usize];
        let gv = &vals[gate.0 as usize]; // [rows] raw pre-sigmoid logits
        let mut out = rc.zeroed(rows * n);
        self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
            let g = math::sigmoid(gv[r]);
            for (c, o) in orow.iter_mut().enumerate() {
                *o = mv[r * n + c] + g * sv[r * n + c];
            }
        });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_moe_ffn<const CAP: bool>(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            kept_experts,
            emu,
            op_idx,
            reference,
            prof_ops,
            moe_counts,
            moe_counts_dump,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let moe_emu = self.moe_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            down_scale,
            fused_gate_up,
            dst,
            ne,
            n_expert,
            n_used,
            n_ff_exp,
            scale,
            act,
            gating,
            norm_w,
            weight_before,
            ep_band: _, // EP is a Vulkan-only path; the CPU reference always runs full-expert
            exp_probs_b,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            swiglu_clamp,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeFfn` here")
        };
        // `weight_before` folds the routing weight into gate/up BEFORE the activation,
        // so a clamp alongside it would clamp the weighted values — a combination no
        // reference defines (llama4 has no clamp, V4 has no weight_before).
        assert!(
            swiglu_clamp.is_none() || (!matches!(act, Activation::Sigmoid) && !weight_before),
            "cpu Op::MoeFfn: swiglu_clamp is defined for the gated SiLU/GELU forms \
                 with output-side weighting only (llama.cpp clamps in its LLM_FFN_SILU \
                 arm); got act={act:?} weight_before={weight_before}"
        );
        // Hash routing supplies the selection outright, so the two SELECTION-only
        // inputs have nothing left to act on — llama.cpp nulls `exp_probs_b` on a hash
        // layer for exactly this reason. Refuse rather than ignore them silently.
        assert!(
            expert_ids.is_none() || (exp_probs_b.is_none() && n_expert_groups <= 1),
            "cpu Op::MoeFfn: expert_ids (hash routing) supplies the selection, so \
                 exp_probs_b (bias: {}) and group routing (groups: {n_expert_groups}) \
                 have nothing to select — they must be absent",
            exp_probs_b.is_some(),
        );
        let (ne, n_expert, n_used, nffx) = (
            ne as usize,
            n_expert as usize,
            n_used as usize,
            n_ff_exp as usize,
        );
        if n_expert_groups > 1
            && n_expert_groups_used > 0
            && (n_expert == 0 || !n_expert.is_multiple_of(n_expert_groups as usize))
        {
            return Err(self.refuse(format!(
                "cpu Op::MoeFfn: n_expert ({n_expert}) is not divisible by \
                     n_expert_groups ({n_expert_groups})"
            )));
        }
        let xs = rc.copy_of(&vals[x.0 as usize]);
        // `router_x` is usually the SAME tensor as `x` (qwen3moe); diffusion-gemma binds
        // a differently-normalized row (see the `Op::MoeFfn` doc). Clone independently —
        // it may legitimately be a different handle with its own row layout.
        let rxs = rc.copy_of(&vals[router_x.0 as usize]);
        // `x` may hold several rows (the seam's batched prefill): route + run the
        // expert FFN independently per row — the reference semantics for the GPU
        // adapter's GPU-routed batched form.
        let rows = xs.len() / ne;
        let rbuf = bindings.get(router).expect("cpu backend: unbound router");
        let gbuf = bindings
            .get(gate_exps)
            .expect("cpu backend: unbound gate_exps");
        let dbuf = bindings
            .get(down_exps)
            .expect("cpu backend: unbound down_exps");
        // The router stays locked to the end of the op, the banks from `moe_banks` on;
        // `down_scale` and `exp_probs_b` are read under the router's lock.
        let ubuf_any =
            (!fused_gate_up).then(|| bindings.get(up_exps).expect("cpu backend: unbound up_exps"));
        let opt = |id: Option<TensorId>| id.and_then(|id| bindings.get(id));
        refuse_relock(
            "Op::MoeFfn",
            ("router", rbuf),
            &[
                ("gate_exps", Some(gbuf)),
                ("up_exps", ubuf_any),
                ("down_exps", Some(dbuf)),
                ("down_scale", opt(down_scale)),
                ("exp_probs_b", opt(exp_probs_b)),
            ],
        );
        refuse_relock(
            "Op::MoeFfn",
            ("gate_exps", gbuf),
            &[("up_exps", ubuf_any), ("down_exps", Some(dbuf))],
        );
        if let Some(u) = ubuf_any {
            refuse_relock("Op::MoeFfn", ("up_exps", u), &[("down_exps", Some(dbuf))]);
        }
        let rbytes = cpu_buf(rbuf).read();
        let rdt = g.desc(router).dtype;
        let gdt = g.desc(gate_exps).dtype;
        let ddt = g.desc(down_exps).dtype;
        // Fused: `gate_exps` holds BOTH roles ([ne, 2*n_ff_exp, n_expert], gate rows
        // first); split gets its own separate up_exps/up buffer. The banks themselves
        // are bound only once routing has picked the experts: a bank paged per expert
        // has nothing to read before then.
        let (ubuf, udt) = match ubuf_any {
            None => (None, gdt),
            Some(u) => (Some(cpu_buf(u)), g.desc(up_exps).dtype),
        };
        // One expert's byte band in the gate bank: the repack cache's key.
        #[cfg(target_arch = "x86_64")]
        let gst = cpu_buf(gbuf).len_bytes() / n_expert;
        let dscale = down_scale.map(weight); // per-expert scale [n_expert], if any

        // ── Router: ONE batched matvec over every row (router_x is tiny — [n_expert, ne]
        // — so this alone replaces what used to be `rows` separate re-dequants of it),
        // then a per-row softmax + top-`n_used` selection (independent per row, so
        // parallel over rows is safe).
        // Quantized banks take int8 activations at EVERY row count, one row (decode)
        // included: each row is quantized on its own and the expert kernels give a
        // row the same bits in a bucket of any size, so a row's result does not
        // depend on how many rows the op has (`tests/moe_batch_identity.rs`).
        // REFERENCE mode (`CpuBackend::reference`) forces every bank onto
        // `ActsKind::Raw`, so an oracle run has no int8-activation error anywhere.
        let int8_ok = !reference;
        // The emulated reference's three parts: the router, the gate/up GEMMs and the
        // down GEMMs each take their activations as the GPU fed them.
        let remu = moe_emu(op_idx, Part::Router)?;
        let rmin_corr = remu
            .min_corrections(rdt, ne, &rxs)
            .map_err(min_err(op_idx))?;
        let rxs = match remu.activations(rdt, ne, &rxs).map_err(emu_err)? {
            Some(r) => r,
            None => rxs,
        };
        let pool = self.pool();
        let logits_all: Vec<f32> = moe::router_logits::<CAP>(
            pool,
            &rbytes,
            rdt,
            ne,
            n_expert,
            &rxs,
            rmin_corr.as_deref(),
            rows,
            int8_ok,
            self.packed_tile(),
        );
        // DeepSeek V4 hash routing: the selection arrives as an already-gathered
        // `[rows, n_used]` I32 tensor, widened to f32 by `bytes_to_f32` like every
        // other integer input, so every selection step below is SKIPPED, not computed
        // and overwritten. The router GEMM above still ran: llama.cpp's `build_moe_ffn`
        // takes the routing WEIGHTS from `ggml_get_rows(probs, selected_experts)` even
        // when the ids are supplied, so the probs are still needed.
        let hash_ids = match expert_ids {
            Some(id) => Some(hash_expert_ids(
                self,
                &vals[id.0 as usize],
                rows,
                n_used,
                n_expert,
            )?),
            None => None,
        };
        let sel = Selection {
            n_expert,
            n_used,
            gating,
            n_expert_groups,
            n_expert_groups_used,
            norm_w,
            scale,
        };
        let routes = route_rows(pool, &logits_all, rows, hash_ids.as_deref(), &sel, &|| {
            exp_probs_b.map(weight)
        });

        // ── Phase 3 (threadpool restructure): the per-expert rayon fan-out became a
        // STAGED pipeline of flat task lists on the spin-pool — the same design the
        // Vulkan backend's single-dispatch-per-stage batched MoE uses. Work is
        // reordered, never re-derived: every kernel sees the same bytes in the same
        // per-output order as the old per-expert calls, so outputs stay bit-identical
        // (the bookkeeping of `pair_experts` replays the original per-row summation
        // order exactly like the old `row_slots` scatter did).
        //
        // pair = one (row → expert) routing, grouped contiguously by expert:
        let pairs = pair_experts(&routes, n_expert);
        let buckets = &pairs.buckets;
        let n_pairs = pairs.pair_row.len();
        // The banks, for exactly the experts routing picked. Gate first, down second,
        // up (split banks only) last.
        let routed: Vec<usize> = buckets.iter().map(|&(e, _, _)| e).collect();
        let mut bank_bufs = vec![cpu_buf(gbuf), cpu_buf(dbuf)];
        bank_bufs.extend(ubuf);
        if g.weight_reuse == infr_core::graph::WeightReuse::Done {
            let by_count: Vec<(usize, usize)> = buckets.iter().map(|&(e, _, n)| (e, n)).collect();
            let last = routes.last().map_or(&[][..], |r| &r.idx[..]);
            for b in &bank_bufs {
                if let CpuStore::PagedExperts { store, bank, .. } = &b.store {
                    let share = store.done_keep_share(*bank, bank_bufs.len());
                    kept_experts.insert(b.uid, paged::done_keep(last, &by_count, share));
                }
            }
        }
        let mut banks = self
            .moe_banks(&bank_bufs, n_expert, &routed, g.weight_reuse)?
            .into_iter();
        let (gb, db) = (
            banks.next().expect("gate bank"),
            banks.next().expect("down bank"),
        );
        let ub = banks.next();
        // `debug.moe_counts`: print the REAL per-expert row-count distribution
        // for this chunk/layer (this CPU interpreter's top-k routing is bit-identical
        // to the GPU's, so this is a host-side stand-in for reading the GPU's own
        // counts/offsets buffers without a mid-graph readback). Used to check whether
        // `matmul_mmq_experts`' BM=32/64 row-tile heuristic (the recorder,
        // MOE_EXPERT_SMALL_TILE_AVG_ROWS) — picked against a MEAN-BALANCED synthetic
        // distribution — still holds up against real (possibly skewed) routing.
        // `debug.moe_counts_dump` additionally dumps the raw
        // per-expert counts array (for feeding into an isolated GPU tile-choice bench,
        // e.g. `moe_expert_row_tile_bench_real_skew` in infr-vulkan's gemm_bench.rs).
        if moe_counts {
            log_expert_counts(buckets, rows, n_expert, n_used, n_pairs, moe_counts_dump);
        }
        let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
        // o-major output offsets per bucket for the gate_up GEMM stage.
        let mut gu_off = vec![0usize; buckets.len() + 1];
        for (b, &(_, _, count)) in buckets.iter().enumerate() {
            gu_off[b + 1] = gu_off[b] + out_gu * count;
        }
        // Each bucket's token count, which sizes its blocking (`moe::stage_blocking`)
        // and, with `kernels.cpu.moe_largest_first`, orders its tasks.
        let counts: Vec<usize> = buckets.iter().map(|&(_, _, n)| n).collect();
        let moe_blocking = self.cfg.kernels.cpu.moe_blocking;
        let largest_first = self.cfg.kernels.cpu.moe_largest_first;
        let tile = self.packed_tile();
        let st = FfnStage {
            pairs: &pairs,
            counts: &counts,
            emu,
            op_idx,
            ne,
            nffx,
            gdt,
            udt,
            ddt,
            fused_gate_up,
            int8_ok,
            moe_blocking,
            largest_first,
            tile,
        };

        // ── Stage A: gate/up activations, quantized ONCE per distinct row (the old
        // per-expert gather re-quantized a row for every expert it routed to), then
        // cloned per pair so each bucket owns a contiguous slice.
        let t_a = std::time::Instant::now();
        let acts = self.gate_up_inputs(&st, &xs, rows)?;
        let t_gather = t_a.elapsed();

        // ── Stage B: gate_up GEMMs, o-major per bucket. Cached ilv packs (fused Q4_K
        // + VNNI only, exactly the old gate) are fetched per bucket up front.
        let t_b = std::time::Instant::now();
        let gu_packs = self.gate_up_packs(
            &st,
            #[cfg(target_arch = "x86_64")]
            (&gb, cpu_buf(gbuf).uid, gst),
        );
        let (gu_all, up_all) =
            self.gate_up_gemms::<CAP>(&st, &acts, (&gb, ub.as_ref()), &gu_packs, &gu_off, rc);
        let t_gate_up = t_b.elapsed();

        // ── Stage C: gated activation per pair (strided o-major reads — the same
        // values the old un-transpose+split produced), quantized straight into the
        // representation the DOWN bank's dtype wants.
        let t_c = std::time::Instant::now();
        let gu = (&gu_all[..], &up_all[..]);
        let (d_kind, dacts) =
            self.down_inputs(&st, gu, &gu_off, act, swiglu_clamp, weight_before)?;
        let t_act = t_c.elapsed();

        // ── Stage D: down GEMMs, each task's o-major block un-transposed straight
        // into its pairs' rows of `y_pairs` with the per-expert `down_scale` folded
        // in (`y = s * raw`, the same scale-then-weight order the old per-expert
        // loop applied). The block is still in cache when it is scattered; a separate
        // un-transpose pass over a whole-layer o-major buffer read a fresh line per
        // element (stride `count`).
        let t_d = std::time::Instant::now();
        let y_pairs = self.down_gemms::<CAP>(&st, d_kind, &dacts, &db, &dscale, rc);
        let t_down = t_d.elapsed();
        if prof_ops {
            log_stage_times(buckets, [t_gather, t_gate_up, t_act, t_down]);
        }

        // ── Stage E: accumulate each row's expert contributions in the SAME order
        // the original per-row loop used (rank order = idx sorted by descending
        // router prob) — bit-identical to the old row_slots scatter+accumulate.
        let mut out = rc.zeroed(rows * ne);
        add_expert_rows(
            pool,
            &mut out,
            &routes,
            &pairs.slot_pair,
            &y_pairs,
            ne,
            weight_before,
        );
        rc.set(vals, dst.0 as usize, out);
        for stage in [gu_all, up_all, y_pairs, xs, rxs] {
            rc.give(stage);
        }
        Ok(())
    }

    pub(super) fn op_moe_route<const CAP: bool>(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            emu,
            op_idx,
            reference,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let moe_router_emu = self.router_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let Op::MoeRoute {
            router_x,
            router,
            exp_probs_b,
            dst_ids,
            dst_scores,
            ne,
            n_expert,
            n_used,
            gating,
            n_expert_groups,
            n_expert_groups_used,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeRoute` here")
        };
        // `Op::MoeFfn`'s selection and nothing after it, through the helpers that op
        // routes with, so the two select the same experts from the same operands.
        let (ne, n_expert, n_used) = (ne as usize, n_expert as usize, n_used as usize);
        if n_expert_groups > 1
            && n_expert_groups_used > 0
            && (n_expert == 0 || !n_expert.is_multiple_of(n_expert_groups as usize))
        {
            return Err(self.refuse(format!(
                "cpu Op::MoeRoute: n_expert ({n_expert}) is not divisible by \
                     n_expert_groups ({n_expert_groups})"
            )));
        }
        let rxs = rc.copy_of(&vals[router_x.0 as usize]);
        let rdt = g.desc(router).dtype;
        let remu = moe_router_emu(op_idx)?;
        let rmin_corr = remu
            .min_corrections(rdt, ne, &rxs)
            .map_err(min_err(op_idx))?;
        let rxs = match remu.activations(rdt, ne, &rxs).map_err(emu_err)? {
            Some(r) => r,
            None => rxs,
        };
        let rows = rxs.len() / ne;
        let rbuf = bindings.get(router).expect("cpu backend: unbound router");
        refuse_relock(
            "Op::MoeRoute",
            ("router", rbuf),
            &[("exp_probs_b", exp_probs_b.and_then(|id| bindings.get(id)))],
        );
        let logits_all = {
            let rbytes = cpu_buf(rbuf).read();
            moe::router_logits::<CAP>(
                self.pool(),
                &rbytes,
                rdt,
                ne,
                n_expert,
                &rxs,
                rmin_corr.as_deref(),
                rows,
                !reference,
                self.packed_tile(),
            )
        };
        let bias = exp_probs_b.map(weight);
        let mut ids = rc.zeroed(rows * n_used);
        let mut scores_all = dst_scores.map(|_| Vec::with_capacity(rows * n_expert));
        for r in 0..rows {
            let probs = moe::router_probs(&logits_all[r * n_expert..(r + 1) * n_expert], gating);
            let scores = moe::selection_scores(
                &probs,
                bias.as_ref().map(|b| &b[..]),
                n_expert_groups,
                n_expert_groups_used,
            );
            for (slot, e) in ids[r * n_used..(r + 1) * n_used]
                .iter_mut()
                .zip(moe::top_experts(&scores, n_used))
            {
                *slot = f32::from_bits(e as u32);
            }
            if let Some(all) = &mut scores_all {
                all.extend_from_slice(&scores);
            }
        }
        rc.set(vals, dst_ids.0 as usize, ids);
        if let (Some(id), Some(all)) = (dst_scores, scores_all) {
            rc.set(vals, id.0 as usize, all);
        }
        Ok(())
    }
}

impl CpuBackend {
    /// Stage A of `Op::MoeFfn`: the gate/up activations of every pair.
    fn gate_up_inputs(&self, st: &FfnStage<'_>, xs: &[f32], rows: usize) -> Result<GateUpActs> {
        let &FfnStage {
            emu,
            op_idx,
            ne,
            gdt,
            udt,
            fused_gate_up,
            int8_ok,
            ..
        } = st;
        let pair_row = &st.pairs.pair_row;
        let n_pairs = pair_row.len();
        let pool = self.pool();
        let moe_emu = self.moe_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let g_kind = expert_acts_kind(gdt, ne, int8_ok);
        let u_kind = if fused_gate_up {
            g_kind
        } else {
            expert_acts_kind(udt, ne, int8_ok)
        };
        let need = |k: ActsKind| g_kind == k || u_kind == k;
        let q8_pairs: Vec<Q8> = if need(ActsKind::Super) {
            let q8_rows: Vec<Q8> = pool.collect(rows, &|r| quantize_q8(&xs[r * ne..r * ne + ne]));
            pool.collect(n_pairs, &|p| q8_rows[pair_row[p]].clone())
        } else {
            Vec::new()
        };
        let q832_pairs: Vec<Q8x32> = if need(ActsKind::Blk32) {
            let q_rows: Vec<Q8x32> =
                pool.collect(rows, &|r| quantize_q8_32(&xs[r * ne..r * ne + ne]));
            pool.collect(n_pairs, &|p| q_rows[pair_row[p]].clone())
        } else {
            Vec::new()
        };
        // The raw rows of the gate GEMM, and of a split up GEMM where an emulation
        // feeds it other values (a candidate quantizer is picked per weight format),
        // and the emulation's min-term corrections of each.
        let mut g_corr: Option<Vec<f32>> = None;
        let mut u_corr: Option<Vec<f32>> = None;
        let (xin_pairs, xup_pairs): (Vec<f32>, Option<Vec<f32>>) = if need(ActsKind::Raw) {
            let mut v = vec![0f32; n_pairs * ne];
            pool.for_chunks_mut(&mut v, ne, 4, &|p, dstrow| {
                dstrow.copy_from_slice(&xs[pair_row[p] * ne..pair_row[p] * ne + ne]);
            });
            let gu = moe_emu(op_idx, Part::ExpertsGateUp)?;
            g_corr = gu.min_corrections(gdt, ne, &v).map_err(min_err(op_idx))?;
            if !fused_gate_up {
                u_corr = gu.min_corrections(udt, ne, &v).map_err(min_err(op_idx))?;
            }
            let gate = gu.activations(gdt, ne, &v).map_err(emu_err)?;
            let up = if fused_gate_up {
                None
            } else {
                gu.activations(udt, ne, &v).map_err(emu_err)?
            };
            let up = match (&gate, up) {
                (_, Some(u)) => Some(u),
                (Some(_), None) if !fused_gate_up => Some(v.clone()),
                _ => None,
            };
            (gate.unwrap_or(v), up)
        } else {
            (Vec::new(), None)
        };
        Ok(GateUpActs {
            g_kind,
            u_kind,
            gate: PairActs {
                q8: q8_pairs,
                q832: q832_pairs,
                raw: xin_pairs,
                corr: g_corr,
            },
            up_raw: xup_pairs,
            up_corr: u_corr,
        })
    }

    /// The head of stage B: each bucket's cached ilv pack of its gate_up bank, where this CPU
    /// takes the packed path for it.
    fn gate_up_packs(
        &self,
        st: &FfnStage<'_>,
        #[cfg(target_arch = "x86_64")] gate: (&Bank<'_>, u64, usize),
    ) -> Vec<Option<std::sync::Arc<Q4kPack>>> {
        let buckets = &st.pairs.buckets;
        #[cfg(target_arch = "x86_64")]
        {
            let &FfnStage {
                ne,
                nffx,
                gdt,
                fused_gate_up,
                int8_ok,
                ..
            } = st;
            let (gb, gate_uid, gst) = gate;
            let pool = self.pool();
            let packable = int8_ok
                && fused_gate_up
                && gdt == DType::Q4K
                && ne.is_multiple_of(256)
                && (2 * nffx).is_multiple_of(8)
                && q4k_expert_repack_available();
            if packable {
                pool.collect(buckets.len(), &|b| {
                    let e = buckets[b].0;
                    // Keyed by the bank buffer's uid + this expert's byte band inside
                    // it, never the slice address — see `repack::PackKey`.
                    Some(self.q4k_pack_for((gate_uid, e * gst, gst), gb.expert(e), ne, 2 * nffx))
                })
            } else {
                vec![None; buckets.len()]
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            vec![None; buckets.len()]
        }
    }

    /// Stage B of `Op::MoeFfn`: the gate_up GEMMs, o-major per bucket. Returns the gate_up
    /// outputs and, for split banks, the up outputs.
    fn gate_up_gemms<const CAP: bool>(
        &self,
        st: &FfnStage<'_>,
        acts: &GateUpActs,
        banks: (&Bank<'_>, Option<&Bank<'_>>),
        gu_packs: &[Option<std::sync::Arc<Q4kPack>>],
        gu_off: &[usize],
        rc: &mut recycle::Recycler,
    ) -> (Vec<f32>, Vec<f32>) {
        let &FfnStage {
            counts,
            ne,
            nffx,
            gdt,
            udt,
            fused_gate_up,
            moe_blocking,
            largest_first,
            tile,
            ..
        } = st;
        let (gb, ub) = banks;
        let buckets = &st.pairs.buckets;
        let GateUpActs {
            g_kind,
            u_kind,
            ref gate,
            ref up_raw,
            ref up_corr,
        } = *acts;
        let acts_for = |k: ActsKind, b: usize| -> ExpertActs {
            let (_, p0, count) = buckets[b];
            gate.bucket(k, p0, count, ne)
        };
        let up_raw: &[f32] = up_raw.as_deref().unwrap_or(&gate.raw);
        let up_acts_for = |k: ActsKind, b: usize| -> ExpertActs {
            match k {
                ActsKind::Raw => {
                    let (_, p0, count) = buckets[b];
                    ExpertActs::Raw {
                        x: &up_raw[p0 * ne..(p0 + count) * ne],
                        min_corr: emulation::corr_rows(up_corr, ne, p0, count),
                    }
                }
                _ => acts_for(k, b),
            }
        };
        let pool = self.pool();
        let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
        // 8-aligned o-chunks (`moe::GEMM_TASK_ROWS`) per bucket — the flat GEMM task
        // list. Dynamic claiming spreads a straggler expert's chunks over every idle
        // thread, which replaces both the old per-expert fan-out AND its nested
        // straggler split.
        let gemm_tasks = |out_f: usize| moe::gemm_tasks(counts, out_f, largest_first);
        let mut gu_all = rc.for_overwrite(gu_off[buckets.len()]);
        let mut up_all: Vec<f32> = if fused_gate_up {
            Vec::new()
        } else {
            rc.for_overwrite(gu_off[buckets.len()])
        };
        {
            let tasks = gemm_tasks(out_gu);
            let g_blk = moe::stage_blocking::<CAP>(
                self.tiling(),
                gdt,
                g_kind,
                ne,
                gate.token_bytes(g_kind, ne),
                counts,
                &|b| gu_packs[b].is_some(),
                moe_blocking,
                tile,
            );
            let gu_ptr = pool::SendPtr::new(gu_all.as_mut_ptr());
            pool.run(tasks.len(), &|t| {
                let (b, o0, o1) = tasks[t];
                let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                let (e, _, count) = buckets[b];
                // SAFETY: (bucket, o-range) slices of gu_all are disjoint per task.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        gu_ptr.get().add(gu_off[b] + o0 * count),
                        (o1 - o0) * count,
                    )
                };
                self.note_expert_task(expert_gemm_range::<CAP>(
                    gb.expert(e),
                    gdt,
                    ne,
                    out_gu,
                    &acts_for(g_kind, b),
                    gu_packs[b].as_deref(),
                    g_blk[b],
                    tile,
                    o0,
                    o1,
                    dst,
                ));
            });
            if !fused_gate_up {
                let ub = ub.expect("split gate/up: up_exps missing");
                let u_blk = moe::stage_blocking::<CAP>(
                    self.tiling(),
                    udt,
                    u_kind,
                    ne,
                    gate.token_bytes(u_kind, ne),
                    counts,
                    &|_| false,
                    moe_blocking,
                    tile,
                );
                let up_ptr = pool::SendPtr::new(up_all.as_mut_ptr());
                pool.run(tasks.len(), &|t| {
                    let (b, o0, o1) = tasks[t];
                    let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                    let (e, _, count) = buckets[b];
                    // SAFETY: disjoint (bucket, o-range) slices, as above.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            up_ptr.get().add(gu_off[b] + o0 * count),
                            (o1 - o0) * count,
                        )
                    };
                    self.note_expert_task(expert_gemm_range::<CAP>(
                        ub.expert(e),
                        udt,
                        ne,
                        nffx,
                        &up_acts_for(u_kind, b),
                        None,
                        u_blk[b],
                        tile,
                        o0,
                        o1,
                        dst,
                    ));
                });
            }
        }
        (gu_all, up_all)
    }

    /// Stage C of `Op::MoeFfn`: each pair's gated activation, quantized for the down bank.
    fn down_inputs(
        &self,
        st: &FfnStage<'_>,
        gu: (&[f32], &[f32]),
        gu_off: &[usize],
        act: Activation,
        swiglu_clamp: Option<f32>,
        weight_before: bool,
    ) -> Result<(ActsKind, PairActs)> {
        let &FfnStage {
            emu,
            op_idx,
            nffx,
            ddt,
            fused_gate_up,
            int8_ok,
            ..
        } = st;
        let (gu_all, up_all) = gu;
        let ExpertPairs {
            buckets,
            pair_row,
            pair_bucket,
            pair_local,
            pair_w,
            ..
        } = st.pairs;
        let n_pairs = pair_row.len();
        let pool = self.pool();
        let moe_emu = self.moe_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let d_kind = expert_acts_kind(ddt, nffx, int8_ok);
        let act_row_of = |p: usize| -> Vec<f32> {
            let b = pair_bucket[p] as usize;
            let i = pair_local[p] as usize;
            let count = buckets[b].2;
            // llama4 weight-before-FFN: scale gate & up by the pair's routing weight
            // BEFORE the activation. Exact (`gate`/`up` are linear, so `gate(w·x) =
            // w·gate(x)`): `silu(w·gate)·(w·up)` == applying `w` to the FFN input.
            let wp = if weight_before { pair_w[p] } else { 1.0 };
            let mut row = vec![0f32; nffx];
            if fused_gate_up {
                let gu = &gu_all[gu_off[b]..gu_off[b] + 2 * nffx * count];
                gated_act_row(
                    act,
                    swiglu_clamp,
                    &mut row,
                    |f| wp * gu[f * count + i],
                    |f| wp * gu[(nffx + f) * count + i],
                );
            } else {
                let gt = &gu_all[gu_off[b]..gu_off[b] + nffx * count];
                let ut = &up_all[gu_off[b]..gu_off[b] + nffx * count];
                gated_act_row(
                    act,
                    swiglu_clamp,
                    &mut row,
                    |f| wp * gt[f * count + i],
                    |f| wp * ut[f * count + i],
                );
            }
            row
        };
        let mut d_corr: Option<Vec<f32>> = None;
        let (dq8_pairs, dq832_pairs, dact_pairs): (Vec<Q8>, Vec<Q8x32>, Vec<f32>) = match d_kind {
            ActsKind::Super => (
                pool.collect(n_pairs, &|p| quantize_q8(&act_row_of(p))),
                Vec::new(),
                Vec::new(),
            ),
            ActsKind::Blk32 => (
                Vec::new(),
                pool.collect(n_pairs, &|p| quantize_q8_32(&act_row_of(p))),
                Vec::new(),
            ),
            ActsKind::Raw => {
                let mut v = vec![0f32; n_pairs * nffx];
                pool.for_chunks_mut(&mut v, nffx, 1, &|p, dstrow| {
                    dstrow.copy_from_slice(&act_row_of(p));
                });
                let demu = moe_emu(op_idx, Part::ExpertsDown)?;
                d_corr = demu
                    .min_corrections(ddt, nffx, &v)
                    .map_err(min_err(op_idx))?;
                let v = demu
                    .activations(ddt, nffx, &v)
                    .map_err(emu_err)?
                    .unwrap_or(v);
                (Vec::new(), Vec::new(), v)
            }
        };
        Ok((
            d_kind,
            PairActs {
                q8: dq8_pairs,
                q832: dq832_pairs,
                raw: dact_pairs,
                corr: d_corr,
            },
        ))
    }

    /// Stage D of `Op::MoeFfn`: the down GEMMs, each block scattered into its pairs' rows.
    fn down_gemms<const CAP: bool>(
        &self,
        st: &FfnStage<'_>,
        d_kind: ActsKind,
        acts: &PairActs,
        db: &Bank<'_>,
        dscale: &Option<std::sync::Arc<Vec<f32>>>,
        rc: &mut recycle::Recycler,
    ) -> Vec<f32> {
        let &FfnStage {
            counts,
            ne,
            nffx,
            ddt,
            moe_blocking,
            largest_first,
            tile,
            ..
        } = st;
        let buckets = &st.pairs.buckets;
        let n_pairs = st.pairs.pair_row.len();
        let pool = self.pool();
        let gemm_tasks = |out_f: usize| moe::gemm_tasks(counts, out_f, largest_first);
        let dacts_for = |b: usize| -> ExpertActs {
            let (_, p0, count) = buckets[b];
            acts.bucket(d_kind, p0, count, nffx)
        };
        let mut y_pairs = rc.for_overwrite(n_pairs * ne);
        {
            let tasks = gemm_tasks(ne);
            let d_blk = moe::stage_blocking::<CAP>(
                self.tiling(),
                ddt,
                d_kind,
                nffx,
                acts.token_bytes(d_kind, nffx),
                counts,
                &|_| false,
                moe_blocking,
                tile,
            );
            let y_ptr = pool::SendPtr::new(y_pairs.as_mut_ptr());
            pool.run(tasks.len(), &|t| {
                let (b, o0, o1) = tasks[t];
                let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                let (e, p0, count) = buckets[b];
                let s_e = dscale.as_ref().map(|ds| ds[e]);
                moe::with_block_scratch((o1 - o0) * count, |blk| {
                    self.note_expert_task(expert_gemm_range::<CAP>(
                        db.expert(e),
                        ddt,
                        nffx,
                        ne,
                        &dacts_for(b),
                        None,
                        d_blk[b],
                        tile,
                        o0,
                        o1,
                        blk,
                    ));
                    for i in 0..count {
                        // SAFETY: pair rows `p0..p0 + count` belong to bucket `b`
                        // alone and columns `o0..o1` to this task, so tasks write
                        // disjoint ranges of `y_pairs`, which outlives the `run`.
                        let yrow = unsafe {
                            std::slice::from_raw_parts_mut(
                                y_ptr.get().add((p0 + i) * ne + o0),
                                o1 - o0,
                            )
                        };
                        for (d, y) in yrow.iter_mut().enumerate() {
                            *y = match s_e {
                                Some(s_e) => blk[d * count + i] * s_e,
                                None => blk[d * count + i],
                            };
                        }
                    }
                });
            });
        }
        y_pairs
    }
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
