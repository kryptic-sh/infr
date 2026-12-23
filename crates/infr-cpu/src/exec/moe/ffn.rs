//! `Op::MoeFfn`: routing, then the gate/up, activation and down stages, accumulated by row.

use super::logs::{log_expert_counts, log_stage_times};
use super::route::{hash_expert_ids, pair_experts, route_rows};
use super::*;
use crate::pool::SpinPool;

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
    pub(in crate::exec) fn op_moe_ffn<const CAP: bool>(
        &self,
        cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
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
}
