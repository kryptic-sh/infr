//! `Op::MoeFfn`: routing, then the gate/up, activation and down stages, accumulated by row.

use super::bias::{ExpertBiases, add_router_bias};
use super::logs::{log_expert_counts, log_stage_times};
use super::route::{pair_experts, select_experts};
use super::*;
use crate::buffer::Bank;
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

/// Stage E with a fused residual `Op::Add`: sums each row's expert outputs into a local
/// `0.0`-initialized `[ne]` buffer first and adds the residual once at the end of the row,
/// preserving `(0.0 + e0 + e1 + ...) + residual` (or `residual + ...`) bit-for-bit.
#[expect(
    clippy::too_many_arguments,
    reason = "pool, output slice, optional separate residual, operand order, routes, slot map, expert outputs, ne, weight_before"
)]
fn add_expert_rows_fused(
    pool: &SpinPool,
    out: &mut [f32],
    res: Option<&[f32]>,
    dst_is_a: bool,
    routes: &[RouteRow],
    slot_pair: &[Vec<usize>],
    y_pairs: &[f32],
    ne: usize,
    weight_before: bool,
) {
    pool.for_chunks_mut(out, ne, 1, &|r, orow| {
        let rr = &routes[r];
        fusion::with_row_buf(ne, |acc| {
            for (rank, &p) in slot_pair[r].iter().enumerate() {
                debug_assert_ne!(p, usize::MAX);
                let w_e = if weight_before { 1.0 } else { rr.w[rank] };
                let y = &y_pairs[p * ne..p * ne + ne];
                for (a, &yv) in acc.iter_mut().zip(y) {
                    *a += w_e * yv;
                }
            }
            match res {
                Some(res) => {
                    let rrow = &res[r * ne..r * ne + ne];
                    for ((o, &a), &rv) in orow.iter_mut().zip(acc.iter()).zip(rrow.iter()) {
                        *o = fusion::add_ordered(a, rv, dst_is_a);
                    }
                }
                None => {
                    for (o, &a) in orow.iter_mut().zip(acc.iter()) {
                        *o = fusion::add_ordered(a, *o, dst_is_a);
                    }
                }
            }
        });
    });
}

/// The sizes of one `Op::MoeFfn`, and what it selects experts by.
struct FfnShape {
    ne: usize,
    r_ne: usize,
    nffx: usize,
    ungated: bool,
    sel: Selection,
}

/// The buffers one `Op::MoeFfn` reads; `up` where the gate/up bank is split.
struct FfnBufs<'a> {
    router: &'a dyn Buffer,
    gate: &'a dyn Buffer,
    up: Option<&'a dyn Buffer>,
    down: &'a dyn Buffer,
}

/// The expert banks of one `Op::MoeFfn`, holding the routed experts.
struct FfnBanks<'a> {
    gate: Bank<'a>,
    down: Bank<'a>,
    up: Option<Bank<'a>>,
}

/// What the timed stages of one `Op::MoeFfn` read besides its [`FfnStage`].
struct StageInputs<'a> {
    xs: &'a [f32],
    cached_q8: Option<&'a [Q8]>,
    cached_q8_32: Option<&'a [Q8x32]>,
    rows: usize,
    banks: &'a FfnBanks<'a>,
    /// The gate bank buffer's uid and one expert's byte band in it: the repack cache's key.
    #[cfg(target_arch = "x86_64")]
    gate_key: (u64, usize),
    gu_off: &'a [usize],
    act: Activation,
    swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
    weight_before: bool,
    in_scale: &'a Option<std::sync::Arc<Vec<f32>>>,
    down_scale: &'a Option<std::sync::Arc<Vec<f32>>>,
    biases: &'a ExpertBiases,
}

/// Binds the op's buffers, refusing any two that would lock one owned buffer twice.
fn bind_ffn<'a>(g: &Graph, bindings: &'a Bindings<'a>, op: &Op) -> Result<FfnBufs<'a>> {
    let Op::MoeFfn {
        router,
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        down_scale,
        fused_gate_up,
        ungated,
        exp_probs_b,
        router_b,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        ..
    } = *op
    else {
        unreachable!("`exec_op` sends only `Op::MoeFfn` here")
    };
    let rbuf = bound(g, bindings, router)?;
    let gbuf = bound(g, bindings, if ungated { up_exps } else { gate_exps })?;
    let dbuf = bound(g, bindings, down_exps)?;
    // The op holds the router's lock and then every bank's together: the router may share an
    // owned buffer with none of the others, and no two banks one with each other. `down_scale`,
    // `exp_probs_b` and the biases are read under the router's lock alone, so they may share
    // with each other or with a bank.
    let ubuf_any = (!fused_gate_up && !ungated)
        .then(|| bound(g, bindings, up_exps))
        .transpose()?;
    let opt = |id: Option<TensorId>| id.and_then(|id| bindings.get(id));
    let g_name = if ungated { "up_exps" } else { "gate_exps" };
    check_relock(
        "Op::MoeFfn",
        ("router", rbuf),
        &[
            (g_name, Some(gbuf)),
            ("up_exps", ubuf_any),
            ("down_exps", Some(dbuf)),
            ("in_scale", opt(in_scale)),
            ("down_scale", opt(down_scale)),
            ("exp_probs_b", opt(exp_probs_b)),
            ("router_b", opt(router_b)),
            ("gate_exps_b", opt(gate_exps_b)),
            ("up_exps_b", opt(up_exps_b)),
            ("down_exps_b", opt(down_exps_b)),
        ],
    )
    .map_err(infr_core::error::Error::backend)?;
    check_relock(
        "Op::MoeFfn",
        (g_name, gbuf),
        &[("up_exps", ubuf_any), ("down_exps", Some(dbuf))],
    )
    .map_err(infr_core::error::Error::backend)?;
    if let Some(u) = ubuf_any {
        check_relock("Op::MoeFfn", ("up_exps", u), &[("down_exps", Some(dbuf))])
            .map_err(infr_core::error::Error::backend)?;
    }
    Ok(FfnBufs {
        router: rbuf,
        gate: gbuf,
        up: ubuf_any,
        down: dbuf,
    })
}

/// Each bucket's token count, and the o-major offsets of its gate_up outputs, `out_gu` rows a
/// token.
fn gate_up_layout(buckets: &[(usize, usize, usize)], out_gu: usize) -> (Vec<usize>, Vec<usize>) {
    // o-major output offsets per bucket for the gate_up GEMM stage.
    let mut gu_off = vec![0usize; buckets.len() + 1];
    for (b, &(_, _, count)) in buckets.iter().enumerate() {
        gu_off[b + 1] = gu_off[b] + out_gu * count;
    }
    // Each bucket's token count, which sizes its blocking (`moe::stage_blocking`)
    // and, with `kernels.cpu.moe_largest_first`, orders its tasks.
    let counts: Vec<usize> = buckets.iter().map(|&(_, _, n)| n).collect();
    (counts, gu_off)
}

impl CpuBackend {
    /// The op's sizes, after refusing what it cannot mean.
    fn ffn_shape(&self, op: &Op) -> Result<FfnShape> {
        let Op::MoeFfn {
            ne,
            router_ne,
            n_expert,
            n_used,
            n_ff_exp,
            fused_gate_up,
            ungated,
            scale,
            act,
            gating,
            norm_w,
            weight_before,
            exp_probs_b,
            n_expert_groups,
            n_expert_groups_used,
            expert_ids,
            swiglu_clamp,
            down_scale,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
            ..
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeFfn` here")
        };
        ensure!(
            !matches!(
                act,
                Activation::Situ { beta, linear_beta }
                    if !(beta > 0.0 && beta.is_finite() && linear_beta.is_finite())
            ),
            "cpu Op::MoeFfn: Activation::Situ requires finite beta > 0 and finite \
             linear_beta; got {act:?}"
        );
        ensure!(
            !(ungated && matches!(act, Activation::Situ { .. })),
            "cpu Op::MoeFfn: Activation::Situ requires gated up projections"
        );
        ensure!(
            !(ungated && fused_gate_up),
            "cpu Op::MoeFfn: ungated is incompatible with fused_gate_up"
        );
        ensure!(
            !(ungated && gate_exps_b.is_some()),
            "cpu Op::MoeFfn: ungated Op::MoeFfn takes no gate_exps_b"
        );
        ensure!(
            !(ungated && swiglu_clamp.is_some()),
            "cpu Op::MoeFfn: swiglu_clamp applies to gated activations only"
        );
        // `weight_before` folds the routing weight into gate/up BEFORE the activation,
        // so a clamp alongside it would clamp the weighted values — a combination no
        // reference defines (llama4 has no clamp, V4 has no weight_before).
        ensure!(
            swiglu_clamp.is_none()
                || (!matches!(
                    act,
                    Activation::Sigmoid
                        | Activation::ReluSquared
                        | Activation::SwigluOai
                        | Activation::Situ { .. }
                ) && !weight_before),
            "cpu Op::MoeFfn: swiglu_clamp is defined for the gated SiLU/GELU forms \
                 with output-side weighting only (llama.cpp clamps in its LLM_FFN_SILU \
                 arm); got act={act:?} weight_before={weight_before}"
        );
        // `weight_before` scales the gate/up values ahead of the activation, which the clamps of
        // SwigluOai/Situ and a bias added to them do not commute with.
        ensure!(
            !weight_before
                || (!matches!(act, Activation::SwigluOai | Activation::Situ { .. })
                    && gate_exps_b.is_none()
                    && up_exps_b.is_none()
                    && down_exps_b.is_none()),
            "cpu Op::MoeFfn: weight_before is not defined with Activation::SwigluOai, \
                 Activation::Situ, or expert biases; got act={act:?}"
        );
        ensure!(
            down_scale.is_none() || down_exps_b.is_none(),
            "cpu Op::MoeFfn: down_scale with down_exps_b has no defined order"
        );
        // Hash routing supplies the selection outright, so the two SELECTION-only
        // inputs have nothing left to act on — llama.cpp nulls `exp_probs_b` on a hash
        // layer for exactly this reason. Refuse rather than ignore them silently.
        ensure!(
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
        let r_ne = if router_ne == 0 {
            ne
        } else {
            router_ne as usize
        };
        if n_expert_groups > 1
            && n_expert_groups_used > 0
            && (n_expert == 0 || !n_expert.is_multiple_of(n_expert_groups as usize))
        {
            return Err(self.refuse(format!(
                "cpu Op::MoeFfn: n_expert ({n_expert}) is not divisible by \
                     n_expert_groups ({n_expert_groups})"
            )));
        }
        Ok(FfnShape {
            ne,
            r_ne,
            nffx,
            ungated,
            sel: Selection {
                n_expert,
                n_used,
                gating,
                n_expert_groups,
                n_expert_groups_used,
                norm_w,
                scale,
            },
        })
    }

    /// The banks with the routed experts ready to read; a paged bank of a finished weight also
    /// notes in `kept_experts` which experts it keeps.
    fn ffn_banks<'b>(
        &self,
        bufs: &FfnBufs<'b>,
        n_expert: usize,
        buckets: &[(usize, usize, usize)],
        routes: &[RouteRow],
        reuse: infr_core::graph::WeightReuse,
        kept_experts: &mut HashMap<u64, Vec<usize>>,
    ) -> Result<FfnBanks<'b>> {
        // The banks, for exactly the experts routing picked. Gate first, down second,
        // up (split banks only) last.
        let routed: Vec<usize> = buckets.iter().map(|&(e, _, _)| e).collect();
        let mut bank_bufs = vec![cpu_buf(bufs.gate), cpu_buf(bufs.down)];
        bank_bufs.extend(bufs.up.map(cpu_buf));
        if reuse == infr_core::graph::WeightReuse::Done {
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
            .moe_banks(&bank_bufs, n_expert, &routed, reuse)?
            .into_iter();
        let (gb, db) = (
            banks.next().expect("gate bank"),
            banks.next().expect("down bank"),
        );
        let ub = banks.next();
        Ok(FfnBanks {
            gate: gb,
            down: db,
            up: ub,
        })
    }

    /// Stages A to D, timed: returns the gate_up outputs, the split up outputs and the pairs'
    /// expert outputs.
    fn ffn_stages<const CAPPED: bool>(
        &self,
        st: &FfnStage<'_>,
        inputs: StageInputs<'_>,
        prof_ops: bool,
        rc: &mut recycle::Recycler,
    ) -> Result<[Vec<f32>; 3]> {
        let StageInputs {
            xs,
            cached_q8,
            cached_q8_32,
            rows,
            banks,
            #[cfg(target_arch = "x86_64")]
            gate_key,
            gu_off,
            act,
            swiglu_clamp,
            weight_before,
            in_scale,
            down_scale,
            biases,
        } = inputs;
        // ── Stage A: gate/up activations, quantized ONCE per distinct row (a row goes to
        // several experts), then cloned per pair so each bucket owns a contiguous slice.
        let t_a = std::time::Instant::now();
        let acts = self.gate_up_inputs(st, xs, cached_q8, cached_q8_32, rows)?;
        let t_gather = t_a.elapsed();

        // ── Stage B: gate_up GEMMs, o-major per bucket. Cached ilv packs (fused Q4_K
        // + VNNI only) are fetched per bucket up front.
        let t_b = std::time::Instant::now();
        let gu_packs = self.gate_up_packs(
            st,
            #[cfg(target_arch = "x86_64")]
            (&banks.gate, gate_key.0, gate_key.1),
        );
        let (gu_all, up_all) = self.gate_up_gemms::<CAPPED>(
            st,
            &acts,
            (&banks.gate, banks.up.as_ref()),
            &gu_packs,
            gu_off,
            rc,
        );
        let t_gate_up = t_b.elapsed();

        // ── Stage C: gated activation per pair (strided o-major reads), quantized straight
        // into the representation the DOWN bank's dtype wants.
        let t_c = std::time::Instant::now();
        let gu = (&gu_all[..], &up_all[..]);
        let (d_kind, dacts) = self.down_inputs(
            st,
            gu,
            gu_off,
            act,
            swiglu_clamp,
            weight_before,
            in_scale,
            biases,
        )?;
        let t_act = t_c.elapsed();

        // ── Stage D: down GEMMs, each task's o-major block un-transposed straight
        // into its pairs' rows of `y_pairs` with the per-expert `down_scale` folded
        // in (`y = s * raw`, scaled here and weighted in stage E). The block is still in cache
        // when it is scattered; a separate un-transpose pass over a whole-layer o-major buffer
        // would read a fresh line per element (stride `count`).
        let t_d = std::time::Instant::now();
        let mut y_pairs =
            self.down_gemms::<CAPPED>(st, d_kind, &dacts, &banks.down, down_scale, rc);
        biases.add_down(self.pool(), st.pairs, &mut y_pairs, st.ne);
        let t_down = t_d.elapsed();
        if prof_ops {
            log_stage_times(&st.pairs.buckets, [t_gather, t_gate_up, t_act, t_down]);
        }
        Ok([gu_all, up_all, y_pairs])
    }

    pub(in crate::exec) fn op_moe_ffn<const CAPPED: bool>(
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
            q8_cache,
            q8_32_cache,
            fusion,
            emu,
            op_idx,
            reference,
            prof_ops,
            moe_counts,
            moe_counts_dump,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::MoeFfn {
            x,
            router_x,
            router,
            gate_exps,
            up_exps,
            down_exps,
            in_scale,
            down_scale,
            fused_gate_up,
            ungated: _,
            router_ne: _,
            dst,
            ne: _,
            n_expert: _,
            n_used: _,
            n_ff_exp: _,
            scale: _,
            act,
            gating: _,
            norm_w: _,
            weight_before,
            ep_band: _, // EP is a Vulkan-only path; the CPU reference always runs full-expert
            exp_probs_b,
            n_expert_groups: _,
            n_expert_groups_used: _,
            expert_ids,
            swiglu_clamp,
            router_b,
            gate_exps_b,
            up_exps_b,
            down_exps_b,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::MoeFfn` here")
        };
        let FfnShape {
            ne,
            r_ne,
            nffx,
            ungated,
            sel,
        } = self.ffn_shape(op)?;
        let n_expert = sel.n_expert;
        let bufs = bind_ffn(g, bindings, op)?;
        // The router stays locked to the end of the op, the banks from `moe_banks` on.
        let rbytes = cpu_buf(bufs.router).read();
        let rdt = g.desc(router).dtype;
        let gdt = g.desc(if ungated { up_exps } else { gate_exps }).dtype;
        let ddt = g.desc(down_exps).dtype;
        // Fused: `gate_exps` holds BOTH roles ([ne, 2*n_ff_exp, n_expert], gate rows
        // first); split gets its own separate up_exps/up buffer. Ungated: `bufs.gate`
        // holds `up_exps` and `bufs.up` is `None`.
        let udt = match bufs.up {
            None => gdt,
            Some(_) => g.desc(up_exps).dtype,
        };
        // One expert's byte band in the gate bank: the repack cache's key.
        #[cfg(target_arch = "x86_64")]
        let gst = cpu_buf(bufs.gate).len_bytes() / n_expert;
        let iscale = in_scale.map(weight).transpose()?; // per-expert input scale [n_expert], if any
        if let Some(ref s) = iscale {
            ensure!(
                s.len() == n_expert,
                "cpu Op::MoeFfn: in_scale holds {} elements, expected {n_expert}",
                s.len()
            );
        }
        let dscale = down_scale.map(weight).transpose()?; // per-expert scale [n_expert], if any
        if let Some(ref s) = dscale {
            ensure!(
                s.len() == n_expert,
                "cpu Op::MoeFfn: down_scale holds {} elements, expected {n_expert}",
                s.len()
            );
        }
        let router_bias = self.read_bias(weight, router_b, "router_b", n_expert)?;
        let per_expert = |len: usize| n_expert.saturating_mul(len);
        let biases = ExpertBiases {
            gate: self.read_bias(weight, gate_exps_b, "gate_exps_b", per_expert(nffx))?,
            up: self.read_bias(weight, up_exps_b, "up_exps_b", per_expert(nffx))?,
            down: self.read_bias(weight, down_exps_b, "down_exps_b", per_expert(ne))?,
        };

        // Quantized banks take int8 activations at EVERY row count, one row (decode)
        // included: each row is quantized on its own and the expert kernels give a
        // row the same bits in a bucket of any size, so a row's result does not
        // depend on how many rows the op has (`tests/moe_batch_identity.rs`).
        // REFERENCE mode (`CpuBackend::reference`) forces every bank onto
        // `ActsKind::Raw`, so an oracle run has no int8-activation error anywhere.
        let int8_ok = !reference;
        let r_kind = expert_acts_kind(rdt, r_ne, int8_ok);
        let g_kind = expert_acts_kind(gdt, ne, int8_ok);
        let u_kind = if fused_gate_up || ungated {
            g_kind
        } else {
            expert_acts_kind(udt, ne, int8_ok)
        };
        // Determine row count without reading `vals[x]` when `x` was produced `QuantOnly`.
        let rows = if int8_ok {
            if let Some((ci, v)) = q8_cache[x.0 as usize].as_ref()
                && *ci == ne
            {
                v.len()
            } else if let Some((ci, v)) = q8_32_cache[x.0 as usize].as_ref()
                && *ci == ne
            {
                v.len()
            } else {
                vals[x.0 as usize].len() / ne
            }
        } else {
            vals[x.0 as usize].len() / ne
        };
        let pool = self.pool();
        // Populate `q8_cache` / `q8_32_cache` on a miss when `router_x == x` shares quantization
        // between router and gate_up (requiring `r_ne == ne`), or when a sibling consumer reads
        // the same tensor later.
        let cache_q8_op = fusion.is_some_and(|f| f.cache_q8_on_read.contains(&op_idx));
        let cache_q8_32_op = fusion.is_some_and(|f| f.cache_q8_32_on_read.contains(&op_idx));
        let gu_needs_q8 = g_kind == ActsKind::Super || u_kind == ActsKind::Super;
        let gu_needs_q8_32 = g_kind == ActsKind::Blk32 || u_kind == ActsKind::Blk32;
        if int8_ok && r_kind == ActsKind::Super {
            let hit = matches!(
                q8_cache[router_x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == r_ne && v.len() == rows
            );
            if !hit && ((router_x == x && r_ne == ne && gu_needs_q8) || cache_q8_op) {
                let src = &vals[router_x.0 as usize];
                let q8s = pool.collect(rows, &|r| quantize_q8(&src[r * r_ne..r * r_ne + r_ne]));
                q8_cache[router_x.0 as usize] = Some((r_ne, q8s));
            }
        }
        if int8_ok && r_kind == ActsKind::Blk32 {
            let hit = matches!(
                q8_32_cache[router_x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == r_ne && v.len() == rows
            );
            if !hit && ((router_x == x && r_ne == ne && gu_needs_q8_32) || cache_q8_32_op) {
                let src = &vals[router_x.0 as usize];
                let q8s32 =
                    pool.collect(rows, &|r| quantize_q8_32(&src[r * r_ne..r * r_ne + r_ne]));
                q8_32_cache[router_x.0 as usize] = Some((r_ne, q8s32));
            }
        }
        if int8_ok && gu_needs_q8 && cache_q8_op {
            let hit = matches!(
                q8_cache[x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == ne && v.len() == rows
            );
            if !hit {
                let src = &vals[x.0 as usize];
                let q8s = pool.collect(rows, &|r| quantize_q8(&src[r * ne..r * ne + ne]));
                q8_cache[x.0 as usize] = Some((ne, q8s));
            }
        }
        if int8_ok && gu_needs_q8_32 && cache_q8_32_op {
            let hit = matches!(
                q8_32_cache[x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == ne && v.len() == rows
            );
            if !hit {
                let src = &vals[x.0 as usize];
                let q8s32 = pool.collect(rows, &|r| quantize_q8_32(&src[r * ne..r * ne + ne]));
                q8_32_cache[x.0 as usize] = Some((ne, q8s32));
            }
        }
        let rx_q8 = int8_ok
            .then(|| {
                q8_cache[router_x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == r_ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let rx_q8_32 = int8_ok
            .then(|| {
                q8_32_cache[router_x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == r_ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let x_q8 = int8_ok
            .then(|| {
                q8_cache[x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let x_q8_32 = int8_ok
            .then(|| {
                q8_32_cache[x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let router_needs_raw = r_kind == ActsKind::Raw
            || (r_kind == ActsKind::Super && rx_q8.is_none())
            || (r_kind == ActsKind::Blk32 && rx_q8_32.is_none());
        let x_needs_raw = g_kind == ActsKind::Raw
            || u_kind == ActsKind::Raw
            || (gu_needs_q8 && x_q8.is_none())
            || (gu_needs_q8_32 && x_q8_32.is_none());
        let xs = if x_needs_raw {
            rc.copy_of(&vals[x.0 as usize])
        } else {
            Vec::new()
        };
        // `router_x` is usually the SAME tensor as `x` (qwen3moe); diffusion-gemma and
        // latent-MoE Nemotron-H bind a separate tensor (and for latent-MoE, width `r_ne`).
        let rxs = if router_needs_raw {
            ensure!(
                vals[router_x.0 as usize].len() >= rows * r_ne,
                "cpu Op::MoeFfn: router_x holds {} elements, short of {} (rows={rows}, router_ne={r_ne})",
                vals[router_x.0 as usize].len(),
                rows * r_ne
            );
            rc.copy_of(&vals[router_x.0 as usize])
        } else {
            Vec::new()
        };
        // The emulated reference's three parts: the router, the gate/up GEMMs and the
        // down GEMMs each take their activations as the GPU fed them.
        let feed = if emu.is_some() {
            self.emulate_router(emu, op_idx, rdt, r_ne, &rxs)?
        } else {
            super::route::RouterFeed {
                activations: None,
                min_corr: None,
            }
        };
        let rxs = match feed.activations {
            Some(r) => r,
            None => rxs,
        };
        // ── Router: ONE batched matvec over every row (router_x is tiny, `[n_expert, r_ne]`), so
        // its weight is read once for all the rows rather than once a row.
        let mut logits_all: Vec<f32> = moe::router_logits_cached::<CAPPED>(
            pool,
            &rbytes,
            rdt,
            r_ne,
            n_expert,
            &rxs,
            rx_q8,
            rx_q8_32,
            feed.min_corr.as_deref(),
            rows,
            int8_ok,
            self.packed_tile(),
        );
        add_router_bias(&mut logits_all, router_bias.as_deref().map(Vec::as_slice));
        // Then each row's softmax and top-`n_used` selection, independent per row, so parallel over
        // rows is safe.
        //
        // DeepSeek V4 hash routing: the selection arrives as an already-gathered
        // `[rows, n_used]` I32 tensor, widened to f32 by `bytes_to_f32` like every
        // other integer input, so every selection step below is SKIPPED, not computed
        // and overwritten. The router GEMM above still ran: llama.cpp's `build_moe_ffn`
        // takes the routing WEIGHTS from `ggml_get_rows(probs, selected_experts)` even
        // when the ids are supplied, so the probs are still needed.
        let ids = expert_ids.map(|id| &vals[id.0 as usize][..]);
        // Hash routing ranks nothing, so it reads no bias.
        let bias = exp_probs_b
            .filter(|_| ids.is_none())
            .map(weight)
            .transpose()?;
        let bias = bias.as_deref().map(Vec::as_slice);
        let routes = select_experts(self, &logits_all, rows, ids, &sel, bias)?;

        // ── The expert FFN is a STAGED pipeline of flat task lists on the spin-pool, the same
        // design as the Vulkan backend's single-dispatch-per-stage batched MoE. Grouping the
        // pairs by expert reorders the work only: each row's outputs still add in its rank order
        // (the bookkeeping of `pair_experts`, replayed by stage E) and a kernel gives a row the
        // same bits in a bucket of any size, so the grouping changes no bits.
        //
        // pair = one (row → expert) routing, grouped contiguously by expert:
        let pairs = pair_experts(&routes, n_expert);
        let buckets = &pairs.buckets;
        let n_pairs = pairs.pair_row.len();
        let banks = self.ffn_banks(
            &bufs,
            n_expert,
            buckets,
            &routes,
            g.weight_reuse,
            kept_experts,
        )?;
        // `debug.moe_counts`: print the REAL per-expert row-count distribution
        // for this chunk/layer (this CPU interpreter's top-k routing is bit-identical
        // to the GPU's, so this is a host-side stand-in for reading the GPU's own
        // counts/offsets buffers without a mid-graph readback). Used to check
        // `matmul_mmq_experts`' BM=32/64 row-tile choice (the recorder,
        // `moe_mmq.bm32_max_avg_rows`), which goes by the mean rows per expert, against real
        // (possibly skewed) routing.
        // `debug.moe_counts_dump` additionally dumps the raw
        // per-expert counts array (for feeding into an isolated GPU tile-choice bench,
        // e.g. `moe_expert_row_tile_bench_real_skew` in infr-vulkan's gemm_bench.rs).
        if moe_counts {
            log_expert_counts(
                buckets,
                rows,
                n_expert,
                sel.n_used,
                n_pairs,
                moe_counts_dump,
            );
        }
        let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
        let (counts, gu_off) = gate_up_layout(buckets, out_gu);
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
            ungated,
            int8_ok,
            moe_blocking,
            largest_first,
            tile,
        };

        let inputs = StageInputs {
            xs: &xs,
            cached_q8: x_q8,
            cached_q8_32: x_q8_32,
            rows,
            banks: &banks,
            #[cfg(target_arch = "x86_64")]
            gate_key: (cpu_buf(bufs.gate).uid, gst),
            gu_off: &gu_off,
            act,
            swiglu_clamp,
            weight_before,
            in_scale: &iscale,
            down_scale: &dscale,
            biases: &biases,
        };
        let [gu_all, up_all, y_pairs] = self.ffn_stages::<CAPPED>(&st, inputs, prof_ops, rc)?;

        // ── Stage E: accumulate each row's expert contributions in rank order (the order of
        // `RouteRow::idx`): f32 addition does not associate, so the order fixes the bits.
        if let Some(&fa) = fusion.and_then(|f| f.moe_add.get(&op_idx)) {
            if fa.dst == fa.residual && vals[fa.dst.0 as usize].len() == rows * ne {
                add_expert_rows_fused(
                    pool,
                    &mut vals[fa.dst.0 as usize],
                    None,
                    fa.dst_is_a,
                    &routes,
                    &pairs.slot_pair,
                    &y_pairs,
                    ne,
                    weight_before,
                );
            } else {
                let mut out = rc.for_overwrite(rows * ne);
                add_expert_rows_fused(
                    pool,
                    &mut out,
                    Some(&vals[fa.residual.0 as usize]),
                    fa.dst_is_a,
                    &routes,
                    &pairs.slot_pair,
                    &y_pairs,
                    ne,
                    weight_before,
                );
                rc.set(vals, fa.dst.0 as usize, out);
            }
        } else {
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
        }
        for stage in [gu_all, up_all, y_pairs, xs, rxs] {
            rc.give(stage);
        }
        Ok(())
    }
}
