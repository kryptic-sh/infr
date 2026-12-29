//! Which experts each row takes and how the (row, expert) pairs group by expert, and
//! `Op::MoeRoute`.

use super::bias::add_router_bias;
use super::*;
use crate::pool::SpinPool;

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
    bias: Option<&[f32]>,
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
            let scores = moe::selection_scores(&probs, bias, n_expert_groups, n_expert_groups_used);
            moe::top_experts(&scores, n_used)
        };
        // `norm_w`: renormalize the selected weights to sum to 1 before scaling
        // (softmax MoE); llama4 uses the raw sigmoid prob × scale (no renorm).
        // `SoftmaxWeight` (`zonos3`): `probs` holds raw unbiased logits, and the
        // selected top-k logits take softmax after selection.
        // Hash routing changes nothing here — llama.cpp reads the weights out of
        // the same unbiased `probs` at the selected ids on either path.
        let w: Vec<f32> = if gating == infr_core::graph::MoeGating::SoftmaxWeight {
            let mut sel_logits: Vec<f32> = idx.iter().map(|&e| probs[e]).collect();
            let maxl = sel_logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            math::exp_sub_slice(&mut sel_logits, maxl);
            let wsum: f32 = sel_logits.iter().sum();
            for v in &mut sel_logits {
                *v = *v / wsum * scale;
            }
            sel_logits
        } else if norm_w {
            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
            idx.iter().map(|&e| probs[e] / wsum * scale).collect()
        } else {
            idx.iter().map(|&e| probs[e] * scale).collect()
        };
        RouteRow { idx, w }
    })
}

/// An emulated reference's feed of the router.
pub(super) struct RouterFeed {
    /// The activations in place of the op's, where it rounds them.
    pub(super) activations: Option<Vec<f32>>,
    /// Each row's min-term correction.
    pub(super) min_corr: Option<Vec<f32>>,
}

/// Each row's experts and their weights, by the hash ids where `ids` gives them.
pub(super) fn select_experts(
    cpu: &CpuBackend,
    logits_all: &[f32],
    rows: usize,
    ids: Option<&[f32]>,
    sel: &Selection,
    bias: Option<&[f32]>,
) -> Result<Vec<RouteRow>> {
    let hash_ids = match ids {
        Some(v) => Some(hash_expert_ids(cpu, v, rows, sel.n_used, sel.n_expert)?),
        None => None,
    };
    Ok(route_rows(
        cpu.pool(),
        logits_all,
        rows,
        hash_ids.as_deref(),
        sel,
        bias,
    ))
}

/// Groups the routed (row, rank) slots by expert.
pub(super) fn pair_experts(routes: &[RouteRow], n_expert: usize) -> ExpertPairs {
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

impl CpuBackend {
    /// What an emulated reference feeds the router for the activations `rxs`.
    pub(super) fn emulate_router(
        &self,
        emu: Option<EmuForward<'_>>,
        op_idx: usize,
        rdt: DType,
        ne: usize,
        rxs: &[f32],
    ) -> Result<RouterFeed> {
        let moe_emu = self.moe_emu_reader(emu);
        let emu_err = self.emu_err_mapper();
        let min_err = |op_idx: usize| self.min_err_mapper(op_idx);
        let remu = moe_emu(op_idx, Part::Router)?;
        let rmin_corr = remu
            .min_corrections(rdt, ne, rxs)
            .map_err(min_err(op_idx))?;
        let activations = remu.activations(rdt, ne, rxs).map_err(emu_err)?;
        Ok(RouterFeed {
            activations,
            min_corr: rmin_corr,
        })
    }

    pub(in crate::exec) fn op_moe_route<const CAPPED: bool>(
        &self,
        cx: ExecCtx<'_>,
        op: &Op,
    ) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            q8_cache,
            q8_32_cache,
            fusion,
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
            router_b,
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
        let rdt = g.desc(router).dtype;
        let int8_ok = !reference;
        let r_kind = expert_acts_kind(rdt, ne, int8_ok);
        let rows = if int8_ok {
            if let Some((ci, v)) = q8_cache[router_x.0 as usize].as_ref()
                && *ci == ne
            {
                v.len()
            } else if let Some((ci, v)) = q8_32_cache[router_x.0 as usize].as_ref()
                && *ci == ne
            {
                v.len()
            } else {
                vals[router_x.0 as usize].len() / ne
            }
        } else {
            vals[router_x.0 as usize].len() / ne
        };
        if int8_ok
            && r_kind == ActsKind::Super
            && fusion.is_some_and(|f| f.cache_q8_on_read.contains(&op_idx))
        {
            let hit = matches!(
                q8_cache[router_x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == ne && v.len() == rows
            );
            if !hit {
                let src = &vals[router_x.0 as usize];
                let q8s = self
                    .pool()
                    .collect(rows, &|r| quantize_q8(&src[r * ne..r * ne + ne]));
                q8_cache[router_x.0 as usize] = Some((ne, q8s));
            }
        }
        if int8_ok
            && r_kind == ActsKind::Blk32
            && fusion.is_some_and(|f| f.cache_q8_32_on_read.contains(&op_idx))
        {
            let hit = matches!(
                q8_32_cache[router_x.0 as usize].as_ref(),
                Some((ci, v)) if *ci == ne && v.len() == rows
            );
            if !hit {
                let src = &vals[router_x.0 as usize];
                let q8s32 = self
                    .pool()
                    .collect(rows, &|r| quantize_q8_32(&src[r * ne..r * ne + ne]));
                q8_32_cache[router_x.0 as usize] = Some((ne, q8s32));
            }
        }
        let rx_q8 = int8_ok
            .then(|| {
                q8_cache[router_x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let rx_q8_32 = int8_ok
            .then(|| {
                q8_32_cache[router_x.0 as usize]
                    .as_ref()
                    .filter(|(ci, v)| *ci == ne && v.len() == rows)
                    .map(|(_, v)| v.as_slice())
            })
            .flatten();
        let router_needs_raw = r_kind == ActsKind::Raw
            || (r_kind == ActsKind::Super && rx_q8.is_none())
            || (r_kind == ActsKind::Blk32 && rx_q8_32.is_none());
        let rxs = if router_needs_raw || emu.is_some() {
            rc.copy_of(&vals[router_x.0 as usize])
        } else {
            Vec::new()
        };
        let (rxs, rmin_corr) = if emu.is_some() {
            let remu = moe_router_emu(op_idx)?;
            let rmin_corr = remu
                .min_corrections(rdt, ne, &rxs)
                .map_err(min_err(op_idx))?;
            let rxs = match remu.activations(rdt, ne, &rxs).map_err(emu_err)? {
                Some(r) => r,
                None => rxs,
            };
            (rxs, rmin_corr)
        } else {
            (rxs, None)
        };
        let rbuf = bound(g, bindings, router)?;
        check_relock(
            "Op::MoeRoute",
            ("router", rbuf),
            &[
                ("exp_probs_b", exp_probs_b.and_then(|id| bindings.get(id))),
                ("router_b", router_b.and_then(|id| bindings.get(id))),
            ],
        )
        .map_err(infr_core::error::Error::backend)?;
        let mut logits_all = {
            let rbytes = cpu_buf(rbuf).read();
            moe::router_logits_cached::<CAPPED>(
                self.pool(),
                &rbytes,
                rdt,
                ne,
                n_expert,
                &rxs,
                rx_q8,
                rx_q8_32,
                rmin_corr.as_deref(),
                rows,
                int8_ok,
                self.packed_tile(),
            )
        };
        let router_bias = self.read_bias(weight, router_b, "router_b", n_expert)?;
        add_router_bias(&mut logits_all, router_bias.as_deref().map(Vec::as_slice));
        let bias = exp_probs_b.map(weight).transpose()?;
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
