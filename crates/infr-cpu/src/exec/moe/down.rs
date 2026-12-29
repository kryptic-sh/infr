//! The activation and down stages of `Op::MoeFfn`: each pair's gated activation, then the down
//! GEMMs.

use super::bias::ExpertBiases;
use super::*;
use crate::buffer::Bank;

impl CpuBackend {
    /// Stage C of `Op::MoeFfn`: each pair's gated activation, quantized for the down bank.
    #[expect(
        clippy::too_many_arguments,
        reason = "the stage, its gate/up outputs and their offsets, the activation, its clamp, the input-side weighting and the biases"
    )]
    pub(super) fn down_inputs(
        &self,
        st: &FfnStage<'_>,
        gu: (&[f32], &[f32]),
        gu_off: &[usize],
        act: Activation,
        swiglu_clamp: Option<infr_core::graph::SwigluClamp>,
        weight_before: bool,
        in_scale: &Option<std::sync::Arc<Vec<f32>>>,
        biases: &ExpertBiases,
    ) -> Result<(ActsKind, PairActs)> {
        let &FfnStage {
            emu,
            op_idx,
            nffx,
            ddt,
            fused_gate_up,
            ungated,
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
            // `in_scale` is the per-expert input-side weight scale (`[n_expert]`), applied
            // before activation, clamp, and biases.
            let in_s = in_scale.as_deref().map_or(1.0, |s| s[buckets[b].0]);
            let wp = in_s * if weight_before { pair_w[p] } else { 1.0 };
            let mut row = vec![0f32; nffx];
            if ungated {
                let ut = &gu_all[gu_off[b]..gu_off[b] + nffx * count];
                let ub = biases
                    .up
                    .as_ref()
                    .map(|bvec| &bvec[buckets[b].0 * nffx..(buckets[b].0 + 1) * nffx]);
                for f in 0..nffx {
                    row[f] = wp * ut[f * count + i] + ub.map_or(0.0, |bvec| bvec[f]);
                }
                kernels::act_slice(act, &mut row);
            } else if fused_gate_up {
                let gu = &gu_all[gu_off[b]..gu_off[b] + 2 * nffx * count];
                biases.gated_row(
                    buckets[b].0,
                    act,
                    swiglu_clamp,
                    &mut row,
                    |f| wp * gu[f * count + i],
                    |f| wp * gu[(nffx + f) * count + i],
                );
            } else {
                let gt = &gu_all[gu_off[b]..gu_off[b] + nffx * count];
                let ut = &up_all[gu_off[b]..gu_off[b] + nffx * count];
                biases.gated_row(
                    buckets[b].0,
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
    pub(super) fn down_gemms<const CAPPED: bool>(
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
        let reference = self.cfg.kernels.cpu.reference;
        let dacts_for = |b: usize| -> ExpertActs {
            let (_, p0, count) = buckets[b];
            acts.bucket(d_kind, p0, count, nffx, reference)
        };
        let mut y_pairs = rc.for_overwrite(n_pairs * ne);
        {
            let tasks = gemm_tasks(ne);
            let d_blk = moe::stage_blocking::<CAPPED>(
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
                    self.note_expert_task(expert_gemm_range::<CAPPED>(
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
                        // SAFETY: pair rows `p0..p0 + count` belong to bucket `b` alone and columns
                        // `o0..o1` to this task, so tasks write disjoint ranges of `y_pairs`, which
                        // outlives the `run`. It holds `ne` values a pair row and `o1 <= ne`
                        // (`gemm_tasks`), so the range is inside it.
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
