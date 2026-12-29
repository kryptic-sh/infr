//! The gate/up stages of `Op::MoeFfn`: each pair's activations, the cached packs and the
//! GEMMs.

use super::*;
use crate::buffer::Bank;

/// The gate/up stage's activations: the gate GEMM's, and where a split up GEMM's differ, its own
/// raw rows and corrections.
pub(super) struct GateUpActs {
    g_kind: ActsKind,
    u_kind: ActsKind,
    gate: PairActs,
    up_raw: Option<Vec<f32>>,
    up_corr: Option<Vec<f32>>,
}

impl CpuBackend {
    /// Stage A of `Op::MoeFfn`: the gate/up activations of every pair.
    pub(super) fn gate_up_inputs(
        &self,
        st: &FfnStage<'_>,
        xs: &[f32],
        cached_q8: Option<&[Q8]>,
        cached_q8_32: Option<&[Q8x32]>,
        rows: usize,
    ) -> Result<GateUpActs> {
        let &FfnStage {
            emu,
            op_idx,
            ne,
            gdt,
            udt,
            fused_gate_up,
            ungated,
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
        let u_kind = if fused_gate_up || ungated {
            g_kind
        } else {
            expert_acts_kind(udt, ne, int8_ok)
        };
        let need = |k: ActsKind| g_kind == k || u_kind == k;
        let q8_pairs: Vec<Q8> = if need(ActsKind::Super) {
            if let Some(q8_rows) = cached_q8 {
                pool.collect(n_pairs, &|p| q8_rows[pair_row[p]].clone())
            } else {
                let q8_rows: Vec<Q8> =
                    pool.collect(rows, &|r| quantize_q8(&xs[r * ne..r * ne + ne]));
                pool.collect(n_pairs, &|p| q8_rows[pair_row[p]].clone())
            }
        } else {
            Vec::new()
        };
        let q832_pairs: Vec<Q8x32> = if need(ActsKind::Blk32) {
            if let Some(q_rows) = cached_q8_32 {
                pool.collect(n_pairs, &|p| q_rows[pair_row[p]].clone())
            } else {
                let q_rows: Vec<Q8x32> =
                    pool.collect(rows, &|r| quantize_q8_32(&xs[r * ne..r * ne + ne]));
                pool.collect(n_pairs, &|p| q_rows[pair_row[p]].clone())
            }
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
            if !fused_gate_up && !ungated {
                u_corr = gu.min_corrections(udt, ne, &v).map_err(min_err(op_idx))?;
            }
            let gate = gu.activations(gdt, ne, &v).map_err(emu_err)?;
            let up = if fused_gate_up || ungated {
                None
            } else {
                gu.activations(udt, ne, &v).map_err(emu_err)?
            };
            let up = match (&gate, up) {
                (_, Some(u)) => Some(u),
                (Some(_), None) if !fused_gate_up && !ungated => Some(v.clone()),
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
    pub(super) fn gate_up_packs(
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
    pub(super) fn gate_up_gemms<const CAPPED: bool>(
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
            ungated,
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
        let reference = self.cfg.kernels.cpu.reference;
        let acts_for = |k: ActsKind, b: usize| -> ExpertActs {
            let (_, p0, count) = buckets[b];
            gate.bucket(k, p0, count, ne, reference)
        };
        let up_raw: &[f32] = up_raw.as_deref().unwrap_or(&gate.raw);
        let up_acts_for = |k: ActsKind, b: usize| -> ExpertActs {
            match k {
                ActsKind::Raw => {
                    let (_, p0, count) = buckets[b];
                    ExpertActs::Raw {
                        x: &up_raw[p0 * ne..(p0 + count) * ne],
                        min_corr: emulation::corr_rows(up_corr, ne, p0, count),
                        reference,
                    }
                }
                _ => acts_for(k, b),
            }
        };
        let pool = self.pool();
        let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
        // 8-aligned o-chunks (`moe::gemm::GEMM_TASK_ROWS`) per bucket — the flat GEMM task
        // list. Dynamic claiming spreads a straggler expert's chunks over every idle
        // thread.
        let gemm_tasks = |out_f: usize| moe::gemm_tasks(counts, out_f, largest_first);
        let mut gu_all = rc.for_overwrite(gu_off[buckets.len()]);
        let mut up_all: Vec<f32> = if fused_gate_up || ungated {
            Vec::new()
        } else {
            rc.for_overwrite(gu_off[buckets.len()])
        };
        {
            let tasks = gemm_tasks(out_gu);
            let g_blk = moe::stage_blocking::<CAPPED>(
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
                // SAFETY: (bucket, o-range) slices of gu_all are disjoint per task, and inside it:
                // `gate_up_layout` gives bucket `b` `out_gu * count` values from `gu_off[b]`,
                // and `o1 <= out_gu` (`gemm_tasks`).
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        gu_ptr.get().add(gu_off[b] + o0 * count),
                        (o1 - o0) * count,
                    )
                };
                self.note_expert_task(expert_gemm_range::<CAPPED>(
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
            if !fused_gate_up && !ungated {
                let ub = ub.expect("`bind_ffn` binds `up_exps` wherever the bank is split");
                let u_blk = moe::stage_blocking::<CAPPED>(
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
                    // SAFETY: disjoint (bucket, o-range) slices inside `up_all`, as above: this
                    // is the unfused case, where `out_gu` is `nffx`.
                    let dst = unsafe {
                        std::slice::from_raw_parts_mut(
                            up_ptr.get().add(gu_off[b] + o0 * count),
                            (o1 - o0) * count,
                        )
                    };
                    self.note_expert_task(expert_gemm_range::<CAPPED>(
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
}
