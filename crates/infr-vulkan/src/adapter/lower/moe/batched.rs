//! The batched `Op::MoeFfn` arm: routing into per-expert buckets on the GPU, then the int8 expert
//! GEMMs over them.

use super::*;
use crate::recorder::{ActBias, DownBias, GateUp, Q8Out};
use infr_core::precision::Rounds;

/// Whether `dt` at `(k, n)` can dispatch the int8 cooperative-matrix `EXPERT_GRID` GEMM on
/// `be_` (`moe.coopmat_experts` for `Q4_K`/`Q6_K`, `moe.coopmat_mxfp4` for `MXFP4`,
/// `moe.coopmat_q5_0_q8_0` for `Q5_0`/`Q8_0`).
fn i8cm_xp_stage_ok(be_: &VulkanBackend, dt: infr_core::DType, k: usize, n: usize) -> bool {
    be_.moe_i8cm_ready(dt)
        && crate::kernels::native_gemm_i8cm_kq_xp_block_align(dt).is_some_and(|align| {
            k.is_multiple_of(align) && k.is_multiple_of(64) && n.is_multiple_of(64)
        })
}

/// The batched arm of [`moe_ffn`]: route on the GPU into packed per-expert buckets, then one
/// dispatch per stage of the int8 expert GEMMs.
pub(super) fn batched_ffn(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
) -> Result<()> {
    batched_ffn_with_mode(ffn, rec, pool, false)
}

/// The fp32 batched arm of [`moe_ffn`]: same GPU bucket routing and activation/reduce epilogue as
/// [`batched_ffn`], reading gathered f32 activations directly through `matmul_kq_fma_experts`
/// with no int8 quantization.
pub(super) fn batched_ffn_kq_fma(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
) -> Result<()> {
    batched_ffn_with_mode(ffn, rec, pool, true)
}

fn batched_ffn_with_mode(
    ffn: &MoeFfnCx<'_, '_>,
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    float_tiles: bool,
) -> Result<()> {
    let &MoeFfnCx {
        be_,
        scratch,
        bindings,
        aliases,
        x,
        router_x,
        dst,
        fused_gate_up,
        ungated,
        act,
        gdt,
        udt,
        ddt,
        ne,
        n_expert,
        n_used,
        nff,
        rows,
        gu_width,
        n_expert_local,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let act_ok = super::batched_act_ok(act, fused_gate_up, ungated);
    if !float_tiles {
        let mmq_ok = infr_core::tensor::moe_mmq_ok;
        let down_ok = mmq_ok(ddt);
        if !(mmq_ok(gdt) && mmq_ok(udt) && down_ok && act_ok) {
            return Err(be(format!(
                "vulkan adapter: batched MoeFfn needs a dtype in \
                 infr_core::tensor::MOE_MMQ_DTYPES for gate/up/down \
                 (+ SiLU, SwigluOai, ReluSquared, or Situ, or GELU when fused_gate_up) \
                 (got gate={gdt:?} up={udt:?} \
                 down={ddt:?} act={act:?} fused={fused_gate_up} ungated={ungated})"
            )));
        }
    }
    let n_pairs = rows * n_used;
    let xb = r(x)?;
    let yb = r(dst)?;
    // diffusion-gemma's router reads a DIFFERENTLY normalized/scaled row than the
    // experts (see the `Op::MoeFfn` doc); qwen3moe binds the same handle as `x`.
    let rxb = r(router_x)?;

    // ── SINGLE-DISPATCH-PER-STAGE pipeline over the PACKED bucket layout. The old
    // shape ran every stage per expert (8-way waves of indirect dispatches): ~1050
    // dispatches and ~110 barriers per layer, and at pp512 the launch/serialization
    // overhead — not GEMM math — was ~60% of MoE prefill GPU time (quant 25%,
    // gather+scatter+silu 34%). Instead every stage runs ONCE over all n_pairs
    // packed rows: the expert GEMMs put the expert id on gl_WorkGroupID.y
    // (segment = offsets[e]..+counts[e], worst-case row tiles exit immediately),
    // gather fuses into the activation quant, and a per-token reduce over `inv_pos`
    // (assignment → bucket slot, fixed slot order — deterministic, no atomics)
    // replaces the KWAY per-set dst copies + adds. ~13 dispatches per layer, no
    // indirect args, no host readback.
    //
    // The GEMM As stage reads up to 63 rows past a segment end (garbage, results
    // discarded) — pad the packed row dimension so the LAST expert's overread stays
    // in-bounds.
    let npad = n_pairs.div_ceil(64) * 64 + 64;
    // Routing scratch, POOLED — one set serves every MoE layer when unplanned, and the
    // planned arena places it per op when `memory.act_arena` is on.
    let logits = pooled(pool, be_, "moe_logits", rows * n_expert * 4)?;
    let ids = pooled(pool, be_, "moe_ids", n_pairs * 4)?;
    let wts = pooled(pool, be_, "moe_wts", n_pairs * 4)?;
    // Bucket arrays index the LOCAL expert shard under EP (ids are remapped to
    // `[0, n_expert_local)` right after top-k); `n_expert_local == n_expert` off EP.
    // Device-zeroed by `rec.zero(counts,…)` in `route_into_buckets` (bucket_count accumulates),
    // so the uninit pooled alloc is correct — a blocking zeroing alloc would add one
    // pointless host `queue_wait_idle` per MoE layer for a buffer re-zeroed on-GPU anyway.
    let counts = pooled(pool, be_, "moe_counts", n_expert_local * 4)?;
    let offsets = pooled(pool, be_, "moe_offsets", n_expert_local * 4)?;
    let fill = pooled(pool, be_, "moe_fill", n_expert_local * 4)?;
    let bucket_rows = pooled(pool, be_, "moe_bucket_rows", n_pairs * 4)?;
    let bucket_wts = pooled(pool, be_, "moe_bucket_wts", n_pairs * 4)?;
    let inv_pos = pooled(pool, be_, "moe_inv_pos", n_pairs * 4)?;
    // Each packed row's expert, for gate/up biases or `in_scale` over the packed rows.
    let bucket_ids =
        if ffn.in_scale.is_some() || ffn.gate_exps_b.is_some() || ffn.up_exps_b.is_some() {
            Some(pooled(pool, be_, "moe_bucket_ids", n_pairs * 4)?)
        } else {
            None
        };

    // Packed scratch, POOLED — one set serves every MoE layer in the graph. `gu_width`
    // is the fused gate|up GEMM's output width (2*nff) vs split's (nff); `ue` (the
    // split path's separate up-projection buffer) is unused/unallocated when fused.
    let ge = pooled(pool, be_, "moe_ge", npad * gu_width * 4)?;
    let ue = if fused_gate_up || ungated {
        None
    } else {
        Some(pooled(pool, be_, "moe_ue", npad * nff * 4)?)
    };
    let ae = pooled(pool, be_, "moe_ae", npad * nff * 4)?;
    let ye = pooled(pool, be_, "moe_ye", npad * ne * 4)?;
    let act_scratch = if float_tiles {
        ExpertActScratch::Float {
            xa: pooled(pool, be_, "moe_xa", n_pairs * ne * 4)?,
        }
    } else {
        let qa = pooled(pool, be_, "moe_qa", npad * ne)?;
        let qda = pooled(pool, be_, "moe_qda", npad * (ne / 32) * 2)?;
        let qsa = pooled(pool, be_, "moe_qsa", npad * (ne / 32) * 2)?;
        let dqa = pooled(pool, be_, "moe_dqa", npad * nff)?;
        let dda = pooled(pool, be_, "moe_dda", npad * (nff / 32) * 2)?;
        let dsa = pooled(pool, be_, "moe_dsa", npad * (nff / 32) * 2)?;
        // `quant_q8.experts_hi`: each stage whose GEMMs all have an outlier build quantizes
        // on it and carries each block's outlier remainder (`vec2`, 8 bytes a block), unless the
        // opt-in int8 cooperative-matrix `EXPERT_GRID` tier (`moe.coopmat_experts` for
        // `Q4_K`/`Q6_K`, `moe.coopmat_mxfp4` for `MXFP4`, `moe.coopmat_q5_0_q8_0` for
        // `Q5_0`/`Q8_0`) takes that stage.
        let i8cm_stage_ok =
            |dt: infr_core::DType, k: usize, n: usize| i8cm_xp_stage_ok(be_, dt, k, n);
        let gu_i8cm = i8cm_stage_ok(gdt, ne, gu_width)
            && (fused_gate_up || ungated || i8cm_stage_ok(udt, ne, nff));
        let down_i8cm = i8cm_stage_ok(ddt, nff, ne);
        let hi = be_.tuning().quant_q8_experts_hi;
        let gu_hi = hi
            && !gu_i8cm
            && crate::recorder::moe_mmq_hi_ok(gdt)
            && (fused_gate_up || ungated || crate::recorder::moe_mmq_hi_ok(udt));
        let down_hi = hi && !down_i8cm && crate::recorder::moe_mmq_hi_ok(ddt);
        let qha = if gu_hi {
            Some(pooled(pool, be_, "moe_qha", npad * (ne / 32) * 8)?)
        } else {
            None
        };
        let dha = if down_hi {
            Some(pooled(pool, be_, "moe_dha", npad * (nff / 32) * 8)?)
        } else {
            None
        };
        // The gate/up input rows quantized once each (`rows`), then gathered into the packed
        // `n_used`-fold slots: the same Q8 codes a per-slot quantize would write, at `rows` rows of
        // work instead of `n_pairs`.
        let qa_row = pooled(pool, be_, "moe_qa_row", rows * ne)?;
        let qda_row = pooled(pool, be_, "moe_qda_row", rows * (ne / 32) * 2)?;
        let qsa_row = pooled(pool, be_, "moe_qsa_row", rows * (ne / 32) * 2)?;
        let qha_row = if gu_hi {
            Some(pooled(pool, be_, "moe_qha_row", rows * (ne / 32) * 8)?)
        } else {
            None
        };
        ExpertActScratch::Int8(Box::new(Int8Scratch {
            qa,
            qda,
            qsa,
            qha,
            dqa,
            dda,
            dsa,
            dha,
            qa_row,
            qda_row,
            qsa_row,
            qha_row,
        }))
    };

    let buckets = Buckets {
        logits: pool[&logits].as_ref(),
        ids: pool[&ids].as_ref(),
        wts: pool[&wts].as_ref(),
        counts: pool[&counts].as_ref(),
        offsets: pool[&offsets].as_ref(),
        fill: pool[&fill].as_ref(),
        bucket_rows: pool[&bucket_rows].as_ref(),
        bucket_wts: pool[&bucket_wts].as_ref(),
        inv_pos: pool[&inv_pos].as_ref(),
        bucket_ids: bucket_ids.map(|k| pool[&k].as_ref()),
    };
    route_into_buckets(ffn, &buckets, rxb, n_pairs, rec)?;

    let pass = ExpertPass {
        xb,
        yb,
        n_pairs,
        ge,
        ue,
        ae,
        ye,
        act_scratch,
    };
    run_bucketed_experts(ffn, &buckets, &pass, rec, pool)?;
    Ok(())
}

/// The buffers the batched arm's routing fills: the router's output, and the assignments sorted
/// into per-expert buckets.
struct Buckets<'s> {
    logits: &'s dyn Buffer,
    ids: &'s dyn Buffer,
    wts: &'s dyn Buffer,
    counts: &'s dyn Buffer,
    offsets: &'s dyn Buffer,
    fill: &'s dyn Buffer,
    bucket_rows: &'s dyn Buffer,
    bucket_wts: &'s dyn Buffer,
    inv_pos: &'s dyn Buffer,
    bucket_ids: Option<&'s dyn Buffer>,
}

/// Run the router over every row and sort the (token, expert) assignments into per-expert buckets,
/// all on the GPU.
fn route_into_buckets(
    ffn: &MoeFfnCx<'_, '_>,
    buckets: &Buckets<'_>,
    rxb: &dyn Buffer,
    n_pairs: usize,
    rec: &Recorder<'_>,
) -> Result<()> {
    let &MoeFfnCx {
        graph,
        scratch,
        bindings,
        aliases,
        router,
        in_scale: _,
        down_scale,
        scale,
        norm_w,
        n_expert_groups,
        n_expert_groups_used,
        ep_band,
        r_ne,
        n_expert,
        n_used,
        rows,
        ep_lo,
        n_expert_local,
        gating_u32,
        bias_buf,
        has_bias,
        router_b,
        hash_buf,
        hash,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let &Buckets {
        logits,
        ids,
        wts,
        counts,
        offsets,
        fill,
        bucket_rows,
        bucket_wts,
        inv_pos,
        bucket_ids,
    } = buckets;
    // Router logits for all rows (on `router_x`, NOT `x`), then GPU routing.
    let rdt = graph.desc(router).dtype;
    let rw = r(router)?;
    rec.op_part(Part::Router);
    if native_dense_supported(rdt) {
        rec.linear_native(rdt, rw, 0, rxb, logits, rows, r_ne, n_expert);
    } else if matches!(rdt, infr_core::DType::F32) {
        rec.linear_f32(rw, rxb, logits, rows, r_ne, n_expert);
    } else {
        rec.linear(rw, rxb, logits, rows, r_ne, n_expert);
    }
    rec.op_part(Part::ExpertsGateUp);
    rec.moe_topk_biased(
        router_b,
        logits,
        ids,
        wts,
        bias_buf,
        rows,
        n_expert,
        n_used,
        scale,
        gating_u32,
        norm_w,
        has_bias,
        n_expert_groups,
        n_expert_groups_used,
        hash_buf,
        hash,
    )?;
    // EP: rewrite the global top-k ids into this rank's local shard indices before the
    // bucket sort (out-of-band → id 0, weight 0 — those assignments bucket harmlessly
    // and the weighted combine drops them). No-op off EP.
    if ep_band.is_some() {
        rec.moe_ep_band_remap(ids, wts, n_pairs, ep_lo, ep_lo + n_expert_local as u32);
    }
    rec.zero(counts, n_expert_local);
    // Clear the scatter's `fill` counters here (independent of `counts`) so the parallel
    // clear overlaps the count/scan rather than riding the 1-lane serial scan.
    rec.zero(fill, n_expert_local);
    rec.moe_bucket_count(ids, counts, n_pairs);
    rec.moe_bucket_scan(counts, offsets, n_expert_local);
    // Per-expert down_scale (diffusion-gemma) is baked into `bucket_wts` HERE (the
    // scatter already has the expert id in hand to index it) rather than as a separate
    // post-GEMM pass — `moe_scatter_reduce` then needs no changes at all, and the
    // scale multiply is exactly equivalent to `moe_accumulate_scaled`'s per-token
    // semantics since it's linear in the down output.
    let dsb: Option<&dyn Buffer> = match down_scale {
        Some(ds) => Some(r(ds)?),
        None => None,
    };
    match bucket_ids {
        Some(bucket_ids) => rec.moe_bucket_scatter_ids(
            ids,
            wts,
            offsets,
            fill,
            bucket_rows,
            bucket_wts,
            inv_pos,
            bucket_ids,
            dsb,
            n_pairs,
            n_used,
        ),
        None => rec.moe_bucket_scatter(
            ids,
            wts,
            offsets,
            fill,
            bucket_rows,
            bucket_wts,
            inv_pos,
            dsb,
            n_pairs,
            n_used,
        ),
    }
    Ok(())
}

/// Activation scratch for the bucketed expert GEMMs: gathered f32 rows for the float tile arm,
/// or the int8 arm's quantized rows, scales and optional outlier remainders.
enum ExpertActScratch {
    Float { xa: ScratchKey },
    Int8(Box<Int8Scratch>),
}

/// The int8 arm's scratch: the input rows `[rows, ne]` quantized once each (`rows`, not the
/// `n_used`-fold packed slots) into the `*_row` buffers, then gathered per `bucket_rows` slot
/// into the packed `qa`/... ones — a token's Q8 codes do not depend on the expert that reads
/// them — and the down stage's quantized packed activation (`dqa`/...).
struct Int8Scratch {
    qa: ScratchKey,
    qda: ScratchKey,
    qsa: ScratchKey,
    qha: Option<ScratchKey>,
    dqa: ScratchKey,
    dda: ScratchKey,
    dsa: ScratchKey,
    dha: Option<ScratchKey>,
    qa_row: ScratchKey,
    qda_row: ScratchKey,
    qsa_row: ScratchKey,
    qha_row: Option<ScratchKey>,
}

/// What the bucketed expert dispatches read and write besides the buckets: the operands, the
/// packed row count and the pooled scratch.
struct ExpertPass<'s> {
    xb: &'s dyn Buffer,
    yb: &'s dyn Buffer,
    n_pairs: usize,
    ge: ScratchKey,
    ue: Option<ScratchKey>,
    ae: ScratchKey,
    ye: ScratchKey,
    act_scratch: ExpertActScratch,
}

/// Gather the MoE per-token quantized buffers into the packed slot layout by `bucket_rows`:
/// packed row `r` copies token `bucket_rows[r]`'s row, through `gather_rows` (its group/stride
/// push constants pick row `r` for row `r`, and the token count bounds the index the shader
/// reads). The widths both batched arms' `moe_expert_gemm_widths_ok` gate (`ne % 64 == 0`)
/// guarantee keep every row a whole number of 4-byte words: `ne / 4` for the int8 codes,
/// `ne / 64` for an f16 scale row (`ne / 32` scale values), and `ne / 16` for an
/// outlier-remainder row (`ne / 32` `vec2`). The copy is declared to round what it writes as the
/// quantizer that produced its source did (`q`), so the GEMMs' precision report traces the
/// packed rows to that quantizer as it did to the fused `quant_q8_gather`.
pub(in crate::adapter) struct QuantRowGather<'a, 'r> {
    pub(in crate::adapter) rec: &'a Recorder<'r>,
    pub(in crate::adapter) bucket_rows: &'a dyn Buffer,
    pub(in crate::adapter) n_slots: usize,
    pub(in crate::adapter) n_tokens: usize,
    pub(in crate::adapter) q: Rounds,
}

impl QuantRowGather<'_, '_> {
    /// Copy one `n_tokens`-row buffer of `words` 4-byte words per row into `n_slots` packed rows.
    pub(in crate::adapter) fn copy(&self, src: &dyn Buffer, dst: &dyn Buffer, words: usize) {
        self.rec.gather_rows_rounded(
            src,
            self.bucket_rows,
            dst,
            self.n_slots as u32,
            0,
            words as u32,
            0,
            words as u32,
            self.n_slots as u32,
            self.n_slots as u32,
            0,
            self.n_tokens as u32,
            0.0,
            self.q,
        );
    }
}

/// Quantize the gathered rows, run the expert gate/up GEMMs, the activation and the down GEMM over
/// the buckets, and reduce back to one row per token.
fn run_bucketed_experts(
    ffn: &MoeFfnCx<'_, '_>,
    buckets: &Buckets<'_>,
    pass: &ExpertPass<'_>,
    rec: &Recorder<'_>,
    pool: &ScratchPool,
) -> Result<()> {
    let &MoeFfnCx {
        scratch,
        bindings,
        aliases,
        gate_exps,
        up_exps,
        down_exps,
        in_scale,
        ungated,
        weight_before,
        act,
        swiglu_clamp,
        gdt,
        udt,
        ddt,
        ne,
        n_used,
        nff,
        rows,
        gu_width,
        stride,
        down_stride,
        n_expert_local,
        residual,
        gate_exps_b,
        up_exps_b,
        down_exps_b,
        ..
    } = ffn;
    let r = |id: TensorId| resolve(scratch, bindings, aliases, id);
    let &Buckets {
        counts,
        offsets,
        bucket_rows,
        bucket_wts,
        inv_pos,
        ids,
        bucket_ids,
        ..
    } = buckets;
    let &ExpertPass {
        xb,
        yb,
        n_pairs,
        ge,
        ue,
        ae,
        ye,
        ref act_scratch,
    } = pass;
    let (gw, dw) = (r(if ungated { up_exps } else { gate_exps })?, r(down_exps)?);
    let q8_down = match act_scratch {
        ExpertActScratch::Float { .. } => None,
        ExpertActScratch::Int8(s) => Some((s.dqa, s.dda, s.dsa, s.dha)),
    };
    // `ae` stays allocated as an unread sink: the `-DQ8` shaders unconditionally write `y[i] = v`.
    let fuse_act_q8 = q8_down.is_some_and(|(_, _, _, dha)| {
        super::fuses_act_q8(act, ungated, dha.is_some(), n_pairs, nff)
    });
    // `Activation::SwigluOai`, over either gate/up layout, adding the expert biases by each packed
    // row's expert.
    let swiglu_oai = |gate_up: GateUp<'_>| {
        rec.swiglu_oai_mul(
            gate_up,
            ActBias {
                gate: gate_exps_b,
                up: up_exps_b,
                row_expert: bucket_ids,
            },
            pool[&ae].as_ref(),
            if fuse_act_q8 {
                q8_down.map(|(dqa, dda, dsa, _)| Q8Out {
                    qa: pool[&dqa].as_ref(),
                    dact: pool[&dda].as_ref(),
                    sact: pool[&dsa].as_ref(),
                })
            } else {
                None
            },
            n_pairs,
            nff,
        )
    };
    let i8cm_xp_ok = |dt: infr_core::DType, k: usize, n: usize, has_hi: bool| {
        !has_hi && i8cm_xp_stage_ok(ffn.be_, dt, k, n)
    };
    // Under EP, `moe_ep_band_remap` maps every out-of-band `(token, slot)` onto local expert 0
    // with weight 0, so local expert 0's bucket can hold up to `n_pairs = rows * n_used` rows
    // rather than at most `rows`. Size the expert GEMM M-tile grid for `n_pairs` under EP so no
    // bucket row past `rows.div_ceil(bm) * bm` is left uncomputed (uninitialized VRAM → NaN/garbage
    // in `moe_scatter_reduce`).
    let expert_grid_rows = if ffn.ep_band.is_some() { n_pairs } else { rows };
    match act_scratch {
        ExpertActScratch::Float { xa } => {
            rec.gather_rows(
                xb,
                bucket_rows,
                pool[xa].as_ref(),
                n_pairs as u32,
                0,
                ne as u32,
                0,
                ne as u32,
                1,
                1,
                0,
                rows as u32,
                0.0,
            );
            rec.matmul_kq_fma_experts(
                gdt,
                "expert_gateup",
                pool[xa].as_ref(),
                gw,
                0,
                stride,
                counts,
                offsets,
                pool[&ge].as_ref(),
                expert_grid_rows,
                ne,
                gu_width,
                n_expert_local,
                n_used,
            );
            if let Some(ue) = ue {
                rec.suppress_sync(true);
                rec.matmul_kq_fma_experts(
                    udt,
                    "expert_gateup",
                    pool[xa].as_ref(),
                    r(up_exps)?,
                    0,
                    stride,
                    counts,
                    offsets,
                    pool[&ue].as_ref(),
                    expert_grid_rows,
                    ne,
                    nff,
                    n_expert_local,
                    n_used,
                );
                rec.suppress_sync(false);
            }
        }
        ExpertActScratch::Int8(s) => {
            let (qa, qda, qsa, qha) = (s.qa, s.qda, s.qsa, s.qha);
            let (qa_row, qda_row, qsa_row, qha_row) = (s.qa_row, s.qda_row, s.qsa_row, s.qha_row);
            // Quantize every input row ONCE (`rows`, not the `n_used`-fold slot rows), then gather
            // the codes and scales into the packed layout by `bucket_rows`: a row's Q8 codes do not
            // depend on which expert reads it, so each packed row gets the bits the per-slot
            // `quant_q8_gather` wrote, at a fraction of the rows.
            let qh_row = qha_row.map(|k| pool[&k].as_ref());
            rec.quant_q8_with(
                xb,
                pool[&qa_row].as_ref(),
                pool[&qda_row].as_ref(),
                pool[&qsa_row].as_ref(),
                qh_row,
                rows,
                ne,
            );
            let q = Rounds::ActInt8(if qha.is_some() {
                crate::precision::Q8_OUTLIER
            } else {
                crate::precision::Q8_PLAIN
            });
            let gather = QuantRowGather {
                rec,
                bucket_rows,
                n_slots: n_pairs,
                n_tokens: rows,
                q,
            };
            gather.copy(pool[&qa_row].as_ref(), pool[&qa].as_ref(), ne / 4);
            gather.copy(pool[&qda_row].as_ref(), pool[&qda].as_ref(), ne / 64);
            gather.copy(pool[&qsa_row].as_ref(), pool[&qsa].as_ref(), ne / 64);
            if let (Some(qha_row), Some(qha)) = (qha_row, qha) {
                gather.copy(pool[&qha_row].as_ref(), pool[&qha].as_ref(), ne / 16);
            }
            let qh = qha.map(|k| pool[&k].as_ref());
            let gate_needs_sact = infr_core::tensor::moe_mmq_needs_sact(gdt);
            if i8cm_xp_ok(gdt, ne, gu_width, qh.is_some()) {
                rec.matmul_i8cm_kq_experts(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    pool[&qsa].as_ref(),
                    gw,
                    0,
                    stride,
                    counts,
                    offsets,
                    pool[&ge].as_ref(),
                    expert_grid_rows,
                    ne,
                    gu_width,
                    n_expert_local,
                    n_used,
                );
            } else {
                rec.matmul_mmq_experts_with(
                    gdt,
                    "expert_gateup",
                    pool[&qa].as_ref(),
                    pool[&qda].as_ref(),
                    gate_needs_sact.then(|| pool[&qsa].as_ref()),
                    qh,
                    gw,
                    0,
                    stride,
                    counts,
                    offsets,
                    pool[&ge].as_ref(),
                    expert_grid_rows,
                    ne,
                    gu_width,
                    n_expert_local,
                    n_used,
                );
            }
            if let Some(ue) = ue {
                // Split (qwen3moe, llama4): the up GEMM reads the same quantized activations
                // and writes its own buffer — disjoint from the gate GEMM, no barrier needed.
                let up_needs_sact = infr_core::tensor::moe_mmq_needs_sact(udt);
                rec.suppress_sync(true);
                if i8cm_xp_ok(udt, ne, nff, qh.is_some()) {
                    rec.matmul_i8cm_kq_experts(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        pool[&qsa].as_ref(),
                        r(up_exps)?,
                        0,
                        stride,
                        counts,
                        offsets,
                        pool[&ue].as_ref(),
                        expert_grid_rows,
                        ne,
                        nff,
                        n_expert_local,
                        n_used,
                    );
                } else {
                    rec.matmul_mmq_experts_with(
                        udt,
                        "expert_gateup",
                        pool[&qa].as_ref(),
                        pool[&qda].as_ref(),
                        up_needs_sact.then(|| pool[&qsa].as_ref()),
                        qh,
                        r(up_exps)?,
                        0,
                        stride,
                        counts,
                        offsets,
                        pool[&ue].as_ref(),
                        expert_grid_rows,
                        ne,
                        nff,
                        n_expert_local,
                        n_used,
                    );
                }
                rec.suppress_sync(false);
            }
        }
    }
    if let Some(ue) = ue {
        if let Some(ins) = in_scale {
            let insb = r(ins)?;
            let bids = bucket_ids.expect("batched: bucket_ids allocated when in_scale is Some");
            rec.moe_id_scale(pool[&ge].as_ref(), insb, bids, n_pairs, nff);
            rec.moe_id_scale(pool[&ue].as_ref(), insb, bids, n_pairs, nff);
        }
        // llama4 weight-before-FFN: fold the gate/up GEMM outputs' packed per-pair routing weight
        // (`bucket_wts`, indexed the same way `ge`/`ue` are packed) into the SiLU activation
        // dispatch itself; a non-Silu weight_before keeps the standalone `moe_weight_scale`
        // pre-pass (exact-equivalent to the CPU's input-side fold — see its doc).
        // `moe_scatter_reduce` below is told `prescaled` so it doesn't apply the weight a second
        // time.
        if weight_before && act != Activation::Silu {
            rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts, n_pairs, nff);
            rec.moe_weight_scale(pool[&ue].as_ref(), bucket_wts, n_pairs, nff);
        }
        if act == Activation::SwigluOai {
            swiglu_oai(GateUp::Split(pool[&ge].as_ref(), pool[&ue].as_ref()))?;
        } else if let Some((dqa, dda, dsa, _)) = q8_down.filter(|_| fuse_act_q8) {
            match act {
                Activation::Silu if weight_before => rec.silu_mul_q8_weight_before(
                    pool[&ge].as_ref(),
                    pool[&ue].as_ref(),
                    bucket_wts,
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                ),
                Activation::Silu => rec.silu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[&ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    swiglu_clamp,
                ),
                Activation::Gelu => rec.gelu_mul_q8(
                    pool[&ge].as_ref(),
                    pool[&ue].as_ref(),
                    0,
                    0,
                    nff,
                    0,
                    nff,
                    0,
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                ),
                Activation::Situ { beta, linear_beta } => rec.situ_mul_q8(
                    pool[&ge].as_ref(),
                    pool[&ue].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                    beta,
                    linear_beta,
                ),
                _ => unreachable!("only SiLU, GELU, and Situ fused Q8 builds are left"),
            }
        } else if weight_before && act == Activation::Silu {
            rec.silu_mul_weight_before(
                pool[&ge].as_ref(),
                pool[&ue].as_ref(),
                bucket_wts,
                pool[&ae].as_ref(),
                n_pairs * nff,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            );
        } else if act == Activation::ReluSquared {
            rec.relu2_mul(
                pool[&ge].as_ref(),
                pool[&ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
            );
        } else if let Activation::Situ { beta, linear_beta } = act {
            rec.situ_mul(
                pool[&ge].as_ref(),
                pool[&ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
                beta,
                linear_beta,
            );
        } else {
            rec.silu_mul(
                pool[&ge].as_ref(),
                pool[&ue].as_ref(),
                pool[&ae].as_ref(),
                n_pairs * nff,
                swiglu_clamp,
            );
        }
    } else if ungated {
        // Ungated: `ge` holds [n_pairs, nff] from the single `up_exps` GEMM above.
        if let Some(ins) = in_scale {
            let bids = bucket_ids.expect("batched: bucket_ids allocated when in_scale is Some");
            rec.moe_id_scale(pool[&ge].as_ref(), r(ins)?, bids, n_pairs, nff);
        }
        if weight_before {
            rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts, n_pairs, nff);
        }
        match act {
            Activation::ReluSquared if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.relu_squared_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::ReluSquared => rec.relu_squared(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Silu => rec.silu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::Gelu => rec.gelu(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs * nff,
                );
            }
            Activation::GeluErf => rec.gelu_erf(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                (n_pairs * nff) as u32,
            ),
            _ => {
                return Err(be(format!(
                    "vulkan adapter: ungated batched MoeFfn does not implement {act:?}"
                )));
            }
        }
    } else {
        // Fused: `ge` already holds [n_pairs, 2*nff] (gate half first, up half second
        // per row) from the single wide GEMM above. The SiLU weight_before path folds the
        // per-row routing weight into the activation dispatch; a non-Silu weight_before keeps
        // the standalone `moe_weight_scale` pre-pass.
        if let Some(ins) = in_scale {
            let bids = bucket_ids.expect("batched: bucket_ids allocated when in_scale is Some");
            rec.moe_id_scale(pool[&ge].as_ref(), r(ins)?, bids, n_pairs, gu_width);
        }
        if weight_before && act != Activation::Silu {
            rec.moe_weight_scale(pool[&ge].as_ref(), bucket_wts, n_pairs, gu_width);
        }
        match act {
            Activation::Silu if weight_before && fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8_weight_before(
                    pool[&ge].as_ref(),
                    bucket_wts,
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.silu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp,
                );
            }
            Activation::Gelu if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::Silu if weight_before => rec.silu_mul_fused_weight_before(
                pool[&ge].as_ref(),
                bucket_wts,
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Silu => rec.silu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp,
            ),
            Activation::Gelu => rec.gelu_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
            Activation::Sigmoid => {
                return Err(be(
                    "vulkan adapter: fused_gate_up batched MoeFfn Sigmoid unsupported",
                ));
            }
            Activation::ReluSquared => {
                rec.relu2_mul_fused(pool[&ge].as_ref(), pool[&ae].as_ref(), n_pairs, nff)
            }
            Activation::SwigluOai => swiglu_oai(GateUp::Fused(pool[&ge].as_ref()))?,
            Activation::Situ { beta, linear_beta } if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.situ_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    beta,
                    linear_beta,
                );
            }
            Activation::Situ { beta, linear_beta } => rec.situ_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                beta,
                linear_beta,
            ),
            Activation::GeluErf if fuse_act_q8 => {
                let (dqa, dda, dsa, _) = q8_down.expect("fuse_act_q8 requires int8 down scratch");
                rec.gelu_erf_mul_fused_q8(
                    pool[&ge].as_ref(),
                    pool[&ae].as_ref(),
                    pool[&dqa].as_ref(),
                    pool[&dda].as_ref(),
                    pool[&dsa].as_ref(),
                    n_pairs,
                    nff,
                    swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
                );
            }
            Activation::GeluErf => rec.gelu_erf_mul_fused(
                pool[&ge].as_ref(),
                pool[&ae].as_ref(),
                n_pairs,
                nff,
                swiglu_clamp.map(infr_core::graph::SwigluClamp::limit),
            ),
        }
    }
    rec.op_part(Part::ExpertsDown);
    if let Some((dqa, dda, dsa, dha)) = q8_down {
        let dh = dha.map(|k| pool[&k].as_ref());
        if !fuse_act_q8 {
            rec.quant_q8_with(
                pool[&ae].as_ref(),
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                dh,
                n_pairs,
                nff,
            );
        }
        // The min-carrying down formats (Q4_K/Q5_K's K-quant min, Q5_1/Q4_1's legacy min)
        // bind `sact` — the rest of `MOE_MMQ_DTYPES` are symmetric (no min), and Q2_K
        // self-computes its own min term in-shader (see the gate/up `_needs_sact` comment
        // above), same as the per-token path's dtype-gated `sact` use.
        let down_needs_sact = infr_core::tensor::moe_mmq_needs_sact(ddt);
        if i8cm_xp_ok(ddt, nff, ne, dh.is_some()) {
            rec.matmul_i8cm_kq_experts(
                ddt,
                "expert_down",
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                pool[&dsa].as_ref(),
                dw,
                0,
                down_stride,
                counts,
                offsets,
                pool[&ye].as_ref(),
                expert_grid_rows,
                nff,
                ne,
                n_expert_local,
                n_used,
            );
        } else {
            rec.matmul_mmq_experts_with(
                ddt,
                "expert_down",
                pool[&dqa].as_ref(),
                pool[&dda].as_ref(),
                down_needs_sact.then(|| pool[&dsa].as_ref()),
                dh,
                dw,
                0,
                down_stride,
                counts,
                offsets,
                pool[&ye].as_ref(),
                expert_grid_rows,
                nff,
                ne,
                n_expert_local,
                n_used,
            );
        }
    } else {
        rec.matmul_kq_fma_experts(
            ddt,
            "expert_down",
            pool[&ae].as_ref(),
            dw,
            0,
            down_stride,
            counts,
            offsets,
            pool[&ye].as_ref(),
            expert_grid_rows,
            nff,
            ne,
            n_expert_local,
            n_used,
        );
    }
    let residual_in = match residual {
        Some((res, dst_is_a)) => Some((r(res)?, dst_is_a)),
        None => None,
    };
    if let Some(bias) = down_exps_b {
        rec.moe_scatter_reduce_bias(
            pool[&ye].as_ref(),
            bucket_wts,
            inv_pos,
            DownBias { bias, ids },
            residual_in,
            yb,
            rows,
            ne,
            n_used,
        );
        return Ok(());
    }
    match residual_in {
        Some((res, dst_is_a)) => rec.moe_scatter_reduce_res(
            pool[&ye].as_ref(),
            bucket_wts,
            inv_pos,
            res,
            yb,
            rows,
            ne,
            n_used,
            weight_before,
            dst_is_a,
        ),
        None => rec.moe_scatter_reduce(
            pool[&ye].as_ref(),
            bucket_wts,
            inv_pos,
            yb,
            rows,
            ne,
            n_used,
            weight_before,
        ),
    }
    Ok(())
}
