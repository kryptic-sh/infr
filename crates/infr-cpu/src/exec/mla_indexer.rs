//! Fused CPU execution of the DeepSeek MLA key-row fold, the indexer key/query folds and the fused
//! lightning-indexer top-k mask. Every method mirrors the split ops' exact arithmetic so fused
//! results are bit-identical.

use super::*;
use infr_core::fusion::{IndexerKvWrite, MlaKvNormRope};

impl CpuBackend {
    pub(super) fn op_mla_kv_norm_rope(&self, cx: ExecCtx<'_>, plan: MlaKvNormRope) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        // The absorbed `WriteKv` sits five ops past the anchor `RmsNorm`.
        let kv_round = emu.map_or(
            infr_core::precision::Round::None,
            |(e, phase, id, forward)| e.kv_source(phase, id, forward, (op_idx + 5) as u32),
        );
        let weight = self.weight_reader(g, bindings);
        let (rows, key_len, kv_lora, qk_rope) = (
            plan.rows as usize,
            plan.key_len as usize,
            plan.kv_lora as usize,
            plan.qk_rope as usize,
        );
        let xs = &vals[plan.src.0 as usize];
        let ws = weight(plan.weight)?;
        let pos_vals = &vals[plan.positions.0 as usize];
        let ff_vals = plan.freq_factors.map(|f| vals[f.0 as usize].as_slice());
        let freqs = self.rope_freqs(plan.theta, qk_rope);
        let hf = qk_rope / 2;
        let mut out = vec![0f32; rows * key_len];
        for r in 0..rows {
            let xrow = &xs[r * key_len..(r + 1) * key_len];
            let kv = &xrow[..kv_lora];
            let ss: f32 = (0..kv_lora).map(|i| kv[i] * kv[i]).sum::<f32>() / kv_lora as f32;
            let s = 1.0 / (ss + plan.eps).sqrt();
            for i in 0..kv_lora {
                out[r * key_len + i] = kv[i] * s * ws[i];
            }
            let p0 = pos_vals[r];
            let orow = &mut out[r * key_len + kv_lora..(r + 1) * key_len];
            for p in 0..hf {
                let (sn, c) = math::rope_sin_cos(p0, freqs[p], ff_vals.map(|ff| ff[p]));
                let a = xrow[kv_lora + 2 * p];
                let bb = xrow[kv_lora + 2 * p + 1];
                orow[2 * p] = a * c - bb * sn;
                orow[2 * p + 1] = a * sn + bb * c;
            }
        }
        self.store_kv_rows(
            g,
            bindings,
            dots,
            plan.cache,
            rows,
            key_len,
            plan.pos as usize,
            &out,
            0,
            key_len,
            None,
            kv_round,
        )
    }

    pub(super) fn op_indexer_kv_write(&self, cx: ExecCtx<'_>, plan: IndexerKvWrite) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        // The absorbed `WriteKv` sits two ops past the anchor `LayerNorm`.
        let kv_round = emu.map_or(
            infr_core::precision::Round::None,
            |(e, phase, id, forward)| e.kv_source(phase, id, forward, (op_idx + 2) as u32),
        );
        let weight = self.weight_reader(g, bindings);
        let (rows, hd, rd) = (
            plan.rows as usize,
            plan.head_dim as usize,
            plan.rope_dim as usize,
        );
        let xs = &vals[plan.x.0 as usize];
        let ws = weight(plan.weight)?;
        let bs = weight(plan.bias)?;
        let pos_vals = &vals[plan.positions.0 as usize];
        let ff_vals = plan.freq_factors.map(|f| vals[f.0 as usize].as_slice());
        let freqs = self.rope_freqs(plan.theta, rd);
        let hf = rd / 2;
        let mut out = vec![0f32; rows * hd];
        for r in 0..rows {
            let xrow = &xs[r * hd..(r + 1) * hd];
            let mean = xrow.iter().sum::<f32>() / hd as f32;
            let var = xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / hd as f32;
            let s = 1.0 / (var + plan.eps).sqrt();
            let orow = &mut out[r * hd..(r + 1) * hd];
            for i in 0..hd {
                orow[i] = (xrow[i] - mean) * s * ws[i] + bs[i];
            }
            let p0 = pos_vals[r];
            for p in 0..hf {
                let (sn, c) = math::rope_sin_cos(p0, freqs[p], ff_vals.map(|ff| ff[p]));
                let a = orow[p];
                let bb = orow[p + hf];
                orow[p] = a * c - bb * sn;
                orow[p + hf] = a * sn + bb * c;
            }
        }
        self.store_kv_rows(
            g,
            bindings,
            dots,
            plan.cache,
            rows,
            hd,
            plan.pos as usize,
            &out,
            0,
            hd,
            None,
            kv_round,
        )
    }

    pub(super) fn op_rope_gain(&self, cx: ExecCtx<'_>, op: &Op, mul_op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            rc,
            ..
        } = cx;
        let weight = self.weight_reader(g, bindings);
        let Op::Rope {
            x,
            positions,
            dst,
            rows,
            n_head,
            head_dim,
            rope_dim,
            theta,
            freq_factors,
            neox,
            x_stride,
            x_off,
            bias,
            ..
        } = *op
        else {
            unreachable!("`op_rope_gain` expects `Op::Rope`")
        };
        let Op::MulVec {
            vec: vecid,
            rows: mul_rows,
            n: mul_n,
            ..
        } = *mul_op
        else {
            unreachable!("`op_rope_gain` expects `Op::MulVec`")
        };
        crate::op_tap::record(crate::op_tap::TappedOp::MulVec {
            rows: mul_rows,
            n: mul_n,
        });
        let (rows, nh, hd, rd) = (
            rows as usize,
            n_head as usize,
            head_dim as usize,
            rope_dim as usize,
        );
        let src_stride = if x_stride == 0 {
            nh * hd
        } else {
            x_stride as usize
        };
        let x_off = x_off as usize;
        let xs = &vals[x.0 as usize];
        let pos = &vals[positions.0 as usize];
        let ff_vals = freq_factors.map(|f| vals[f.0 as usize].as_slice());
        let bs = bias.map(weight).transpose()?;
        let vv = weight(vecid)?;
        let mut out = rc.for_overwrite(rows * nh * hd);
        let hf = rd / 2;
        let freqs = self.rope_freqs(theta, rd);
        self.pool()
            .for_chunks_mut(&mut out, nh * hd, 1, &|r, orow| {
                let p0 = pos[r];
                let sc: Vec<(f32, f32)> = (0..hf)
                    .map(|p| math::rope_sin_cos(p0, freqs[p], ff_vals.map(|ff| ff[p])))
                    .collect();
                let row_base = r * src_stride + x_off;
                for h in 0..nh {
                    let b = h * hd;
                    for i in 0..hd {
                        let src = xs[row_base + b + i];
                        orow[b + i] = match &bs {
                            Some(bs) => src + bs[b + i],
                            None => src,
                        };
                    }
                    for (p, &(s, c)) in sc.iter().enumerate() {
                        let (i0, i1) = if neox {
                            (p, p + hf)
                        } else {
                            (2 * p, 2 * p + 1)
                        };
                        let a = orow[b + i0];
                        let bb = orow[b + i1];
                        orow[b + i0] = a * c - bb * s;
                        orow[b + i1] = a * s + bb * c;
                    }
                    for i in 0..hd {
                        orow[b + i] *= vv[i];
                    }
                }
            });
        rc.set(vals, dst.0 as usize, out);
        Ok(())
    }

    pub(super) fn op_indexer_topk_mask<const CAPPED: bool>(
        &self,
        cx: ExecCtx<'_>,
        indexer_op: &Op,
        mask_op: &Op,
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
            dots,
            emu,
            op_idx,
            reference,
            prof_ops,
            moe_counts,
            moe_counts_dump,
        } = cx;
        self.op_lightning_indexer::<CAPPED>(
            ExecCtx {
                g,
                bindings,
                vals: &mut *vals,
                rc: &mut *rc,
                kept_experts: &mut *kept_experts,
                q8_cache: &mut *q8_cache,
                q8_32_cache: &mut *q8_32_cache,
                fusion,
                dots,
                emu,
                op_idx,
                reference,
                prof_ops,
                moe_counts,
                moe_counts_dump,
            },
            indexer_op,
        )?;
        // `TopkMask` is the op immediately after the anchor `LightningIndexer` (`plan_indexer_mask`
        // matches only adjacent ops).
        let mask_idx = op_idx + 1;
        self.op_topk_mask(
            ExecCtx {
                g,
                bindings,
                vals,
                rc,
                kept_experts,
                q8_cache,
                q8_32_cache,
                fusion,
                dots,
                emu,
                op_idx: mask_idx,
                reference,
                prof_ops,
                moe_counts,
                moe_counts_dump,
            },
            mask_op,
        )
    }
}
