//! `Op::WriteKv`: the append of new rows to a persistent KV cache.

use super::*;
use crate::kernels::{Q8_0_BYTES, Q8_0_QK};

impl CpuBackend {
    pub(super) fn op_write_kv(&self, cx: ExecCtx<'_>, op: &Op) -> Result<()> {
        let ExecCtx {
            g,
            bindings,
            vals,
            dots,
            emu,
            op_idx,
            ..
        } = cx;
        let Op::WriteKv {
            src,
            cache,
            rows,
            row_stride,
            pos,
            src_off,
            src_stride,
            bias,
        } = *op
        else {
            unreachable!("`exec_op` sends only `Op::WriteKv` here")
        };
        let (rows, rs, pos) = (rows as usize, row_stride as usize, pos as usize);
        let src_off = src_off as usize;
        let src_stride = if src_stride == 0 {
            rs
        } else {
            src_stride as usize
        };
        // The emulated reference stores the source as the GPU's store read it: the
        // f16 a fused RoPE wrote, say, rather than the f32 this graph holds.
        let kv_round = emu.map_or(
            infr_core::precision::Round::None,
            |(e, phase, id, forward)| e.kv_source(phase, id, forward, op_idx as u32),
        );
        let weight = self.weight_reader(g, bindings);
        let bias_vals = match bias {
            Some(b) => Some(weight(b)?.to_vec()),
            None => None,
        };
        self.store_kv_rows(
            g,
            bindings,
            dots,
            cache,
            rows,
            rs,
            pos,
            &vals[src.0 as usize],
            src_off,
            src_stride,
            bias_vals.as_deref(),
            kv_round,
        )
    }

    /// Store `rows` rows of `src_vals` (with `src_off`/`src_stride`, optional additive bias and
    /// optional reference rounding) into the persistent KV `cache` at row `pos`. Shared by
    /// `Op::WriteKv` and the fused key-row writes.
    #[expect(
        clippy::too_many_arguments,
        reason = "cache geometry, source view, bias and rounding"
    )]
    pub(super) fn store_kv_rows(
        &self,
        g: &Graph,
        bindings: &infr_core::backend::Bindings<'_>,
        dots: Dots,
        cache: TensorId,
        rows: usize,
        rs: usize,
        pos: usize,
        src_vals: &[f32],
        src_off: usize,
        src_stride: usize,
        bias_vals: Option<&[f32]>,
        kv_round: infr_core::precision::Round,
    ) -> Result<()> {
        let packed: Option<Vec<f32>> = if bias_vals.is_some() || src_stride != rs || src_off != 0 {
            let mut v = vec![0f32; rows * rs];
            for r in 0..rows {
                let sb = r * src_stride + src_off;
                let db = r * rs;
                for c in 0..rs {
                    let base = src_vals[sb + c];
                    v[db + c] = match bias_vals {
                        Some(b) => base + b[c],
                        None => base,
                    };
                }
            }
            Some(v)
        } else {
            None
        };
        let rounded: Vec<f32>;
        let s: &[f32] = match kv_round {
            infr_core::precision::Round::None => match &packed {
                Some(v) => v.as_slice(),
                None => src_vals,
            },
            r => {
                let base: &[f32] = packed.as_deref().unwrap_or(src_vals);
                rounded = base
                    .iter()
                    .map(|&v| infr_core::emulate::round(r, v))
                    .collect();
                &rounded
            }
        };
        // Write the new row(s) straight into the persistent KV buffer — only `rows` rows
        // touched, not the whole `max_ctx`-sized cache. The cache's dtype, read from the
        // graph, picks how a row is stored: cast to f16 or bf16, quantized to Q8_0, a
        // TurboQuant or a `kvquant` format, and otherwise copied as f32.
        let buf = bound(g, bindings, cache)?;
        let mut d = cpu_buf(buf).owned();
        // SWA ring cache: position p lands at row p % cap_rows — the ring only ever
        // recycles rows whose positions the sliding-window mask already excludes (see
        // the seam runner's ring sizing), so this is exact. A write crossing the wrap
        // splits into two contiguous segments `(src_row, dst_row, n_rows)`; on a
        // full-context cache pos < cap_rows and segment 0 is the whole write.
        let cap_rows = g.desc(cache).numel() / rs.max(1);
        let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
        let segs: [(usize, usize, usize); 2] = if cap_rows > 0 && pos_r + rows > cap_rows {
            let r1 = cap_rows - pos_r;
            [(0, pos_r, r1), (r1, 0, rows - r1)]
        } else {
            [(0, pos_r, rows), (0, 0, 0)]
        };
        for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
            let s = &s[sr * rs..sr * rs + nr * rs];
            let base = dr * rs;
            let n = nr * rs;
            match g.desc(cache).dtype {
                DType::F16 => {
                    let dst = &mut d[base * 2..(base + n) * 2];
                    if let Ok(df) = bytemuck::try_cast_slice_mut::<u8, u16>(dst) {
                        dots.f16_from_f32(df, &s[..n]);
                    } else {
                        let mut tmp = vec![0u16; n];
                        dots.f16_from_f32(&mut tmp, &s[..n]);
                        dst.copy_from_slice(bytemuck::cast_slice(&tmp));
                    }
                }
                DType::Q8_0 => {
                    // `base`/`n` are element counts and rows are 32-aligned (the runner
                    // gates on it), so blocks never straddle a write.
                    debug_assert!(base.is_multiple_of(Q8_0_QK) && n.is_multiple_of(Q8_0_QK));
                    let off = base / Q8_0_QK * Q8_0_BYTES;
                    crate::kvquant::quantize_q8_0_row(
                        &s[..n],
                        &mut d[off..off + n / Q8_0_QK * Q8_0_BYTES],
                    );
                }
                DType::Bf16 => {
                    let dst = &mut d[base * 2..(base + n) * 2];
                    if let Ok(df) = bytemuck::try_cast_slice_mut::<u8, u16>(dst) {
                        for (o, &v) in df.iter_mut().zip(&s[..n]) {
                            *o = half::bf16::from_f32(v).to_bits();
                        }
                    } else {
                        for (o, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(&s[..n]) {
                            *o = half::bf16::from_f32(v).to_le_bytes();
                        }
                    }
                }
                dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
                    // TurboQuant: each 128-elem group (a head_dim slice) → one block
                    // (L2-norm + WHT + 2/3/4-bit PolarQuant). base/n are 128-aligned (the
                    // runner gates head_dim%128), so blocks never straddle a write.
                    debug_assert!(
                        base.is_multiple_of(crate::turbo::QK) && n.is_multiple_of(crate::turbo::QK)
                    );
                    let bb = crate::turbo::block_bytes(dt);
                    let blk0 = base / crate::turbo::QK;
                    for b in 0..n / crate::turbo::QK {
                        let off = (blk0 + b) * bb;
                        crate::turbo::quantize_block(
                            dt,
                            &s[b * crate::turbo::QK..b * crate::turbo::QK + crate::turbo::QK],
                            &mut d[off..off + bb],
                        );
                    }
                }
                dt if crate::kvquant::supported(dt) => {
                    // Mainline low-bit KV quants (q4_0/q4_1/q5_0/q5_1/iq4_nl): quantize the
                    // f32 activations into 32-elem blocks. base/n are 32-aligned (kv_align_ok).
                    let qk = crate::kvquant::QK;
                    debug_assert!(base.is_multiple_of(qk) && n.is_multiple_of(qk));
                    let bb = infr_gguf::nbytes(dt, qk);
                    let off = (base / qk) * bb;
                    crate::kvquant::quantize_row(dt, &s[..n], &mut d[off..off + n / qk * bb]);
                }
                _ => {
                    let dst = &mut d[base * 4..(base + n) * 4];
                    if let Ok(df) = bytemuck::try_cast_slice_mut::<u8, f32>(dst) {
                        df.copy_from_slice(&s[..n]);
                    } else {
                        dst.copy_from_slice(bytemuck::cast_slice(&s[..n]));
                    }
                }
            }
        }
        Ok(())
    }
}
