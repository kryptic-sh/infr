//! `run_op`'s arm for the KV-cache write.

use super::*;

/// Refuse an `Op::WriteKv` whose row count exceeds its KV cache capacity (`cache_elems` declared
/// elements, rows `rs` wide) or whose element/row index would overflow the writers' 32-bit counters.
/// Metal's KV writers treat every cache as a ring (`pos % cap_rows`), so a write at `pos >= cap_rows`
/// or crossing the wrap boundary is valid as long as `rows <= cap_rows`.
pub(super) fn check_kv_write(
    cache_elems: usize,
    rows: usize,
    rs: usize,
    _pos: usize,
    _dynamic_pos: bool,
) -> std::result::Result<(), String> {
    let cap_rows = cache_elems / rs.max(1);
    if (rows > 0 && cap_rows == 0) || rows > cap_rows {
        return Err(format!(
            "metal Op::WriteKv: {rows} rows exceed the KV cache's {cap_rows} rows \
             (row width {rs})"
        ));
    }
    policy::check_kv_index(rows, cap_rows, rs)
}

impl MetalBackend {
    pub(super) fn write_kv(&self, cx: RunCtx<'_, '_>, op: &Op) -> Result<()> {
        let RunCtx { g, bindings, r, .. } = cx;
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
            unreachable!("`run_op` sends only `Op::WriteKv` here");
        };
        policy::check_implemented_fields(op).map_err(Error::Unsupported)?;
        // Stateful cast-copy of `rows` rows into the persistent KV buffer, on the GPU so it
        // stays in the batch (a host write would force a per-layer flush). Metal's hazard
        // tracking orders this write before the Attention that reads the same cache buffer.
        let (rows, rs, mut pos) = (rows as usize, row_stride as usize, pos as usize);
        if let (Some(dp), 1) = (r.dynpos, rows) {
            pos = dp as usize;
        }
        let eff_stride = if src_stride == 0 {
            rs
        } else {
            src_stride as usize
        };
        if rows > 0 {
            let need = (rows - 1)
                .checked_mul(eff_stride)
                .and_then(|v| v.checked_add(src_off as usize))
                .and_then(|v| v.checked_add(rs))
                .ok_or_else(|| {
                    Error::Backend("metal Op::WriteKv: strided source range overflow".into())
                })?;
            if g.desc(src).numel() < need {
                return Err(Error::Backend(format!(
                    "metal Op::WriteKv: src holds {} elements, need {need}",
                    g.desc(src).numel()
                )));
            }
        }
        if let Some(b_id) = bias
            && g.desc(b_id).numel() < rs
        {
            return Err(Error::Backend(format!(
                "metal Op::WriteKv: bias holds {} elements, need {rs}",
                g.desc(b_id).numel()
            )));
        }
        let bsrc = self.ensure_device(r, src)?;
        let bbias = bias
            .map(|b_id| self.weight_buf(b_id, CacheUse::NonLinear, g, bindings))
            .transpose()?;
        let bias_buf: &MtlBuffer = bbias.as_deref().unwrap_or_else(|| bsrc.as_ref());
        let has_bias = u32::from(bias.is_some());
        let cbuf = metal_buf(
            bindings
                .get(cache)
                .expect("metal backend: unbound KV cache"),
        );
        let cap_rows = g.desc(cache).numel() / rs.max(1);
        check_kv_write(g.desc(cache).numel(), rows, rs, pos, r.posbuf.is_some())
            .map_err(Error::Unsupported)?;
        let n = rows * rs;
        let dt = g.desc(cache).dtype;
        if let Some(posbuf) = r.posbuf.clone() {
            // Recording a replay tape: the row offset comes from the positions buffer wrapped
            // modulo `cap_rows` (the baked `pos` is this token's only) — block quants run one
            // thread per block.
            let kern = match dt {
                DType::Q8_0 => "writekv_dyn_q8",
                DType::Q4_0 => "writekv_dyn_q4_0",
                DType::Q4_1 => "writekv_dyn_q4_1",
                DType::Q5_0 => "writekv_dyn_q5_0",
                DType::Q5_1 => "writekv_dyn_q5_1",
                DType::Iq4Nl => "writekv_dyn_iq4_nl",
                DType::Bf16 => "writekv_dyn_bf16",
                DType::F32 => "writekv_dyn_f32",
                _ => "writekv_dyn_f16",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = Vec::with_capacity(24);
            for w in [
                n as u32,
                rs as u32,
                src_off,
                src_stride,
                has_bias,
                cap_rows as u32,
            ] {
                p.extend_from_slice(&w.to_ne_bytes());
            }
            let threads = if matches!(
                dt,
                DType::Q8_0 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl
            ) {
                n / 32
            } else {
                n
            };
            self.encode_w(
                r,
                &pso,
                &[bsrc.as_ref(), &cbuf.raw, &posbuf, bias_buf],
                1 << 1,
                &p,
                threads,
            );
        } else {
            // Static per-token write: one thread per block (32-elem blocks, 128 for turbo)
            // or per element (dense). Each row wraps modulo `cap_rows` internally so SWA ring
            // writes across the wrap boundary land in a single dispatch.
            let kern = match dt {
                DType::Q8_0 => "writekv_q8",
                DType::F16 => "writekv_f16",
                DType::Q4_0 => "writekv_q4_0",
                DType::Q4_1 => "writekv_q4_1",
                DType::Q5_0 => "writekv_q5_0",
                DType::Q5_1 => "writekv_q5_1",
                DType::Iq4Nl => "writekv_iq4_nl",
                DType::Bf16 => "writekv_bf16",
                DType::Turbo2 => "writekv_turbo2",
                DType::Turbo3 => "writekv_turbo3",
                DType::Turbo4 => "writekv_turbo4",
                _ => "writekv_f32",
            };
            let pso = self.pipelines.get(kern)?;
            let mut p = Vec::with_capacity(28);
            for w in [
                n as u32,
                (pos % cap_rows.max(1)) as u32,
                rs as u32,
                src_off,
                src_stride,
                has_bias,
                cap_rows as u32,
            ] {
                p.extend_from_slice(&w.to_ne_bytes());
            }
            // One thread per block for a block quant or turbo, one per element otherwise. The
            // write mask names binding 1, the cache, for the replay tape's barriers.
            let threads = match dt {
                DType::Q8_0
                | DType::Q4_0
                | DType::Q4_1
                | DType::Q5_0
                | DType::Q5_1
                | DType::Iq4Nl => n / 32,
                DType::Turbo2 | DType::Turbo3 | DType::Turbo4 => n / 128,
                _ => n,
            };
            self.encode_w(
                r,
                &pso,
                &[bsrc.as_ref(), &cbuf.raw, bias_buf],
                1 << 1,
                &p,
                threads,
            );
        }
        Ok(())
    }
}
