//! GQA-packed, split-KV cooperative flash attention (`attnflash2_gqa_f16kv_*` and its reduction
//! kernel `attnflash2_gqa_reduce_f32`).

use super::attention::AttnCall;
use super::*;

/// Pooled scratch tag for partial unnormalized outputs `[n_splits, rows, n_head, head_dim]`.
const SCRATCH_GQA_PARTIAL_O: u8 = 33;
/// Pooled scratch tag for partial `(max, sum)` pairs `[n_splits, rows, n_head, 2]`.
const SCRATCH_GQA_PARTIAL_ML: u8 = 34;

/// 1:1 `#[repr(C)]` layout with `struct AttnGqaParams` in `shaders/attention.metal`.
#[repr(C)]
struct AttnGqaParams {
    rows: u32,
    n_head: u32,
    n_kv: u32,
    scale: f32,
    pos: u32,
    n_splits: u32,
}

impl AttnGqaParams {
    fn to_bytes(&self) -> [u8; 24] {
        let mut out = [0u8; 24];
        let words = [
            self.rows,
            self.n_head,
            self.n_kv,
            self.scale.to_bits(),
            self.pos,
            self.n_splits,
        ];
        for (i, w) in words.into_iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

/// 1:1 `#[repr(C)]` layout with `struct AttnReduceParams` in `shaders/attention.metal`.
#[repr(C)]
struct AttnReduceParams {
    rows: u32,
    n_head: u32,
    head_dim: u32,
    n_splits: u32,
}

impl AttnReduceParams {
    fn to_bytes(&self) -> [u8; 16] {
        let mut out = [0u8; 16];
        for (i, w) in [self.rows, self.n_head, self.head_dim, self.n_splits]
            .into_iter()
            .enumerate()
        {
            out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_ne_bytes());
        }
        out
    }
}

impl MetalBackend {
    /// GQA-packed, split-KV cooperative flash attention over an f16 cache view (`n_splits == 1`
    /// writes `dst` directly; `n_splits > 1` reduces scratch partials via
    /// `attnflash2_gqa_reduce_f32`).
    pub(super) fn attention_gqa_split(
        &self,
        r: &mut Resident,
        a: &AttnCall<'_>,
        kern: &'static str,
        n_splits: usize,
        k_raw: &MtlBuffer,
        v_raw: &MtlBuffer,
    ) -> Result<()> {
        let &AttnCall {
            rows,
            nh,
            nkv,
            hd,
            scale,
            pos,
            dst,
            ref bq,
            ref bd,
            ..
        } = a;
        let pso = self.pipelines.get(kern)?;
        let gqa = nh / nkv;
        let ntq = (rows * gqa).div_ceil(policy::ATTN_GQA_QT);
        let params = AttnGqaParams {
            rows: rows as u32,
            n_head: nh as u32,
            n_kv: nkv as u32,
            scale,
            pos,
            n_splits: n_splits as u32,
        };
        let tgs = nkv * ntq * n_splits;
        if n_splits > 1 {
            let partial_o = self.scratch_buf(n_splits * rows * nh * hd, SCRATCH_GQA_PARTIAL_O)?;
            let partial_ml = self.scratch_buf(n_splits * rows * nh * 2, SCRATCH_GQA_PARTIAL_ML)?;
            self.encode_tg_w(
                r,
                &pso,
                &[
                    bq.as_ref(),
                    k_raw,
                    v_raw,
                    bd.as_ref(),
                    partial_o.as_ref(),
                    partial_ml.as_ref(),
                ],
                (1 << 4) | (1 << 5),
                &params.to_bytes(),
                tgs * 128,
                128,
            );
            let red_pso = self.pipelines.get("attnflash2_gqa_reduce_f32")?;
            let red_params = AttnReduceParams {
                rows: rows as u32,
                n_head: nh as u32,
                head_dim: hd as u32,
                n_splits: n_splits as u32,
            };
            self.encode_tg_w(
                r,
                &red_pso,
                &[partial_o.as_ref(), partial_ml.as_ref(), bd.as_ref()],
                1 << 2,
                &red_params.to_bytes(),
                rows * nh * 32,
                32,
            );
        } else {
            // Slots 4 and 5 (`partial_o`/`partial_ml`) are unread when `n_splits == 1`;
            // bind `bd` as a valid placeholder so no scratch allocation is needed.
            self.encode_tg_w(
                r,
                &pso,
                &[
                    bq.as_ref(),
                    k_raw,
                    v_raw,
                    bd.as_ref(),
                    bd.as_ref(),
                    bd.as_ref(),
                ],
                1 << 3,
                &params.to_bytes(),
                tgs * 128,
                128,
            );
        }
        r.loc[dst.0 as usize] = Loc::Device;
        Ok(())
    }
}
