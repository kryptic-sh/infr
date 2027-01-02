//! Multi-threadgroup split-KV decode attention for under-subscribed `f16` `head_dim = 256` launches.

use super::attention::AttnCall;
use super::*;

/// Threads per threadgroup of `attnvec_split_f16kv_hd256` and `attnvec_dyn_split_f16kv_hd256`.
const DECODE_SPLIT_THREADS: usize = 8 * 32;
/// Threads per threadgroup of `attnvec_split_reduce_f32`.
const DECODE_SPLIT_REDUCE_THREADS: usize = 32;
/// Pooled scratch tag for partial unnormalized outputs `[n_splits, n_head, head_dim]`.
const SCRATCH_PARTIAL_O: u8 = 31;
/// Pooled scratch tag for partial `(max, sum)` pairs `[n_splits, n_head, 2]`.
const SCRATCH_PARTIAL_ML: u8 = 32;

impl MetalBackend {
    /// Dispatch the split-KV + reduce pair for an eligible under-subscribed `f16` `head_dim = 256`
    /// single-row attention launch (static when `posbuf` is `None`, dynamic-position replay when
    /// `Some`). Returns `Ok(false)` with nothing encoded when the shape or pipeline thread caps
    /// leave the call on the single-threadgroup `attnvec` kernel.
    pub(super) fn try_attention_decode_split(
        &self,
        r: &mut Resident,
        a: &AttnCall<'_>,
        f16: bool,
        k_raw: &MtlBuffer,
        v_raw: &MtlBuffer,
        posbuf: Option<&MtlBuffer>,
    ) -> Result<bool> {
        let Some(n_splits) =
            policy::decode_split_splits(f16, a.rows, a.nh, a.hd, a.window as usize)
        else {
            return Ok(false);
        };
        let kern = if posbuf.is_some() {
            "attnvec_dyn_split_f16kv_hd256"
        } else {
            "attnvec_split_f16kv_hd256"
        };
        let reduce_kern = "attnvec_split_reduce_f32";
        let split_ok = self
            .pipelines
            .get(kern)
            .is_ok_and(|pl| pl.max_total_threads_per_threadgroup() >= DECODE_SPLIT_THREADS as u64);
        let reduce_ok = self.pipelines.get(reduce_kern).is_ok_and(|pl| {
            pl.max_total_threads_per_threadgroup() >= DECODE_SPLIT_REDUCE_THREADS as u64
        });
        if !split_ok || !reduce_ok {
            return Ok(false);
        }
        let pso = self.pipelines.get(kern)?;
        let rpso = self.pipelines.get(reduce_kern)?;
        let po = self.scratch_buf(n_splits * a.nh * a.hd, SCRATCH_PARTIAL_O)?;
        let pml = self.scratch_buf(n_splits * a.nh * 2, SCRATCH_PARTIAL_ML)?;
        // 1:1 layout with `struct AttnVecSplitParams` in `shaders/attention.metal`.
        let mut pb = [0u8; 40];
        pb[0..36].copy_from_slice(&a.params_bytes());
        pb[36..40].copy_from_slice(&(n_splits as u32).to_ne_bytes());
        let wmask = (1 << 3) | (1 << 4);
        let grid = a.nh * n_splits * DECODE_SPLIT_THREADS;
        if let Some(posbuf) = posbuf {
            self.encode_tg_w(
                r,
                &pso,
                &[
                    a.bq.as_ref(),
                    k_raw,
                    v_raw,
                    po.as_ref(),
                    pml.as_ref(),
                    posbuf,
                ],
                wmask,
                &pb,
                grid,
                DECODE_SPLIT_THREADS,
            );
        } else {
            self.encode_tg_w(
                r,
                &pso,
                &[a.bq.as_ref(), k_raw, v_raw, po.as_ref(), pml.as_ref()],
                wmask,
                &pb,
                grid,
                DECODE_SPLIT_THREADS,
            );
        }
        self.encode_tg_w(
            r,
            &rpso,
            &[po.as_ref(), pml.as_ref(), a.bd.as_ref()],
            1 << 2,
            &pb,
            a.nh * DECODE_SPLIT_REDUCE_THREADS,
            DECODE_SPLIT_REDUCE_THREADS,
        );
        r.loc[a.dst.0 as usize] = Loc::Device;
        Ok(true)
    }
}
