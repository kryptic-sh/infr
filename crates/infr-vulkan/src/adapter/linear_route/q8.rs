//! The pooled int8 activations (`quant_q8`) the quantized `Linear` routes share, and their
//! pool tags.

use super::*;

/// Pool tags of the `quant_q8` outputs `(codes, block scales, block sums)` the decode tier
/// (`m == 1`) and the multi-row verify tier each own: the two tiers keep separate pool and memo
/// tags.
pub(in crate::adapter) const Q8_TAGS_DECODE: (&str, &str, &str) =
    ("mmv_qa", "mmv_dact", "mmv_sact");

pub(in crate::adapter) const Q8_TAGS_VERIFY: (&str, &str, &str) =
    ("mmvr_qa", "mmvr_dact", "mmvr_sact");

/// The same for the int8 cooperative-matrix GEMMs, `Q8_0`'s and the K-quants'.
pub(in crate::adapter) const Q8_TAGS_MMQ: (&str, &str, &str) = ("mmq_qa", "mmq_dact", "mmq_sact");

/// Pool tags of the two-code activation second code `(qlo, slo)` for `gemm.mmq_lo`.
pub(in crate::adapter) const Q8_LO_TAGS_MMQ: (&str, &str) = ("mmq_qlo", "mmq_slo");

/// The same for an untiled `Linear` on two codes (`untiled_int8_two_code`).
pub(in crate::adapter) const Q8_LO_TAGS_VERIFY: (&str, &str) = ("mmvr_qlo", "mmvr_slo");

/// The pooled `quant_q8` outputs of one activation matrix, as pool keys.
pub(in crate::adapter) struct Q8Act {
    pub(in crate::adapter) qa: ScratchKey,
    pub(in crate::adapter) dact: ScratchKey,
    pub(in crate::adapter) sact: ScratchKey,
}

/// Get-or-alloc the three `quant_q8` output buffers `(qa, dact, sact)` for `m` rows of `in_f`
/// in `pool`, without recording a dispatch.
pub(in crate::adapter) fn alloc_q8_pooled(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    m: usize,
    in_f: usize,
    tags: (&'static str, &'static str, &'static str),
) -> Result<Q8Act> {
    let nblk = in_f / 32;
    Ok(Q8Act {
        qa: pooled(pool, be_, tags.0, m * in_f)?,
        dact: pooled(pool, be_, tags.1, m * nblk * 2)?,
        sact: pooled(pool, be_, tags.2, m * nblk * 2)?,
    })
}

/// Get-or-alloc the two `quant_q8_lo` second-code output buffers `(qlo, slo)` for `m` rows of
/// `in_f` in `pool`, without recording a dispatch.
pub(in crate::adapter) fn alloc_q8_lo_pooled(
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    m: usize,
    in_f: usize,
    lo_tags: (&'static str, &'static str),
) -> Result<(ScratchKey, ScratchKey)> {
    let nblk = in_f / 32;
    Ok((
        pooled(pool, be_, lo_tags.0, m * in_f)?,
        pooled(pool, be_, lo_tags.1, m * nblk * 4)?,
    ))
}

/// Get-or-alloc the three `quant_q8` outputs for `m` rows of `in_f` and, unless `memo_check`
/// confirms the same activation was already quantized into the exact same resolved [`ScratchKey`]s,
/// record the quantize. Returns `(act, reused)`.
#[expect(
    clippy::too_many_arguments,
    reason = "the recording and pool to quantize with, then one activation's shape, scratch tags, and memo check"
)]
pub(in crate::adapter) fn quant_q8_pooled(
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    xb: &dyn Buffer,
    m: usize,
    in_f: usize,
    tags: (&'static str, &'static str, &'static str),
    memo_check: Option<(Option<MmvMemo>, TensorId, &'static str)>,
) -> Result<(Q8Act, bool)> {
    let act = alloc_q8_pooled(pool, be_, m, in_f, tags)?;
    let reused = memo_check.is_some_and(|(prev, tid, memo_tag)| {
        MmvMemo::can_reuse(prev, MmvMemo::q8(tid, m, in_f, memo_tag, &act))
    });
    if !reused {
        rec.quant_q8(
            xb,
            pool[&act.qa].as_ref(),
            pool[&act.dact].as_ref(),
            pool[&act.sact].as_ref(),
            m,
            in_f,
        );
    }
    Ok((act, reused))
}
