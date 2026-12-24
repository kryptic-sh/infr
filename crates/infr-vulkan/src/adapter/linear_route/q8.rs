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

/// The pooled `quant_q8` outputs of one activation matrix, as pool keys.
pub(in crate::adapter) struct Q8Act {
    pub(in crate::adapter) qa: (&'static str, usize),
    pub(in crate::adapter) dact: (&'static str, usize),
    pub(in crate::adapter) sact: (&'static str, usize),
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

/// Get-or-alloc the three `quant_q8` outputs for `m` rows of `in_f` and, unless `reuse` says the
/// same `x` was already quantized into them, record the quantize.
#[expect(
    clippy::too_many_arguments,
    reason = "the recording and pool to quantize with, then one activation's shape and scratch tags"
)]
pub(in crate::adapter) fn quant_q8_pooled(
    rec: &Recorder<'_>,
    pool: &mut ScratchPool,
    be_: &VulkanBackend,
    xb: &dyn Buffer,
    m: usize,
    in_f: usize,
    tags: (&'static str, &'static str, &'static str),
    reuse: bool,
) -> Result<Q8Act> {
    let act = alloc_q8_pooled(pool, be_, m, in_f, tags)?;
    if !reuse {
        rec.quant_q8(
            xb,
            pool[&act.qa].as_ref(),
            pool[&act.dact].as_ref(),
            pool[&act.sact].as_ref(),
            m,
            in_f,
        );
    }
    Ok(act)
}
