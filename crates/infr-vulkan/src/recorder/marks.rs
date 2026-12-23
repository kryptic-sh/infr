//! What the `Recorder` declares about the next dispatch to the precision report
//! (`crate::precision`).

use super::*;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> Recorder<'a> {
    /// The next dispatch computes in `p` (the precision report, `crate::precision`). Each dispatch of
    /// matrix or attention arithmetic is preceded by it where its kernel is chosen; the mark is
    /// taken by the one dispatch after it.
    pub(crate) fn math(&self, p: Precision) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Math(p));
        }
    }

    /// [`Self::math`], also declaring the order the kernel sums in: what `order` makes of the
    /// device's measured reading ([`crate::precision::int8_reading`]). `order` is not called
    /// while recording is off or on a device with no reading.
    pub(crate) fn math_in(
        &self,
        p: Precision,
        order: impl FnOnce(&Int8Reading) -> Option<ReduceOrder>,
    ) {
        if self.math_on {
            let log = self.be.precision_log();
            let order = log.int8_reading().and_then(order);
            log.mark_next(match order {
                Some(o) => crate::precision::Mark::Ordered(p, o),
                None => crate::precision::Mark::Math(p),
            });
        }
    }

    /// The next dispatch does no matrix or attention arithmetic of its own but rounds what it
    /// writes as `r` (an activation quantize, an f16 store, a KV store or dequantize): the
    /// precision log holds the dispatches that read it to their declared precision.
    pub(crate) fn rounds(&self, r: Rounds) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Rounds(r));
        }
    }

    /// The open op's later dispatches lower `part` of it (a routed-expert FFN's router or expert
    /// GEMMs), until the op closes.
    pub(crate) fn op_part(&self, part: Part) {
        if self.math_on {
            self.be.precision_log().set_part(part);
        }
    }

    /// The next dispatch does no matrix or attention arithmetic of its own and rounds nothing (a
    /// reduce or combine, plumbing): [`Self::math`]'s counterpart, so a dispatch with no mark
    /// shows as untagged in the precision report.
    pub(crate) fn neutral(&self) {
        if self.math_on {
            self.be
                .precision_log()
                .mark_next(crate::precision::Mark::Neutral);
        }
    }
}
