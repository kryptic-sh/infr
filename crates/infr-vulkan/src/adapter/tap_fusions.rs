//! What each fused dispatch of a recording stands for, for the op tap.

use super::exec::StaticLowering;
use super::*;

/// The fusions of one recording, as the op tap needs them to name what each dispatch stands for.
pub(in crate::adapter) struct TapFusions<'a> {
    pub(super) kv_write: &'a HashMap<usize, infr_core::fusion::KvWrite>,
    pub(super) add: &'a HashMap<usize, (TensorId, TensorId)>,
    pub(super) add_rms_norm: &'a HashMap<usize, usize>,
    pub(super) rmsnorm_act_quant: &'a HashMap<usize, usize>,
    pub(super) softcap: &'a HashMap<usize, (TensorId, f32)>,
    pub(super) moe_add: &'a HashMap<usize, FusedMoeAdd>,
    pub(super) shared_expert_add: &'a HashMap<usize, FusedMoeAdd>,
    pub(super) mla_kv: &'a HashMap<usize, infr_core::fusion::MlaKvNormRope>,
    pub(super) indexer_kv: &'a HashMap<usize, infr_core::fusion::IndexerKvWrite>,
    pub(super) rope_gain: &'a HashMap<usize, usize>,
    pub(super) indexer_mask: &'a HashMap<usize, usize>,
    pub(super) folds: &'a exl3_linear::Exl3Folds,
}

impl TapFusions<'_> {
    /// The ops the dispatch lowered at `op_idx` stands for, in graph order, and whether each of
    /// them leaves its outputs written (else only the last one does). `None` for an op whose work
    /// another op's dispatch does.
    pub(in crate::adapter) fn unit(&self, op_idx: usize) -> Option<(Vec<usize>, bool)> {
        use infr_core::fusion::KvWrite;
        let run = |first: usize, last: usize| (first..=last).collect::<Vec<_>>();
        if let Some(fold) = self.folds.fold(op_idx) {
            return match fold {
                exl3_linear::Fold::Skip => None,
                // The forward rotation, the `Linear`, the inverse rotation and the folded `Add`.
                exl3_linear::Fold::Linear(f) => Some((
                    run(op_idx - 1, op_idx + 1 + usize::from(f.res.is_some())),
                    false,
                )),
            };
        }
        let both = self
            .add_rms_norm
            .get(&op_idx)
            .or_else(|| self.rmsnorm_act_quant.get(&op_idx))
            .or_else(|| self.indexer_mask.get(&op_idx));
        let unit = if let Some(&second) = both {
            (vec![op_idx, second], true)
        } else if let Some(&kv) = self.kv_write.get(&op_idx) {
            let first = match kv {
                KvWrite::Norm {
                    copy: Some((copy, _)),
                    ..
                } => copy,
                _ => op_idx,
            };
            (run(first, kv.write_op(op_idx)), false)
        } else if self.mla_kv.contains_key(&op_idx) {
            // From the `CopyStrided` before the anchoring `RmsNorm` to the `WriteKv`.
            (run(op_idx - 1, op_idx + 5), false)
        } else if self.indexer_kv.contains_key(&op_idx) {
            (run(op_idx, op_idx + 2), false)
        } else if let Some(&mul) = self.rope_gain.get(&op_idx) {
            (vec![op_idx, mul], false)
        } else if self.add.contains_key(&op_idx)
            || self.moe_add.contains_key(&op_idx)
            || self.shared_expert_add.contains_key(&op_idx)
            || self.softcap.contains_key(&op_idx)
        {
            (vec![op_idx, op_idx + 1], false)
        } else {
            (vec![op_idx], false)
        };
        Some(unit)
    }

    /// Report every op of the dispatch at `op_idx` as left out of `tap` for `why`: a fused
    /// producer's skip loses the ops folded into it too.
    pub(in crate::adapter) fn skip_unit(&self, tap: &ForwardTap, op_idx: usize, why: &'static str) {
        if let Some((ops, _)) = self.unit(op_idx) {
            tap.skipped(&ops, why);
        }
    }
}

impl<'a> StaticLowering<'_, 'a> {
    /// This forward's fusions.
    pub(in crate::adapter) fn tap_fusions(&self) -> TapFusions<'a> {
        TapFusions {
            kv_write: self.fused_kv_write,
            add: self.fused_add,
            add_rms_norm: self.fused_add_rms_norm,
            rmsnorm_act_quant: self.fused_rmsnorm_act_quant,
            softcap: self.fused_softcap,
            moe_add: self.fused_moe_add,
            shared_expert_add: self.fused_shared_expert_add,
            mla_kv: self.fused_mla_kv,
            indexer_kv: self.fused_indexer_kv,
            rope_gain: self.fused_rope_gain,
            indexer_mask: self.fused_indexer_mask,
            folds: self.folds,
        }
    }
}
