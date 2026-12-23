//! [`MtpGate`]: a chat model's opt-in decision about MTP, and the head it loads when it takes it.

use super::{load_mtp_head, should_use_mtp, MtpHeadWeights};
use crate::SeamModel;
use anyhow::Result;

/// Whether replies run MTP, decided on the first ask and kept, with the loaded head. A load that
/// failed counts as asked: its error is returned once and later asks say no.
pub(crate) struct MtpGate<H = MtpHeadWeights> {
    head: Option<H>,
    checked: bool,
}

impl<H> Default for MtpGate<H> {
    fn default() -> Self {
        Self {
            head: None,
            checked: false,
        }
    }
}

impl<H> MtpGate<H> {
    /// The head, once an ask has said yes.
    pub(crate) fn head(&self) -> Option<&H> {
        self.head.as_ref()
    }

    /// Run `load` on the first ask only; `Some` is the head and the answer yes.
    fn decide(&mut self, load: impl FnOnce() -> Result<Option<H>>) -> Result<bool> {
        if self.head.is_some() {
            return Ok(true);
        }
        if self.checked {
            return Ok(false);
        }
        self.checked = true;
        self.head = load()?;
        Ok(self.head.is_some())
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl MtpGate {
    /// Whether `model`'s replies run MTP: [`should_use_mtp`] (opt-in `INFR_MTP=1`, not parked,
    /// and a GGUF with an MTP head; it emits the "parked" warning itself), and on yes the head is
    /// loaded. Memoized, so a non-MTP GGUF doesn't re-parse its `Config` every turn.
    pub(crate) fn wants(&mut self, model: &SeamModel) -> Result<bool> {
        self.decide(|| {
            if !should_use_mtp(model.config(), model.engine_cfg()) {
                return Ok(None);
            }
            load_mtp_head(model.gguf(), model.config()).map(Some)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::MtpGate;

    #[test]
    fn an_mtp_gate_that_said_yes_loads_the_head_once_and_keeps_it() {
        let mut gate: MtpGate<u32> = MtpGate::default();
        let mut loads = 0;
        for _ in 0..3 {
            let yes = gate.decide(|| {
                loads += 1;
                Ok(Some(7))
            });
            assert!(yes.expect("the load succeeds"));
        }
        assert_eq!((loads, gate.head()), (1, Some(&7)));
    }

    #[test]
    fn an_mtp_gate_that_said_no_or_failed_never_asks_again() {
        for first in [Ok(None), Err(anyhow::anyhow!("no head"))] {
            let mut gate: MtpGate<u32> = MtpGate::default();
            let failed = first.is_err();
            assert_eq!(gate.decide(|| first).is_err(), failed);
            let mut asked_again = false;
            let again = gate.decide(|| {
                asked_again = true;
                Ok(Some(7))
            });
            assert!(!again.expect("a later ask does not fail"));
            assert!(!asked_again);
            assert_eq!(gate.head(), None);
        }
    }
}
