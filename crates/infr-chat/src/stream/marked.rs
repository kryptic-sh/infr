//! The reader of a reply marked with control tokens, whichever format it is in.

use super::Delta;
use super::Ranges;
use super::cohere::CohereStream;
use super::harmony::HarmonyStream;
use super::mistral::MarkedStream;

pub(super) enum Marked {
    Mistral(MarkedStream),
    Harmony(HarmonyStream),
    Cohere(CohereStream),
}

impl Marked {
    pub(super) fn push(
        &mut self,
        piece: &str,
        logprobs: Vec<crate::TokenLogprob>,
        on_delta: &mut dyn FnMut(Delta),
    ) {
        match self {
            Self::Mistral(m) => m.push(piece, logprobs, on_delta),
            Self::Harmony(h) => h.push(piece, logprobs, on_delta),
            Self::Cohere(c) => c.push(piece, logprobs, on_delta),
        }
    }

    pub(super) fn finish(&mut self, on_delta: &mut dyn FnMut(Delta)) {
        match self {
            Self::Mistral(m) => m.finish(on_delta),
            Self::Harmony(h) => h.finish(on_delta),
            Self::Cohere(c) => c.finish(on_delta),
        }
    }

    pub(super) fn in_reasoning(&self) -> bool {
        match self {
            Self::Mistral(m) => m.in_reasoning(),
            Self::Harmony(h) => h.in_reasoning(),
            Self::Cohere(c) => c.in_reasoning(),
        }
    }

    /// The bytes of the reply read so far.
    pub(super) fn at(&self) -> usize {
        match self {
            Self::Mistral(m) => m.at,
            Self::Harmony(h) => h.at,
            Self::Cohere(c) => c.at,
        }
    }

    /// Whether the reply, once over, ended inside its reasoning.
    pub(super) fn ends_reasoning(&self) -> bool {
        match self {
            Self::Mistral(m) => m.ends_reasoning,
            Self::Harmony(h) => h.ends_reasoning,
            Self::Cohere(c) => c.ends_reasoning,
        }
    }

    /// The bytes of the reply that went out as reasoning.
    pub(super) fn reasoned(&self) -> &Ranges {
        match self {
            Self::Mistral(m) => &m.reasoned,
            Self::Harmony(h) => &h.reasoned,
            Self::Cohere(c) => &c.reasoned,
        }
    }
}
