//! Draft-free prompt-lookup / n-gram [`SpecDrafter`] ([`PromptLookupDrafter`]).

use std::collections::HashMap;

use super::super::*;
use super::drafter::{DraftProposal, SpecDrafter};
use crate::sampling::{RequestCtx, Sampler, abort_requested};

/// Default minimum suffix n-gram length for [`PromptLookupDrafter`].
pub const DEFAULT_NGRAM_MIN: usize = 2;
/// Default maximum suffix n-gram length for [`PromptLookupDrafter`].
pub const DEFAULT_NGRAM_MAX: usize = 4;

/// Inline-first n-gram key avoiding heap allocations for standard n-gram lengths (`<= 8`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum NgramKey {
    Inline { len: u8, tokens: [u32; 8] },
    Heap(Box<[u32]>),
}

impl NgramKey {
    fn from_slice(slice: &[u32]) -> Self {
        if let Ok(len) = u8::try_from(slice.len())
            && slice.len() <= 8
        {
            let mut tokens = [0u32; 8];
            tokens[..slice.len()].copy_from_slice(slice);
            Self::Inline { len, tokens }
        } else {
            Self::Heap(slice.into())
        }
    }
}

/// Draft-free prompt-lookup / n-gram [`SpecDrafter`] with an O(1)-amortized rolling suffix index.
///
/// Searches `committed` (prompt + generated tokens) for the longest matching suffix in
/// `ngram_min..=ngram_max` (breaking ties by most recent prior occurrence) and proposes up to `k`
/// following tokens from that prior position. Uses zero GPU memory and works in both greedy and
/// stochastic (`temp > 0`) modes (emitting exact delta distributions `[(tok, 1.0)]` so
/// [`super::spec_accept_stochastic`] remains unbiased).
pub struct PromptLookupDrafter {
    ngram_min: usize,
    ngram_max: usize,
    /// Prefix of `committed` already indexed in `tables`. Lags `committed.len()` by at least 1
    /// so every indexed `end` has at least one following token (`committed[end]`).
    indexed_tokens: Vec<u32>,
    /// `tables[n - ngram_min]` maps an `n`-gram to the most recent `end` (`n <= end < L`) where
    /// `committed[end - n .. end]` matches that `n`-gram.
    tables: Vec<HashMap<NgramKey, usize>>,
}

impl Default for PromptLookupDrafter {
    fn default() -> Self {
        Self::new(DEFAULT_NGRAM_MIN, DEFAULT_NGRAM_MAX)
    }
}

impl PromptLookupDrafter {
    /// Construct a [`PromptLookupDrafter`] matching suffix n-grams in `[ngram_min..=ngram_max]`.
    /// Clamps `ngram_min >= 1` and `ngram_max >= ngram_min` so degenerate bounds never panic.
    pub fn new(ngram_min: usize, ngram_max: usize) -> Self {
        let ngram_min = ngram_min.max(1);
        let ngram_max = ngram_max.max(ngram_min);
        let tables = (ngram_min..=ngram_max).map(|_| HashMap::new()).collect();
        Self {
            ngram_min,
            ngram_max,
            indexed_tokens: Vec::new(),
            tables,
        }
    }

    /// Configured minimum suffix n-gram length (at least 1).
    pub fn ngram_min(&self) -> usize {
        self.ngram_min
    }

    /// Configured maximum suffix n-gram length (at least `ngram_min`).
    pub fn ngram_max(&self) -> usize {
        self.ngram_max
    }

    /// Number of token positions currently indexed in the rolling suffix tables.
    #[cfg(test)]
    pub(super) fn indexed_len(&self) -> usize {
        self.indexed_tokens.len()
    }

    /// Advance the rolling index over `committed[..committed.len().saturating_sub(1)]`.
    fn sync(&mut self, committed: &[u32]) {
        let target_len = committed.len().saturating_sub(1);
        if target_len < self.indexed_tokens.len()
            || committed.get(..self.indexed_tokens.len()) != Some(self.indexed_tokens.as_slice())
        {
            self.reset();
        }
        if target_len <= self.indexed_tokens.len() {
            return;
        }
        let old_len = self.indexed_tokens.len();
        self.indexed_tokens
            .extend_from_slice(&committed[old_len..target_len]);
        for end in (old_len + 1)..=target_len {
            let max_n = self.ngram_max.min(end);
            for n in self.ngram_min..=max_n {
                let key = NgramKey::from_slice(&self.indexed_tokens[end - n..end]);
                self.tables[n - self.ngram_min].insert(key, end);
            }
        }
    }
}

impl SpecDrafter for PromptLookupDrafter {
    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        _rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        self.sync(committed);
        if k == 0 || committed.len() <= self.ngram_min || abort_requested(req) {
            return Ok(DraftProposal::default());
        }

        let max_n = self.ngram_max.min(committed.len() - 1);
        let mut match_end = None;
        for n in (self.ngram_min..=max_n).rev() {
            let suffix = &committed[committed.len() - n..];
            let key = NgramKey::from_slice(suffix);
            if let Some(&end) = self.tables[n - self.ngram_min].get(&key) {
                match_end = Some(end);
                break;
            }
        }

        let Some(end) = match_end else {
            return Ok(DraftProposal::default());
        };
        let stop = (end + k).min(committed.len());
        let tokens = committed[end..stop].to_vec();
        let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
        let probs = if greedy {
            Vec::new()
        } else {
            tokens.iter().map(|&tok| vec![(tok, 1.0)]).collect()
        };
        Ok(DraftProposal { tokens, probs })
    }

    fn on_accept(&mut self, _proposed: usize, _accepted: usize, committed: &[u32]) {
        self.sync(committed);
    }

    fn reset(&mut self) {
        self.indexed_tokens.clear();
        for table in &mut self.tables {
            table.clear();
        }
    }
}

#[cfg(test)]
#[path = "ngram_tests.rs"]
mod tests;
