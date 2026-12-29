//! The `logit_bias` and repetition penalties of one generation, applied to a logits row.
use super::RequestCtx;

/// Repetition-penalty state for ONE generation. Allocated once per request (never per token) and
/// only when a penalty is actually non-neutral — [`resolve`](Self::resolve) returns `None`
/// otherwise, which is what keeps `infr run`/bench/tests on the untouched GPU-sampled hot path.
///
/// Cost per token is O(distinct generated tokens + repeat window), NOT O(vocab): the counts map
/// and recent window are walked to patch only the logits of tokens that have appeared.
#[derive(Clone)]
pub struct Penalties {
    /// The request's `logit_bias`, applied before the penalties.
    bias: Vec<(u32, f32)>,
    presence: f32,
    frequency: f32,
    repeat: f32,
    last_n: usize,
    /// token id -> times generated so far (OpenAI `presence_penalty` / `frequency_penalty`).
    counts: std::collections::HashMap<u32, u32>,
    /// The last `last_n` ids in order (llama.cpp's `repeat_penalty` window, seeded from the
    /// prompt and extended with each generated token).
    recent: std::collections::VecDeque<u32>,
    /// Multiplicity of each token id currently inside `recent`, so [`Self::apply`] iterates
    /// distinct ids in the window with zero per-token allocation.
    repeat_counts: std::collections::HashMap<u32, u32>,
}

impl Penalties {
    pub(crate) fn resolve(
        req: Option<&RequestCtx>,
        cfg: &infr_core::config::SamplingCfg,
    ) -> Option<Self> {
        let bias = req.map_or_default(|r| r.sampling().logit_bias.clone());
        let eff = match req {
            Some(r) => r.sampling().resolve_penalties(cfg),
            None => super::request::EffectivePenalties::from_cfg(cfg),
        };
        if !eff.is_active() && bias.is_empty() {
            return None;
        }
        Some(Self {
            bias,
            presence: eff.presence,
            frequency: eff.frequency,
            repeat: eff.repeat,
            last_n: eff.last_n,
            counts: std::collections::HashMap::new(),
            recent: std::collections::VecDeque::new(),
            repeat_counts: std::collections::HashMap::new(),
        })
    }

    fn push_repeat(&mut self, t: u32) {
        self.recent.push_back(t);
        *self.repeat_counts.entry(t).or_insert(0) += 1;
        while self.recent.len() > self.last_n {
            if let Some(old) = self.recent.pop_front()
                && let std::collections::hash_map::Entry::Occupied(mut e) =
                    self.repeat_counts.entry(old)
            {
                if *e.get() <= 1 {
                    e.remove();
                } else {
                    *e.get_mut() -= 1;
                }
            }
        }
    }

    /// Seed the `repeat_penalty` window with the trailing `last_n` tokens of `prompt`, matching
    /// llama.cpp's server (which feeds the prompt into the penalties sampler before decoding).
    ///
    /// Leaves `counts` untouched: `presence_penalty` and `frequency_penalty` follow the OpenAI
    /// definition and count generated tokens only.
    pub(crate) fn seed_prompt(&mut self, prompt: &[u32]) {
        if self.repeat == 1.0 || self.last_n == 0 || prompt.is_empty() {
            return;
        }
        let start = prompt.len().saturating_sub(self.last_n);
        for &t in &prompt[start..] {
            self.push_repeat(t);
        }
    }

    /// Patch `logits` in place: the request's `logit_bias` first, then `repeat_penalty` over the
    /// prompt-seeded `repeat_last_n` window, then OpenAI `presence_penalty` and
    /// `frequency_penalty` over the tokens generated so far. Order matches llama.cpp's chain,
    /// whose `logit_bias` sampler runs ahead of `penalties`, and within the penalties repeat
    /// (multiplicative, sign-aware) then presence/frequency (additive).
    ///
    /// Every logits access is CHECKED (`get_mut`), and an id at or past `logits.len()` is skipped.
    /// The row is full-vocab on the trunk decode path, so today no id can be out of range — but the
    /// history this walks is generated ids, and the row it patches is whatever slice the caller
    /// hands over: an lm-head slice, or the MTP draft head's (possibly smaller) vocab. Indexing
    /// raw turned "the draft head has a narrower vocab than the trunk" into a mid-generation panic.
    /// Skipping is the right failure mode because a penalty is a soft PREFERENCE, not a
    /// correctness constraint: an id outside the row cannot be sampled from that row at all, so
    /// dropping its nudge changes nothing about the outcome, while panicking kills a live request.
    ///
    /// A finite logit stays finite and a `-inf` one stays `-inf`: the grammar-constrained step
    /// relies on that to tell a penalized token from a masked one.
    pub(crate) fn apply(&self, logits: &mut [f32]) {
        for &(t, b) in &self.bias {
            // Ids are validated against the vocabulary at the server, but the row may still be a
            // narrower head's (see above), so the same checked access applies.
            if let Some(l) = logits.get_mut(t as usize) {
                // Saturate like the penalties below: a bias is a preference, and under a grammar
                // an infinite logit would read as masked.
                *l = if l.is_finite() {
                    (*l + b).clamp(f32::MIN, f32::MAX)
                } else {
                    *l + b
                };
            }
        }
        if self.repeat != 1.0 && self.last_n > 0 {
            // llama.cpp's `penalties` sampler scales each DISTINCT id in the window ONCE — a token
            // repeated K times must be divided by `repeat`, not `repeat^K`. `repeat_counts` tracks
            // exact multiplicities in `recent`, so iterating its keys visits each distinct id once
            // without allocating a per-token `HashSet`.
            for &t in self.repeat_counts.keys() {
                let Some(l) = logits.get_mut(t as usize) else {
                    continue; // id past the end of this row — unsamplable here, so nothing to bias
                };
                let scaled = if *l > 0.0 {
                    *l / self.repeat
                } else {
                    *l * self.repeat
                };
                // `repeat` is any finite positive value, so an extreme one can overflow a finite
                // logit to ±inf. Saturate instead: under a grammar an infinite logit reads as
                // masked (or swamps the softmax), and a penalty must only reorder tokens.
                *l = if l.is_finite() {
                    scaled.clamp(f32::MIN, f32::MAX)
                } else {
                    scaled
                };
            }
        }
        if self.presence != 0.0 || self.frequency != 0.0 {
            for (&t, &n) in &self.counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    let shifted = *l - (self.presence + self.frequency * n as f32);
                    // Saturate here too, for the same reason as the repeat scale above: the
                    // server bounds these two, but a library caller can pass any value.
                    *l = if l.is_finite() {
                        shifted.clamp(f32::MIN, f32::MAX)
                    } else {
                        shifted
                    };
                }
            }
        }
    }

    /// Record a token the loop just committed.
    pub(crate) fn observe(&mut self, t: u32) {
        if self.presence != 0.0 || self.frequency != 0.0 {
            *self.counts.entry(t).or_insert(0) += 1;
        }
        if self.repeat != 1.0 && self.last_n > 0 {
            self.push_repeat(t);
        }
    }
}
