//! One step of DiffusionGemma's entropy-bound canvas diffusion loop: the acceptance (entropy
//! order and cumulative bound), the renoise choice, the canvas update and the adaptive stop test.
//!
//! This module is the reference arithmetic. `diffusion.rs`'s host loop runs [`canvas_step`], the
//! CPU backend's [`Backend::canvas_step`](crate::backend::Backend::canvas_step) runs it over its
//! buffers, and the Vulkan kernel (`dg_canvas_step.comp`) reproduces it exactly: the entropy
//! order is `total_cmp`'s with ties by ascending position, the cumulative bound sums in f64 with
//! the host's own operation sequence, and every f32 sum runs in index order. A backend that
//! cannot match that (no f64, a canvas past [`MAX_ROWS`]) leaves the step on the host
//! ([`Backend::device_canvas_step`](crate::backend::Backend::device_canvas_step)).

use crate::backend::Buffer;

/// The longest canvas a device canvas step kernel takes: the Vulkan kernel is one workgroup and
/// one bitonic sort over this many entries. A longer canvas runs the host loop.
pub const MAX_ROWS: usize = 256;

/// The state a canvas step reads and writes, as f32 words (small integers are exact in f32).
pub const STATE_WORDS: usize = 8;
/// The consecutive stable steps up to and including the previous one.
pub const STATE_HELD: usize = 0;
/// `1.0` once a step has run in this block, so the next one has a previous step to compare with.
pub const STATE_HAVE_PREV: usize = 1;
/// The mean of the step's entropies over the canvas rows.
pub const STATE_MEAN_ENTROPY: usize = 2;
/// `1.0` when this step stops the block (`held >= stability_threshold` and confident).
pub const STATE_STOP: usize = 3;
/// `1.0` when this step's argmax canvas equals the previous step's.
pub const STATE_STABLE: usize = 4;
/// `1.0` when the mean entropy is below the confidence threshold.
pub const STATE_CONFIDENT: usize = 5;
/// How many positions this step accepted.
pub const STATE_ACCEPTED: usize = 6;

/// The state of the block's loop that carries from one step to the next.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StepState {
    /// Consecutive steps whose argmax canvas equalled the previous one.
    pub held: usize,
    /// Whether a previous step exists in this block (`false` on step 0, which is never stable).
    pub have_prev: bool,
}

impl StepState {
    /// The [`STATE_WORDS`] words a device step reads this state from.
    pub fn words(&self) -> [f32; STATE_WORDS] {
        let mut w = [0f32; STATE_WORDS];
        w[STATE_HELD] = self.held as f32;
        w[STATE_HAVE_PREV] = if self.have_prev { 1.0 } else { 0.0 };
        w
    }
}

/// What one canvas step is tuned by.
#[derive(Clone, Copy, Debug)]
pub struct StepParams {
    /// Canvas rows.
    pub rows: usize,
    /// The entropy bound (`EbConfig::entropy_bound`): a position is accepted while the strictly
    /// earlier cumulative entropy stays within it.
    pub bound: f32,
    /// The mean entropy below which the canvas counts as confident (`prob.confidence_threshold`).
    pub confidence_threshold: f32,
    /// The consecutive stable steps the stop needs (`prob.stability_threshold`).
    pub stability_threshold: usize,
}

/// The per-position values one canvas step reads.
pub struct StepInput<'a> {
    /// This step's per-position entropy, `[rows]`.
    pub entropy: &'a [f32],
    /// This step's argmax position's token, `[rows]`.
    pub argmax: &'a [u32],
    /// This step's drawn token at each position, `[rows]`: only the accepted ones are used.
    pub sampled: &'a [u32],
    /// This step's fresh random token at each position, `[rows]`: the unaccepted ones take it.
    pub renoise: &'a [u32],
    /// The previous step's argmax canvas, or `None` on the block's first step.
    pub prev_argmax: Option<&'a [u32]>,
    pub params: StepParams,
}

/// Everything one canvas step leaves.
#[derive(Clone, Debug)]
pub struct StepOutcome {
    /// Whether the step committed each position's drawn token.
    pub accepted: Vec<bool>,
    /// The next step's canvas: `accepted[pos] ? sampled[pos] : renoise[pos]`.
    pub canvas: Vec<u32>,
    /// The loop state the next step reads.
    pub state: StepState,
    /// Whether this step's argmax canvas equalled the previous step's.
    pub stable: bool,
    /// Whether the mean entropy was below the confidence threshold.
    pub confident: bool,
    /// The mean of `entropy` over the rows, summed in f32 in index order.
    pub mean_entropy: f32,
    /// Whether this step stops the block (`held >= stability_threshold` and confident).
    pub stop: bool,
    /// How many positions this step accepted.
    pub n_accepted: usize,
}

/// NaN-safe ascending entropy order: `total_cmp`'s order, ties by ascending position (a stable
/// sort). `total_cmp` gives a total order, so a NaN never panics the sort: a positive NaN sorts
/// last and a negative NaN first, and the bound scan breaks at either. That turns a numeric glitch
/// back into a merely-degraded step instead of a panic.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn entropy_order(entropy: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..entropy.len()).collect();
    order.sort_by(|&a, &b| entropy[a].total_cmp(&entropy[b]));
    order
}

/// Entropy-bound acceptance: walk positions in ascending-entropy `order` and accept each whose
/// STRICTLY-EARLIER cumulative entropy stays within `bound`, returning the per-position
/// `accepted` mask.
///
/// The scan stops at the FIRST rejection. This drops nothing the un-broken loop accepted: the
/// exclusive-prefix sum `cum_e - entropy[pos]` is monotonic non-decreasing from the first position
/// that exceeds a (positive) `bound`. Shannon entropy is non-negative, so any fp-noise negatives
/// from the GPU reducer sort to the FRONT of `order` and are summed BEFORE the bound can be
/// crossed — hence at and after the crossing every remaining term is `>= 0` and the prefix only
/// grows. A NaN (sorted last when positive and first when negative by `entropy_order`) makes
/// `cum_e` NaN, the comparison false, and the loop breaks — identical to the un-broken loop, which
/// also accepts no NaN position and nothing after it.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn accept_by_entropy_bound(entropy: &[f32], order: &[usize], bound: f32) -> Vec<bool> {
    let mut accepted = vec![false; entropy.len()];
    let mut cum_e = 0f64;
    for &pos in order {
        cum_e += entropy[pos] as f64;
        if cum_e - entropy[pos] as f64 <= bound as f64 {
            accepted[pos] = true;
        } else {
            break;
        }
    }
    accepted
}

/// One step of the loop, the reference arithmetic: the acceptance ([`accept_by_entropy_bound`]
/// over [`entropy_order`]), the canvas update (accepted positions take the drawn token, the rest
/// the fresh random one), the entropy sum and the adaptive stop (`held >= stability_threshold`
/// and the mean entropy below the confidence threshold).
///
/// # Panics
/// If `entropy` is empty or any of the `rows`-long slices differs from it, or the previous argmax
/// has another length.
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn canvas_step(input: &StepInput<'_>, state: StepState) -> StepOutcome {
    let c = input.params.rows;
    assert!(c > 0, "canvas_step: a canvas needs at least one row");
    for (what, len) in [
        ("entropy", input.entropy.len()),
        ("argmax", input.argmax.len()),
        ("sampled", input.sampled.len()),
        ("renoise", input.renoise.len()),
    ] {
        assert_eq!(len, c, "canvas_step: {what} length");
    }
    if let Some(prev) = input.prev_argmax {
        assert_eq!(prev.len(), c, "canvas_step: previous argmax length");
    }
    let order = entropy_order(input.entropy);
    let accepted = accept_by_entropy_bound(input.entropy, &order, input.params.bound);
    // Renoise: accepted -> sampled token, rest -> fresh random; the OUTPUT canvas is always the
    // argmax, whether or not a position was accepted this step (`diffusion.cpp:654-660`).
    let mut canvas = vec![0u32; c];
    let mut entropy_sum = 0f32;
    let mut n_accepted = 0usize;
    for pos in 0..c {
        canvas[pos] = if accepted[pos] {
            n_accepted += 1;
            input.sampled[pos]
        } else {
            input.renoise[pos]
        };
        entropy_sum += input.entropy[pos];
    }
    // Adaptive stop: argmax stable for `stability_threshold` steps AND confident (mean entropy
    // below the bound) — `diffusion.cpp:662-667`.
    let stable = state.have_prev && input.prev_argmax.is_some_and(|prev| prev == input.argmax);
    let held = if stable { state.held + 1 } else { 0 };
    let mean_entropy = entropy_sum / c as f32;
    let confident = mean_entropy < input.params.confidence_threshold;
    let stop = held >= input.params.stability_threshold && confident;
    StepOutcome {
        accepted,
        canvas,
        state: StepState {
            held,
            have_prev: true,
        },
        stable,
        confident,
        mean_entropy,
        stop,
        n_accepted,
    }
}

/// Read a device canvas step's answer back: its `[rows]` accepted flags (`0.0`/`1.0`) and its
/// [`STATE_WORDS`] state words (see [`STATE_WORDS`] for the slots), into a [`StepOutcome`]
/// without the canvas (which the step wrote to a buffer of its own).
///
/// # Panics
/// If the state words are fewer than [`STATE_WORDS`].
pub fn outcome_from(accepted: &[f32], state_words: &[f32]) -> StepOutcome {
    assert!(
        state_words.len() >= STATE_WORDS,
        "outcome_from: {} state words, {STATE_WORDS} needed",
        state_words.len()
    );
    let word = |i: usize| state_words[i];
    StepOutcome {
        accepted: accepted.iter().map(|&a| a != 0.0).collect(),
        canvas: Vec::new(),
        state: StepState {
            held: word(STATE_HELD) as usize,
            have_prev: word(STATE_HAVE_PREV) != 0.0,
        },
        stable: word(STATE_STABLE) != 0.0,
        confident: word(STATE_CONFIDENT) != 0.0,
        mean_entropy: word(STATE_MEAN_ENTROPY),
        stop: word(STATE_STOP) != 0.0,
        n_accepted: word(STATE_ACCEPTED) as usize,
    }
}

/// One device canvas step's buffers ([`Backend::canvas_step`](crate::backend::Backend::canvas_step)):
/// the step's `[rows]` sampler outputs it reads, the previous step's argmax, the state pair and
/// the three buffers it writes.
///
/// The device loop keeps two of each per-step buffer (`argmax`, `accepted`, `state`, `canvas`
/// ids) so that a step can be enqueued before its predecessor's stop flag is read: a step writes
/// the slot its predecessor did not, and `state_in`/`state_out` are always different buffers.
pub struct CanvasStepBufs<'a> {
    /// `[rows]` f32: this step's entropies.
    pub entropy: &'a dyn Buffer,
    /// `[rows]` f32, u32 ids as bit patterns: this step's argmax canvas.
    pub argmax: &'a dyn Buffer,
    /// `[rows]` f32, u32 ids as bit patterns: this step's drawn tokens.
    pub sampled: &'a dyn Buffer,
    /// `[rows]` i32: this step's fresh random tokens for the refused positions.
    pub renoise: &'a dyn Buffer,
    /// `[rows]` f32, u32 ids as bit patterns: the previous step's argmax canvas.
    pub prev_argmax: &'a dyn Buffer,
    /// [`STATE_WORDS`] f32: the state this step reads.
    pub state_in: &'a dyn Buffer,
    /// [`STATE_WORDS`] f32: the state this step writes, overwriting it all.
    pub state_out: &'a dyn Buffer,
    /// `[rows]` i32: the next step's canvas token ids.
    pub canvas_out: &'a dyn Buffer,
    /// `[rows]` f32: `1.0` where this step accepted the position.
    pub accepted: &'a dyn Buffer,
}

#[cfg(test)]
#[path = "eb_step_tests.rs"]
mod tests;
