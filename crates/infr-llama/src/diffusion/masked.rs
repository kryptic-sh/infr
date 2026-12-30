//! Masked text diffusion unmasking & remasking loop for `dream`, `llada`, and `llada-moe`.
//!
//! Ports `diffusion_generate` from `llama.cpp/examples/diffusion/diffusion.cpp` and
//! `diffusion-cli.cpp`: bidirectional full-sequence forward passes over `[prompt | masked_canvas]`
//! with shifted-logit prediction (`dream`) vs unshifted prediction (`llada` / `llada-moe`),
//! timestep-based or block-based transfer schedules, confidence/entropy/margin/random/origin
//! token selection, and optional low-confidence remasking.

use super::{DiffusionGenResult, Rng, StepView, budget_take, trim_canvas};
use crate::seam::SeamKv;
use crate::seam::model::SeamModel;
use crate::{Config, GenStats};
use anyhow::{Result, bail};

/// Token selection algorithm at each diffusion step (`llama.cpp`'s `diffusion_algorithm`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DiffusionAlgorithm {
    /// Independent Bernoulli unmask with probability `transfer_count / remaining_masked`.
    Origin = 0,
    /// Negative Shannon entropy (`-sum(p * ln(p + eps))`); lowest entropy unmasked first.
    EntropyBased = 1,
    /// Margin between top-1 and top-2 token probabilities (`p_1 - p_2`).
    MarginBased = 2,
    /// Uniform random confidence.
    Random = 3,
    /// Selected token probability (`p[sampled_token]`).
    #[default]
    ConfidenceBased = 4,
}

/// Transfer schedule governing how many masked tokens unmask per step
/// (`llama.cpp`'s `diffusion_transfer_schedule`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum DiffusionSchedule {
    /// Dream-style continuous-time linear schedule: `(1 - s/t) * remaining_masked`.
    #[default]
    TimestepBased = 0,
    /// LLaDA-style block-by-block schedule: even transfer budget per block across `steps / blocks`.
    BlockBased = 1,
}

/// Parameters controlling a [`masked_diffusion_generate`] run.
#[derive(Clone, Copy, Debug)]
pub struct MaskedDiffusionParams {
    pub steps: usize,
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub mask_token_id: u32,
    /// When `true` (`dream`), logits at `pos - 1` predict token at `pos`.
    /// When `false` (`llada`, `llada-moe`), logits at `pos` predict token at `pos`.
    pub shift_logits: bool,
    pub algorithm: DiffusionAlgorithm,
    pub schedule: DiffusionSchedule,
    /// Timestep schedule endpoint `eps` (`TimestepBased`).
    pub eps: f32,
    /// Block size for `BlockBased` scheduling (`0` defaults to the entire generation length).
    pub block_length: usize,
    /// Algorithm temperature for stochastic position selection (`0.0` = deterministic top-k).
    pub alg_temp: f32,
    pub seed: u64,
    /// Optional low-confidence remasking threshold (`0.0` = progressive unmasking only;
    /// `> 0.0` remasks previously unmasked active-block tokens whose confidence falls below
    /// `remask_threshold` before the final step of the block).
    pub remask_threshold: f32,
}

impl MaskedDiffusionParams {
    /// Default parameters derived from `cfg` (`dream` uses timestep-based shifted logits;
    /// `llada` / `llada-moe` use block-based unshifted logits).
    pub fn for_config(cfg: &Config, n_predict: usize, seed: u64) -> Self {
        let len = n_predict.max(1);
        let schedule = if cfg.shift_logits {
            DiffusionSchedule::TimestepBased
        } else {
            DiffusionSchedule::BlockBased
        };
        let block_length = if schedule == DiffusionSchedule::BlockBased {
            len.min(32)
        } else {
            0
        };
        Self {
            steps: len.min(64),
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            mask_token_id: cfg.mask_token.unwrap_or(cfg.mask_token_id),
            shift_logits: cfg.shift_logits,
            algorithm: DiffusionAlgorithm::ConfidenceBased,
            schedule,
            eps: 1e-3,
            block_length,
            alg_temp: 0.0,
            seed,
            remask_threshold: 0.0,
        }
    }
}

/// One bidirectional forward pass returning `[tokens.len() * vocab]` raw logits.
pub trait MaskedDiffusionSession {
    fn step_logits(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<Vec<f32>>;
}

/// Persistent CPU session reusing bound weights and KV/scratch buffers across diffusion steps.
#[derive(Default)]
pub struct CpuMaskedDiffusionSession {
    state: Option<SeamKv>,
}

impl CpuMaskedDiffusionSession {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn reset(&mut self) {
        if let Some(kv) = &mut self.state {
            kv.reset();
        }
    }
}

impl MaskedDiffusionSession for CpuMaskedDiffusionSession {
    fn step_logits(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<Vec<f32>> {
        model.text_diffusion_step_logits_cpu(&mut self.state, tokens, None)
    }
}

/// Persistent Vulkan session reusing bound weights and KV/scratch buffers across diffusion steps.
#[cfg(not(target_os = "macos"))]
#[derive(Default)]
pub struct VulkanMaskedDiffusionSession {
    session: Option<crate::seam::model::DenseVulkanSession>,
    dev: Option<usize>,
}

#[cfg(not(target_os = "macos"))]
impl VulkanMaskedDiffusionSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Pin this session to physical device `idx` (`VulkanN`).
    pub fn new_on(idx: usize) -> Self {
        Self {
            session: None,
            dev: Some(idx),
        }
    }

    /// Wrap an already-opened [`crate::seam::model::DenseVulkanSession`].
    pub fn from_session(session: crate::seam::model::DenseVulkanSession) -> Self {
        Self {
            session: Some(session),
            dev: None,
        }
    }

    pub fn reset(&mut self) {
        if let Some(sess) = &mut self.session {
            sess.reset_cache();
        }
    }

    pub fn device_name(&self) -> Option<String> {
        self.session
            .as_ref()
            .map(crate::seam::model::DenseVulkanSession::device_name)
    }

    pub fn max_ctx(&self) -> Option<usize> {
        self.session.as_ref().map(|s| s.max_ctx)
    }

    pub(crate) fn ensure_session(
        &mut self,
        model: &SeamModel,
    ) -> Result<&mut crate::seam::model::DenseVulkanSession> {
        if self.session.is_none() {
            self.session = Some(match model.engine_cfg().device.ctx {
                Some(infr_core::SizeSpec::Bytes(ctx)) => {
                    model.vulkan_session_on(self.dev, ctx as usize)?
                }
                Some(infr_core::SizeSpec::Percent(f)) => {
                    model.vulkan_session_frac_on(self.dev, f)?
                }
                None => model.vulkan_session_default_on(self.dev)?,
            });
        }
        Ok(self.session.as_mut().expect("session opened above"))
    }
}

#[cfg(not(target_os = "macos"))]
impl MaskedDiffusionSession for VulkanMaskedDiffusionSession {
    fn step_logits(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<Vec<f32>> {
        let sess = self.ensure_session(model)?;
        model.text_diffusion_step_logits_vulkan(sess, tokens, None)
    }
}

/// Persistent Metal session reusing bound weights and KV/scratch buffers across diffusion steps.
#[cfg(target_os = "macos")]
#[derive(Default)]
pub struct MetalMaskedDiffusionSession {
    session: Option<crate::seam::model::DenseMetalSession>,
}

#[cfg(target_os = "macos")]
impl MetalMaskedDiffusionSession {
    pub fn new() -> Self {
        Self::default()
    }

    /// Wrap an already-opened [`crate::seam::model::DenseMetalSession`].
    pub fn from_session(session: crate::seam::model::DenseMetalSession) -> Self {
        Self {
            session: Some(session),
        }
    }

    pub fn reset(&mut self) {
        if let Some(sess) = &mut self.session {
            sess.reset_cache();
        }
    }

    pub fn device_name(&self) -> Option<String> {
        self.session
            .as_ref()
            .map(crate::seam::model::DenseMetalSession::device_name)
    }

    pub fn max_ctx(&self) -> Option<usize> {
        self.session.as_ref().map(|s| s.max_ctx)
    }

    /// Record dispatched Metal kernels on the underlying session backend.
    pub fn observe_dispatches(&mut self, model: &SeamModel, on: bool) -> Result<()> {
        let sess = self.ensure_session(model)?;
        sess.observe_dispatches(on);
        Ok(())
    }

    /// Return the Metal kernel names dispatched since observation was enabled.
    pub fn dispatched_kernel_names(&self) -> Vec<&'static str> {
        self.session.as_ref().map_or_else(
            Vec::new,
            crate::seam::model::DenseMetalSession::dispatched_kernel_names,
        )
    }

    pub(crate) fn ensure_session(
        &mut self,
        model: &SeamModel,
    ) -> Result<&mut crate::seam::model::DenseMetalSession> {
        if self.session.is_none() {
            let max_ctx = crate::seam::one_shot_ctx(model.config(), model.engine_cfg());
            self.session = Some(model.metal_session(max_ctx)?);
        }
        Ok(self.session.as_mut().expect("session opened above"))
    }
}

#[cfg(target_os = "macos")]
impl MaskedDiffusionSession for MetalMaskedDiffusionSession {
    fn step_logits(&mut self, model: &SeamModel, tokens: &[u32]) -> Result<Vec<f32>> {
        let sess = self.ensure_session(model)?;
        model.text_diffusion_step_logits_metal(sess, tokens, None)
    }
}

/// Evenly partition `mask_count` tokens across `steps` steps (`get_num_transfer_tokens`).
fn block_transfer_counts(mask_count: usize, steps: usize) -> Vec<usize> {
    let steps = steps.max(1);
    let base = mask_count / steps;
    let rem = mask_count % steps;
    (0..steps).map(|i| base + usize::from(i < rem)).collect()
}

/// Compute how many tokens to transfer on `step` (`diffusion.cpp::calculate_transfer_count`).
fn calculate_transfer_count(
    step: usize,
    total_steps: usize,
    remaining_masked: usize,
    schedule: DiffusionSchedule,
    eps: f32,
    num_transfer_tokens: &[usize],
) -> usize {
    if remaining_masked == 0 {
        return 0;
    }
    if step + 1 >= total_steps {
        return remaining_masked;
    }
    match schedule {
        DiffusionSchedule::TimestepBased => {
            let denom = total_steps.max(1) as f32;
            let t = 1.0 - (step as f32 / denom) * (1.0 - eps);
            let s = 1.0 - ((step + 1) as f32 / denom) * (1.0 - eps);
            let p_transfer = if t > 0.0 {
                (1.0 - s / t).clamp(0.0, 1.0)
            } else {
                1.0
            };
            ((remaining_masked as f32) * p_transfer) as usize
        }
        DiffusionSchedule::BlockBased => num_transfer_tokens
            .get(step)
            .copied()
            .unwrap_or_else(|| remaining_masked / (total_steps - step).max(1))
            .min(remaining_masked),
    }
}

/// Row slice predicting token `pos`, honoring `shift_logits`.
pub(crate) fn logits_row_for_pos(
    logits: &[f32],
    vocab: usize,
    pos: usize,
    shift_logits: bool,
) -> &[f32] {
    let row = if shift_logits {
        pos.saturating_sub(1)
    } else {
        pos
    };
    let start = row * vocab;
    &logits[start..start + vocab]
}

/// Compute `(sampled_token, confidence)` for one position's logit row.
fn score_position(row: &[f32], params: &MaskedDiffusionParams, rng: &mut Rng) -> (u32, f32) {
    let n = row.len();
    // Softmax over the row (or temperature-scaled distribution) to compute probabilities and
    // confidence.
    let inv_temp = if params.temperature > 0.0 {
        1.0 / params.temperature
    } else {
        1.0
    };
    let maxl = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probs = vec![0.0f32; n];
    let mut sum = 0.0f64;
    for (i, &l) in row.iter().enumerate() {
        let e = infr_core::math::exp((l - maxl) * inv_temp);
        probs[i] = e;
        sum += e as f64;
    }
    if sum > 0.0 && sum.is_finite() {
        let inv_sum = (1.0 / sum) as f32;
        for p in &mut probs {
            *p *= inv_sum;
        }
    } else {
        probs.fill(1.0 / n.max(1) as f32);
    }

    let sampled = if params.temperature <= 0.0 || params.top_k == 1 {
        crate::sampling::argmax(row) as u32
    } else {
        let mut rng_state = rng.next_u64();
        crate::sampling::sample_logits(
            row,
            crate::sampling::Sampler {
                temp: params.temperature,
                top_k: params.top_k,
                top_p: params.top_p,
                min_p: 0.0,
            },
            &mut rng_state,
        )
    };

    let conf = match params.algorithm {
        DiffusionAlgorithm::ConfidenceBased | DiffusionAlgorithm::Origin => probs[sampled as usize],
        DiffusionAlgorithm::EntropyBased => {
            let eps = 1e-10f32;
            let h: f32 = probs
                .iter()
                .map(|&p| p * infr_core::math::ln(p + eps))
                .sum();
            -h
        }
        DiffusionAlgorithm::MarginBased => {
            let mut top1 = 0.0f32;
            let mut top2 = 0.0f32;
            for &p in &probs {
                if p > top1 {
                    top2 = top1;
                    top1 = p;
                } else if p > top2 {
                    top2 = p;
                }
            }
            top1 - top2
        }
        DiffusionAlgorithm::Random => rng.next_f32_01(),
    };

    (sampled, conf)
}

/// Run masked text diffusion generation over `prompt_tokens` for `n_predict` output tokens.
#[expect(
    clippy::too_many_arguments,
    reason = "each argument is a separate input of the masked diffusion turn"
)]
#[cfg_attr(feature = "profile", infr_prof::instrument)]
pub fn masked_diffusion_generate(
    session: &mut impl MaskedDiffusionSession,
    model: &SeamModel,
    prompt_tokens: &[u32],
    vocab: usize,
    eos_ids: &[u32],
    params: &MaskedDiffusionParams,
    n_predict: usize,
    mut on_step: Option<&mut dyn FnMut(StepView)>,
    should_stop: Option<&dyn Fn() -> bool>,
) -> Result<DiffusionGenResult> {
    if prompt_tokens.is_empty() {
        bail!("masked diffusion requires a non-empty prompt");
    }
    if n_predict == 0 {
        return Ok(DiffusionGenResult {
            tokens: Vec::new(),
            stats: GenStats {
                n_prompt: prompt_tokens.len(),
                prompt_secs: 0.0,
                n_gen: 0,
                decode_secs: 0.0,
                n_cached: 0,
                ctx_full: false,
                natural_stop: false,
                grammar_stuck: false,
                n_chained: 0,
                decode_chain_allowed: None,
            },
            steps: 0,
            blocks: 0,
        });
    }
    if (params.mask_token_id as usize) >= vocab {
        bail!(
            "mask_token_id {} out of range for vocab size {vocab}",
            params.mask_token_id
        );
    }

    let n_input = prompt_tokens.len();
    let total_len = n_input + n_predict;
    let mut seq = Vec::with_capacity(total_len);
    seq.extend_from_slice(prompt_tokens);
    seq.resize(total_len, params.mask_token_id);

    let (num_blocks, block_len) = match params.schedule {
        DiffusionSchedule::TimestepBased => (1, n_predict),
        DiffusionSchedule::BlockBased => {
            let bl = if params.block_length == 0 {
                n_predict
            } else {
                params.block_length.min(n_predict)
            };
            (n_predict.div_ceil(bl), bl)
        }
    };

    let total_steps = params.steps.max(num_blocks);
    let steps_per_block = (total_steps / num_blocks).max(1);
    let mut rng = Rng::new(params.seed);
    let aborted =
        || should_stop.map_or_else(infr_core::shutdown::shutdown_requested, |stop| stop());

    let mut steps_run = 0usize;
    let mut prompt_secs = 0.0f64;
    let mut decode_secs = 0.0f64;

    for block_idx in 0..num_blocks {
        let block_start = n_input + block_idx * block_len;
        let block_end = (block_start + block_len).min(total_len);
        let initial_masks = seq[block_start..block_end]
            .iter()
            .filter(|&&t| t == params.mask_token_id)
            .count();
        let transfer_schedule = if params.schedule == DiffusionSchedule::BlockBased {
            block_transfer_counts(initial_masks, steps_per_block)
        } else {
            Vec::new()
        };

        for step in 0..steps_per_block {
            if aborted() {
                break;
            }
            let mask_positions: Vec<usize> = (block_start..block_end)
                .filter(|&pos| seq[pos] == params.mask_token_id)
                .collect();
            if mask_positions.is_empty() {
                break;
            }

            let t0 = std::time::Instant::now();
            let logits = session.step_logits(model, &seq)?;
            let elapsed = t0.elapsed().as_secs_f64();
            if steps_run == 0 {
                prompt_secs = elapsed;
            } else {
                decode_secs += elapsed;
            }
            steps_run += 1;

            if logits.len() != total_len * vocab {
                bail!(
                    "masked diffusion step returned {} logits, expected {}",
                    logits.len(),
                    total_len * vocab
                );
            }

            let mut sampled_tokens = Vec::with_capacity(mask_positions.len());
            let mut confidences: Vec<(f32, usize)> = Vec::with_capacity(mask_positions.len());
            for (idx, &pos) in mask_positions.iter().enumerate() {
                let row = logits_row_for_pos(&logits, vocab, pos, params.shift_logits);
                let (tok, conf) = score_position(row, params, &mut rng);
                sampled_tokens.push(tok);
                confidences.push((conf, idx));
            }

            let transfer_count = calculate_transfer_count(
                step,
                steps_per_block,
                mask_positions.len(),
                params.schedule,
                params.eps,
                &transfer_schedule,
            );

            if params.algorithm == DiffusionAlgorithm::Origin {
                let p_transfer = transfer_count as f32 / mask_positions.len() as f32;
                for (idx, &pos) in mask_positions.iter().enumerate() {
                    if rng.next_f32_01() < p_transfer {
                        seq[pos] = sampled_tokens[idx];
                    }
                }
            } else if transfer_count > 0 {
                let k = transfer_count.min(confidences.len());
                if params.alg_temp <= 0.0 {
                    confidences.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
                    for &(_, idx) in &confidences[..k] {
                        let pos = mask_positions[idx];
                        seq[pos] = sampled_tokens[idx];
                    }
                } else {
                    let mut chosen = vec![false; confidences.len()];
                    let mut scores: Vec<f32> = confidences
                        .iter()
                        .map(|&(c, _)| c / params.alg_temp)
                        .collect();
                    for _ in 0..k {
                        let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let mut probs: Vec<f32> = scores
                            .iter()
                            .enumerate()
                            .map(|(i, &s)| {
                                if chosen[i] {
                                    0.0
                                } else {
                                    infr_core::math::exp(s - max_s)
                                }
                            })
                            .collect();
                        let sum: f32 = probs.iter().sum();
                        if sum <= 0.0 || !sum.is_finite() {
                            if let Some((i, _)) = chosen.iter().enumerate().find(|&(_, &c)| !c) {
                                chosen[i] = true;
                                seq[mask_positions[i]] = sampled_tokens[i];
                            }
                            continue;
                        }
                        for p in &mut probs {
                            *p /= sum;
                        }
                        let mut u = rng.next_f32_01();
                        let mut pick = chosen.len() - 1;
                        for (i, &p) in probs.iter().enumerate() {
                            if !chosen[i] {
                                if u <= p {
                                    pick = i;
                                    break;
                                }
                                u -= p;
                            }
                        }
                        chosen[pick] = true;
                        scores[pick] = f32::NEG_INFINITY;
                        seq[mask_positions[pick]] = sampled_tokens[pick];
                    }
                }
            }

            // Optional low-confidence remasking on already-unmasked positions before the final
            // step of the block.
            if params.remask_threshold > 0.0 && step + 1 < steps_per_block {
                for (offset, tok) in seq[block_start..block_end].iter_mut().enumerate() {
                    if *tok != params.mask_token_id {
                        let pos = block_start + offset;
                        let row = logits_row_for_pos(&logits, vocab, pos, params.shift_logits);
                        let (_, conf) = score_position(row, params, &mut rng);
                        if conf < params.remask_threshold {
                            *tok = params.mask_token_id;
                        }
                    }
                }
            }

            if let Some(cb) = on_step.as_deref_mut() {
                let accepted: Vec<bool> = seq[n_input..total_len]
                    .iter()
                    .map(|&t| t != params.mask_token_id)
                    .collect();
                cb(StepView {
                    block: block_idx,
                    step,
                    max_steps: steps_per_block,
                    canvas: &seq[n_input..total_len],
                    accepted: &accepted,
                    committed_before: 0,
                });
            }
        }
    }

    let raw_canvas = &seq[n_input..total_len];
    let cut = trim_canvas(raw_canvas, |t| eos_ids.contains(&t));
    let take = budget_take(cut, 0, n_predict);
    let response = raw_canvas[..take].to_vec();
    let natural_stop = cut < n_predict && take == cut;

    Ok(DiffusionGenResult {
        tokens: response,
        stats: GenStats {
            n_prompt: n_input,
            prompt_secs,
            n_gen: take,
            decode_secs,
            n_cached: 0,
            ctx_full: false,
            natural_stop,
            grammar_stuck: false,
            n_chained: 0,
            decode_chain_allowed: None,
        },
        steps: steps_run,
        blocks: num_blocks,
    })
}
