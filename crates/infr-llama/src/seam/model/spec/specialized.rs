//! Specialized [`SpecDrafter`] adapters for `eagle3`, `dflash`, and `gemma4-assistant` wired to
//! target-model hidden-state and shared-KV taps.

use super::super::*;
use super::drafter::{DraftProposal, SpecDrafter};
use crate::sampling::{RequestCtx, Sampler, abort_requested, sample_from_dist, truncated_dist};
use crate::seam::{TargetTapSpec, TargetTaps};
use anyhow::{Result, anyhow, bail};
use infr_core::WeightSource;

/// Validate that a specialized draft model (`eagle3`, `dflash`, or `gemma4-assistant`) is
/// compatible with `target` before opening any drafter session.
pub fn validate_specialized_draft(target: &SeamModel, draft: &SeamModel) -> Result<()> {
    let tc = &target.cfg;
    let dc = &draft.cfg;
    if dc.vocab != tc.vocab {
        bail!(
            "speculative decoding: target vocab ({}) != draft vocab ({})",
            tc.vocab,
            dc.vocab
        );
    }
    if let Some(d2t_info) = draft.gguf.tensors().iter().find(|t| t.name == "d2t") {
        if d2t_info.dtype != infr_core::tensor::DType::I64 {
            bail!(
                "speculative decoding: draft d2t tensor has dtype {:?}, expected I64",
                d2t_info.dtype
            );
        }
        let raw = draft.gguf.tensor_bytes(&d2t_info.name)?;
        let (chunks, rem) = raw.as_chunks::<8>();
        if !rem.is_empty() {
            bail!(
                "speculative decoding: draft d2t byte length {} is not a multiple of 8",
                raw.len()
            );
        }
        for (i, &chunk) in chunks.iter().enumerate() {
            let t_idx = i64::from_le_bytes(chunk);
            if t_idx < 0 || t_idx as usize >= tc.vocab {
                bail!(
                    "speculative decoding: draft d2t[{i}] = {t_idx} out of range for target vocab {}",
                    tc.vocab
                );
            }
        }
    }
    if dc.eagle3 {
        if dc.target_hidden_size != tc.n_embd {
            bail!(
                "eagle3: target_hidden_size ({}) != target n_embd ({})",
                dc.target_hidden_size,
                tc.n_embd
            );
        }
        for &l in &dc.target_layers {
            if l as usize >= tc.n_layer {
                bail!(
                    "eagle3: target_layers entry {l} out of range for target n_layer ({})",
                    tc.n_layer
                );
            }
        }
        let has_own_embd = draft
            .gguf
            .tensors()
            .iter()
            .any(|t| t.name == "token_embd.weight");
        if !has_own_embd && dc.n_embd != tc.n_embd {
            bail!(
                "eagle3: checkpoint omits token_embd.weight and draft n_embd ({}) != target n_embd ({})",
                dc.n_embd,
                tc.n_embd
            );
        }
        let has_own_lm = draft
            .gguf
            .tensors()
            .iter()
            .any(|t| t.name == "output.weight");
        if !has_own_lm && dc.n_embd != tc.n_embd {
            bail!(
                "eagle3: checkpoint omits output.weight and draft n_embd ({}) != target n_embd ({})",
                dc.n_embd,
                tc.n_embd
            );
        }
    } else if dc.dflash {
        if dc.n_embd != tc.n_embd {
            bail!(
                "dflash: draft n_embd ({}) != target n_embd ({})",
                dc.n_embd,
                tc.n_embd
            );
        }
        for &l in &dc.target_layers {
            if l as usize >= tc.n_layer {
                bail!(
                    "dflash: target_layers entry {l} out of range for target n_layer ({})",
                    tc.n_layer
                );
            }
        }
    } else if dc.gemma4_assistant {
        if dc.n_embd_out != tc.n_embd {
            bail!(
                "gemma4-assistant: embedding_length_out ({}) != target n_embd ({})",
                dc.n_embd_out,
                tc.n_embd
            );
        }
        let _ = resolve_gemma4_shared_kv_layers(tc, dc)?;
    }
    Ok(())
}

fn resolve_gemma4_shared_kv_layers(
    tc: &crate::Config,
    dc: &crate::Config,
) -> Result<(Option<usize>, Option<usize>)> {
    let draft_has_swa = (0..dc.n_layer).any(|l| dc.is_swa_layer(l));
    let draft_has_full = (0..dc.n_layer).any(|l| !dc.is_swa_layer(l));
    let swa_layer = if draft_has_swa {
        let l = (0..tc.n_layer)
            .rev()
            .find(|&l| tc.is_swa_layer(l) && tc.kv_src_layer(l) == l)
            .ok_or_else(|| anyhow!("gemma4-assistant: target model has no own-KV SWA layer"))?;
        let d_l = (0..dc.n_layer)
            .find(|&l| dc.is_swa_layer(l))
            .expect("draft_has_swa");
        let t_w = tc.layer_n_kv(l) * tc.layer_head_dim(l);
        let d_w = dc.layer_n_kv(d_l) * dc.layer_head_dim(d_l);
        if t_w != d_w {
            bail!(
                "gemma4-assistant: target SWA KV row width ({t_w}) != draft SWA KV row width ({d_w})"
            );
        }
        Some(l)
    } else {
        None
    };
    let full_layer = if draft_has_full {
        let l = (0..tc.n_layer)
            .rev()
            .find(|&l| !tc.is_swa_layer(l) && tc.kv_src_layer(l) == l)
            .ok_or_else(|| {
                anyhow!("gemma4-assistant: target model has no own-KV full-attention layer")
            })?;
        let d_l = (0..dc.n_layer)
            .find(|&l| !dc.is_swa_layer(l))
            .expect("draft_has_full");
        let t_w = tc.layer_n_kv(l) * tc.layer_head_dim(l);
        let d_w = dc.layer_n_kv(d_l) * dc.layer_head_dim(d_l);
        if t_w != d_w {
            bail!(
                "gemma4-assistant: target full-attention KV row width ({t_w}) != draft full-attention KV row width ({d_w})"
            );
        }
        Some(l)
    } else {
        None
    };
    Ok((swa_layer, full_layer))
}

fn load_target_lm_head(target: &SeamModel) -> Result<Vec<f32>> {
    if target
        .gguf
        .tensors()
        .iter()
        .any(|t| t.name == "output.weight")
    {
        let (w, _) = crate::quant::load_tensor_dequant(&target.gguf, "output.weight")?;
        Ok(w)
    } else {
        Ok(target.embd().get()?.to_vec())
    }
}

fn project_lm_head(
    hidden: &[f32],
    lm_head: &[f32],
    rows: usize,
    ne: usize,
    vocab: usize,
    softcap: f32,
) -> Vec<f32> {
    let mut logits = vec![0.0f32; rows * vocab];
    for r in 0..rows {
        let x = &hidden[r * ne..(r + 1) * ne];
        let dst = &mut logits[r * vocab..(r + 1) * vocab];
        for (v, out) in dst.iter_mut().enumerate() {
            let w = &lm_head[v * ne..(v + 1) * ne];
            let mut acc = 0.0f32;
            for i in 0..ne {
                acc += x[i] * w[i];
            }
            *out = if softcap > 0.0 {
                softcap * infr_core::math::tanh(acc / softcap)
            } else {
                acc
            };
        }
    }
    logits
}

fn gather_embds(table: &[f32], tokens: &[u32], ne: usize, vocab: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(tokens.len() * ne);
    for &t in tokens {
        let idx = t as usize;
        if idx >= vocab {
            bail!("drafter token id {t} out of range for vocab {vocab}");
        }
        out.extend_from_slice(&table[idx * ne..(idx + 1) * ne]);
    }
    Ok(out)
}

fn sample_row(
    row_logits: &[f32],
    sampler: Sampler,
    rng: &mut u64,
    greedy: bool,
) -> (u32, Option<Vec<(u32, f32)>>) {
    if greedy {
        (crate::sampling::argmax(row_logits) as u32, None)
    } else {
        let q = truncated_dist(row_logits, sampler);
        let tok = sample_from_dist(&q, rng);
        (tok, Some(q))
    }
}

/// [`SpecDrafter`] adapter for `arch = "eagle3"` backed by [`Eagle3Session`].
pub struct Eagle3Drafter {
    session: Eagle3Session,
    target_layers: Vec<u32>,
    target_ne: usize,
    draft_ne: usize,
    vocab: usize,
    target_softcap: f32,
    ignore_eos: bool,
    eos_ids: Vec<u32>,
    target_embd: Option<Vec<f32>>,
    target_lm_head: Option<Vec<f32>>,
    pending_g: Vec<f32>,
    synced_len: usize,
}

impl Eagle3Drafter {
    /// Wrap an opened [`Eagle3Session`] after validating target/draft compatibility.
    pub fn new(target: &SeamModel, draft: &SeamModel, session: Eagle3Session) -> Result<Self> {
        if !draft.cfg.eagle3 {
            bail!("Eagle3Drafter requires an eagle3 draft model");
        }
        validate_specialized_draft(target, draft)?;
        let target_embd = if session.has_own_token_embd() {
            None
        } else {
            Some(target.embd().get()?.to_vec())
        };
        let target_lm_head = if session.has_own_lm_head() {
            None
        } else {
            Some(load_target_lm_head(target)?)
        };
        Ok(Self {
            session,
            target_layers: draft.cfg.target_layers.clone(),
            target_ne: target.cfg.n_embd,
            draft_ne: draft.cfg.n_embd,
            vocab: target.cfg.vocab,
            target_softcap: target.cfg.final_softcap,
            ignore_eos: target.ecfg.sampling.ignore_eos,
            eos_ids: target.cfg.eos_ids.clone(),
            target_embd,
            target_lm_head,
            pending_g: Vec::new(),
            synced_len: 0,
        })
    }

    fn step_forward(
        &mut self,
        tokens: &[u32],
        inp_g: &[f32],
        start_pos: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let out = if let Some(ref embd) = self.target_embd {
            let te = gather_embds(embd, tokens, self.draft_ne, self.vocab)?;
            self.session
                .forward_step_with_embds(&te, inp_g, start_pos)?
        } else {
            self.session.forward_step(tokens, inp_g, start_pos)?
        };
        let logits = if out.logits.is_empty() {
            let lm = self
                .target_lm_head
                .as_deref()
                .ok_or_else(|| anyhow!("eagle3: missing both own and target LM head"))?;
            project_lm_head(
                &out.hidden_normed,
                lm,
                tokens.len(),
                self.draft_ne,
                self.vocab,
                self.target_softcap,
            )
        } else {
            out.logits
        };
        Ok((logits, out.h_next))
    }

    fn is_eos(&self, tok: u32) -> bool {
        !self.ignore_eos && self.eos_ids.contains(&tok)
    }
}

impl SpecDrafter for Eagle3Drafter {
    fn tap_spec(&self) -> TargetTapSpec {
        TargetTapSpec {
            layer_taps: self.target_layers.clone(),
            want_h: false,
            shared_kv_layers: Vec::new(),
        }
    }

    fn on_prefill(&mut self, _prompt: &[u32], taps: &TargetTaps) -> Result<()> {
        self.synced_len = 0;
        self.pending_g = if taps.rows > 0 {
            self.session.encode_target_features(&taps.layer_taps)?
        } else {
            Vec::new()
        };
        Ok(())
    }

    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        if k == 0 || abort_requested(req) {
            return Ok(DraftProposal::default());
        }
        let n_pending = self.pending_g.len() / self.draft_ne;
        if n_pending == 0 || committed.len() < self.synced_len + 1 + n_pending {
            return Ok(DraftProposal::default());
        }
        if self.synced_len + n_pending > self.session.max_ctx() {
            return Ok(DraftProposal::default());
        }
        let pending_tokens = &committed[self.synced_len + 1..self.synced_len + 1 + n_pending];
        let pending_g = std::mem::take(&mut self.pending_g);
        let (logits, h_next) = self.step_forward(pending_tokens, &pending_g, self.synced_len)?;
        self.synced_len += n_pending;

        let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
        let last_logits = &logits[(n_pending - 1) * self.vocab..n_pending * self.vocab];
        let (mut prev_tok, first_q) = sample_row(last_logits, sampler, rng, greedy);
        let mut prev_h =
            h_next[(n_pending - 1) * self.draft_ne..n_pending * self.draft_ne].to_vec();

        let mut tokens = Vec::with_capacity(k);
        let mut probs = if greedy {
            Vec::new()
        } else {
            Vec::with_capacity(k)
        };
        tokens.push(prev_tok);
        if let Some(q) = first_q {
            probs.push(q);
        }
        if self.is_eos(prev_tok) {
            return Ok(DraftProposal { tokens, probs });
        }

        for j in 1..k {
            if abort_requested(req) || self.synced_len + j > self.session.max_ctx() {
                break;
            }
            let pos = self.synced_len + j - 1;
            let (step_logits, step_h) = self.step_forward(&[prev_tok], &prev_h, pos)?;
            let (tok, q) = sample_row(&step_logits[..self.vocab], sampler, rng, greedy);
            tokens.push(tok);
            if let Some(qv) = q {
                probs.push(qv);
            }
            prev_tok = tok;
            prev_h = step_h;
            if self.is_eos(tok) {
                break;
            }
        }
        Ok(DraftProposal { tokens, probs })
    }

    fn on_verify_taps(
        &mut self,
        _proposed: usize,
        _accepted: usize,
        committed: &[u32],
        taps: &TargetTaps,
    ) -> Result<()> {
        let want = committed.len().saturating_sub(self.synced_len);
        if want == 0 || taps.rows == 0 {
            self.pending_g.clear();
            return Ok(());
        }
        let row_off = self.synced_len.saturating_sub(taps.start_pos);
        let end_row = (row_off + want).min(taps.rows);
        if end_row <= row_off {
            self.pending_g.clear();
            return Ok(());
        }
        let row_w = self.target_layers.len() * self.target_ne;
        let slice = &taps.layer_taps[row_off * row_w..end_row * row_w];
        self.pending_g = self.session.encode_target_features(slice)?;
        Ok(())
    }

    fn reset(&mut self) {
        self.pending_g.clear();
        self.synced_len = 0;
    }
}

/// [`SpecDrafter`] adapter for base `arch = "dflash"` backed by [`DflashSession`].
pub struct DflashDrafter {
    session: DflashSession,
    target_layers: Vec<u32>,
    ne: usize,
    vocab: usize,
    target_softcap: f32,
    mask_token: u32,
    block_size: usize,
    target_embd: Option<Vec<f32>>,
    target_lm_head: Option<Vec<f32>>,
    injected_len: usize,
}

impl DflashDrafter {
    /// Wrap an opened [`DflashSession`] after validating target/draft compatibility.
    pub fn new(target: &SeamModel, draft: &SeamModel, session: DflashSession) -> Result<Self> {
        if !draft.cfg.dflash {
            bail!("DflashDrafter requires a dflash draft model");
        }
        validate_specialized_draft(target, draft)?;
        let mask_token = draft
            .cfg
            .mask_token
            .or(target.cfg.mask_token)
            .unwrap_or(draft.cfg.mask_token_id);
        if mask_token as usize >= target.cfg.vocab {
            bail!(
                "dflash: mask token id {mask_token} out of range for target vocab {}",
                target.cfg.vocab
            );
        }
        let target_embd = if session.has_own_token_embd() {
            None
        } else {
            Some(target.embd().get()?.to_vec())
        };
        let target_lm_head = if session.has_own_lm_head() {
            None
        } else {
            Some(load_target_lm_head(target)?)
        };
        Ok(Self {
            session,
            target_layers: draft.cfg.target_layers.clone(),
            ne: target.cfg.n_embd,
            vocab: target.cfg.vocab,
            target_softcap: target.cfg.final_softcap,
            mask_token,
            block_size: draft.cfg.dflash_block_size,
            target_embd,
            target_lm_head,
            injected_len: 0,
        })
    }
}

impl SpecDrafter for DflashDrafter {
    fn tap_spec(&self) -> TargetTapSpec {
        TargetTapSpec {
            layer_taps: self.target_layers.clone(),
            want_h: false,
            shared_kv_layers: Vec::new(),
        }
    }

    fn on_prefill(&mut self, _prompt: &[u32], taps: &TargetTaps) -> Result<()> {
        self.injected_len = 0;
        if taps.rows > 0 {
            self.session.inject_target_kv(&taps.layer_taps, 0)?;
            self.injected_len = taps.rows;
        }
        Ok(())
    }

    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        if k == 0 || abort_requested(req) || committed.len() <= self.injected_len {
            return Ok(DraftProposal::default());
        }
        let max_by_block = if self.block_size > 1 {
            k.min(self.block_size - 1)
        } else {
            k
        };
        let room = self.session.max_ctx().saturating_sub(self.injected_len + 1);
        let n_draft = max_by_block.min(room);
        if n_draft == 0 {
            return Ok(DraftProposal::default());
        }
        let mut block = Vec::with_capacity(1 + n_draft);
        block.push(committed[self.injected_len]);
        block.resize(1 + n_draft, self.mask_token);

        let out = if let Some(ref embd) = self.target_embd {
            let te = gather_embds(embd, &block, self.ne, self.vocab)?;
            self.session.draft_embds(&te, self.injected_len)?
        } else {
            self.session.draft_tokens(&block, self.injected_len)?
        };
        let logits = if out.logits.is_empty() {
            let lm = self
                .target_lm_head
                .as_deref()
                .ok_or_else(|| anyhow!("dflash: missing both own and target LM head"))?;
            project_lm_head(
                &out.hidden,
                lm,
                block.len(),
                self.ne,
                self.vocab,
                self.target_softcap,
            )
        } else {
            out.logits
        };

        let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
        let mut tokens = Vec::with_capacity(n_draft);
        let mut probs = if greedy {
            Vec::new()
        } else {
            Vec::with_capacity(n_draft)
        };
        for j in 1..=n_draft {
            let row = &logits[j * self.vocab..(j + 1) * self.vocab];
            let (tok, q) = sample_row(row, sampler, rng, greedy);
            tokens.push(tok);
            if let Some(qv) = q {
                probs.push(qv);
            }
        }
        Ok(DraftProposal { tokens, probs })
    }

    fn on_verify_taps(
        &mut self,
        _proposed: usize,
        _accepted: usize,
        committed: &[u32],
        taps: &TargetTaps,
    ) -> Result<()> {
        let want = committed.len().saturating_sub(self.injected_len);
        if want == 0 || taps.rows == 0 {
            return Ok(());
        }
        let row_off = self.injected_len.saturating_sub(taps.start_pos);
        let end_row = (row_off + want).min(taps.rows);
        if end_row <= row_off {
            return Ok(());
        }
        let row_w = self.target_layers.len() * self.ne;
        let slice = &taps.layer_taps[row_off * row_w..end_row * row_w];
        self.session.inject_target_kv(slice, self.injected_len)?;
        self.injected_len += end_row - row_off;
        Ok(())
    }

    fn reset(&mut self) {
        self.injected_len = 0;
    }
}

/// [`SpecDrafter`] adapter for `arch = "gemma4-assistant"` backed by [`Gemma4AssistantSession`].
pub struct Gemma4AssistantDrafter {
    session: Gemma4AssistantSession,
    swa_target_layer: Option<usize>,
    full_target_layer: Option<usize>,
    backbone_ne: usize,
    vocab: usize,
    ignore_eos: bool,
    eos_ids: Vec<u32>,
    target_embd: Vec<f32>,
    seeded_kv_len: usize,
    last_h: Vec<f32>,
}

impl Gemma4AssistantDrafter {
    /// Wrap an opened [`Gemma4AssistantSession`] after validating target/draft compatibility.
    pub fn new(
        target: &SeamModel,
        draft: &SeamModel,
        session: Gemma4AssistantSession,
    ) -> Result<Self> {
        if !draft.cfg.gemma4_assistant {
            bail!("Gemma4AssistantDrafter requires a gemma4-assistant draft model");
        }
        validate_specialized_draft(target, draft)?;
        let (swa_target_layer, full_target_layer) =
            resolve_gemma4_shared_kv_layers(&target.cfg, &draft.cfg)?;
        let target_embd = target.embd().get()?.to_vec();
        Ok(Self {
            session,
            swa_target_layer,
            full_target_layer,
            backbone_ne: target.cfg.n_embd,
            vocab: target.cfg.vocab,
            ignore_eos: target.ecfg.sampling.ignore_eos,
            eos_ids: target.cfg.eos_ids.clone(),
            target_embd,
            seeded_kv_len: 0,
            last_h: Vec::new(),
        })
    }

    fn seed_kv_slice(
        &mut self,
        taps: &TargetTaps,
        row_off: usize,
        row_end: usize,
        dst_pos: usize,
    ) -> Result<()> {
        let count = row_end - row_off;
        for layer_data in &taps.shared_kv {
            let kvrow = layer_data.k.len() / taps.rows;
            let k_slice = &layer_data.k[row_off * kvrow..(row_off + count) * kvrow];
            let v_slice = &layer_data.v[row_off * kvrow..(row_off + count) * kvrow];
            if Some(layer_data.layer) == self.swa_target_layer {
                self.session
                    .seed_shared_kv(true, k_slice, v_slice, dst_pos)?;
            }
            if Some(layer_data.layer) == self.full_target_layer {
                self.session
                    .seed_shared_kv(false, k_slice, v_slice, dst_pos)?;
            }
        }
        Ok(())
    }

    fn is_eos(&self, tok: u32) -> bool {
        !self.ignore_eos && self.eos_ids.contains(&tok)
    }
}

impl SpecDrafter for Gemma4AssistantDrafter {
    fn tap_spec(&self) -> TargetTapSpec {
        let mut shared_kv_layers = Vec::new();
        if let Some(l) = self.swa_target_layer {
            shared_kv_layers.push(l);
        }
        if let Some(l) = self.full_target_layer
            && !shared_kv_layers.contains(&l)
        {
            shared_kv_layers.push(l);
        }
        TargetTapSpec {
            layer_taps: Vec::new(),
            want_h: true,
            shared_kv_layers,
        }
    }

    fn on_prefill(&mut self, _prompt: &[u32], taps: &TargetTaps) -> Result<()> {
        self.seeded_kv_len = 0;
        self.last_h.clear();
        if taps.rows == 0 {
            return Ok(());
        }
        self.seed_kv_slice(taps, 0, taps.rows, 0)?;
        self.seeded_kv_len = taps.rows;
        let off = (taps.rows - 1) * self.backbone_ne;
        self.last_h = taps.h_out[off..off + self.backbone_ne].to_vec();
        Ok(())
    }

    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        if k == 0
            || abort_requested(req)
            || self.seeded_kv_len == 0
            || self.last_h.len() != self.backbone_ne
            || committed.len() <= self.seeded_kv_len
        {
            return Ok(DraftProposal::default());
        }
        let greedy = sampler.temp <= 0.0 || sampler.top_k == 1;
        let mut prev_tok = committed[self.seeded_kv_len];
        let mut prev_h = self.last_h.clone();
        let mut tokens = Vec::with_capacity(k);
        let mut probs = if greedy {
            Vec::new()
        } else {
            Vec::with_capacity(k)
        };
        let kv_len = self.seeded_kv_len;
        let start_pos = kv_len - 1;
        for _ in 0..k {
            if abort_requested(req) {
                break;
            }
            let embd = gather_embds(&self.target_embd, &[prev_tok], self.backbone_ne, self.vocab)?;
            let out = self
                .session
                .forward_step(&embd, &prev_h, kv_len, start_pos)?;
            let (tok, q) = sample_row(&out.logits[..self.vocab], sampler, rng, greedy);
            tokens.push(tok);
            if let Some(qv) = q {
                probs.push(qv);
            }
            prev_tok = tok;
            prev_h = out.h_next;
            if self.is_eos(tok) {
                break;
            }
        }
        Ok(DraftProposal { tokens, probs })
    }

    fn on_verify_taps(
        &mut self,
        _proposed: usize,
        _accepted: usize,
        committed: &[u32],
        taps: &TargetTaps,
    ) -> Result<()> {
        let want = committed.len().saturating_sub(self.seeded_kv_len);
        if want == 0 || taps.rows == 0 {
            return Ok(());
        }
        let row_off = self.seeded_kv_len.saturating_sub(taps.start_pos);
        let end_row = (row_off + want).min(taps.rows);
        if end_row <= row_off {
            return Ok(());
        }
        self.seed_kv_slice(taps, row_off, end_row, self.seeded_kv_len)?;
        let h_off = (end_row - 1) * self.backbone_ne;
        self.last_h = taps.h_out[h_off..h_off + self.backbone_ne].to_vec();
        self.seeded_kv_len += end_row - row_off;
        Ok(())
    }

    fn reset(&mut self) {
        self.seeded_kv_len = 0;
        self.last_h.clear();
    }
}

/// Polymorphic specialized drafter dispatched by draft GGUF architecture (`eagle3`, `dflash`,
/// `gemma4-assistant`).
pub enum SpecializedDrafter {
    Eagle3(Eagle3Drafter),
    Dflash(DflashDrafter),
    Gemma4Assistant(Gemma4AssistantDrafter),
}

impl SpecializedDrafter {
    /// Open a CPU specialized drafter matching `draft.config()`.
    pub fn open_cpu(target: &SeamModel, draft: &SeamModel, max_ctx: usize) -> Result<Self> {
        validate_specialized_draft(target, draft)?;
        if draft.cfg.eagle3 {
            let sess = draft.eagle3_cpu_session(max_ctx)?;
            Ok(Self::Eagle3(Eagle3Drafter::new(target, draft, sess)?))
        } else if draft.cfg.dflash {
            let sess = draft.dflash_cpu_session(max_ctx)?;
            Ok(Self::Dflash(DflashDrafter::new(target, draft, sess)?))
        } else if draft.cfg.gemma4_assistant {
            let sess = draft.gemma4_assistant_cpu_session(max_ctx)?;
            Ok(Self::Gemma4Assistant(Gemma4AssistantDrafter::new(
                target, draft, sess,
            )?))
        } else {
            bail!("expected a specialized drafter model (eagle3, dflash, or gemma4-assistant)")
        }
    }

    /// Open a Vulkan specialized drafter matching `draft.config()`.
    #[cfg(not(target_os = "macos"))]
    pub fn open_vulkan(target: &SeamModel, draft: &SeamModel, max_ctx: usize) -> Result<Self> {
        validate_specialized_draft(target, draft)?;
        if draft.cfg.eagle3 {
            let sess = draft.eagle3_vulkan_session(max_ctx)?;
            Ok(Self::Eagle3(Eagle3Drafter::new(target, draft, sess)?))
        } else if draft.cfg.dflash {
            let sess = draft.dflash_vulkan_session(max_ctx)?;
            Ok(Self::Dflash(DflashDrafter::new(target, draft, sess)?))
        } else if draft.cfg.gemma4_assistant {
            let sess = draft.gemma4_assistant_vulkan_session(max_ctx)?;
            Ok(Self::Gemma4Assistant(Gemma4AssistantDrafter::new(
                target, draft, sess,
            )?))
        } else {
            bail!("expected a specialized drafter model (eagle3, dflash, or gemma4-assistant)")
        }
    }

    /// Open a Metal specialized drafter matching `draft.config()` (macOS only).
    #[cfg(target_os = "macos")]
    pub fn open_metal(target: &SeamModel, draft: &SeamModel, max_ctx: usize) -> Result<Self> {
        validate_specialized_draft(target, draft)?;
        if draft.cfg.eagle3 {
            let sess = draft.eagle3_metal_session(max_ctx)?;
            Ok(Self::Eagle3(Eagle3Drafter::new(target, draft, sess)?))
        } else if draft.cfg.dflash {
            let sess = draft.dflash_metal_session(max_ctx)?;
            Ok(Self::Dflash(DflashDrafter::new(target, draft, sess)?))
        } else if draft.cfg.gemma4_assistant {
            let sess = draft.gemma4_assistant_metal_session(max_ctx)?;
            Ok(Self::Gemma4Assistant(Gemma4AssistantDrafter::new(
                target, draft, sess,
            )?))
        } else {
            bail!("expected a specialized drafter model (eagle3, dflash, or gemma4-assistant)")
        }
    }
}

impl SpecDrafter for SpecializedDrafter {
    fn tap_spec(&self) -> TargetTapSpec {
        match self {
            Self::Eagle3(d) => d.tap_spec(),
            Self::Dflash(d) => d.tap_spec(),
            Self::Gemma4Assistant(d) => d.tap_spec(),
        }
    }

    fn on_prefill(&mut self, prompt: &[u32], taps: &TargetTaps) -> Result<()> {
        match self {
            Self::Eagle3(d) => d.on_prefill(prompt, taps),
            Self::Dflash(d) => d.on_prefill(prompt, taps),
            Self::Gemma4Assistant(d) => d.on_prefill(prompt, taps),
        }
    }

    fn propose(
        &mut self,
        committed: &[u32],
        k: usize,
        sampler: Sampler,
        rng: &mut u64,
        req: Option<&RequestCtx>,
    ) -> Result<DraftProposal> {
        match self {
            Self::Eagle3(d) => d.propose(committed, k, sampler, rng, req),
            Self::Dflash(d) => d.propose(committed, k, sampler, rng, req),
            Self::Gemma4Assistant(d) => d.propose(committed, k, sampler, rng, req),
        }
    }

    fn on_accept(&mut self, proposed: usize, accepted: usize, committed: &[u32]) {
        match self {
            Self::Eagle3(d) => d.on_accept(proposed, accepted, committed),
            Self::Dflash(d) => d.on_accept(proposed, accepted, committed),
            Self::Gemma4Assistant(d) => d.on_accept(proposed, accepted, committed),
        }
    }

    fn on_verify_taps(
        &mut self,
        proposed: usize,
        accepted: usize,
        committed: &[u32],
        taps: &TargetTaps,
    ) -> Result<()> {
        match self {
            Self::Eagle3(d) => d.on_verify_taps(proposed, accepted, committed, taps),
            Self::Dflash(d) => d.on_verify_taps(proposed, accepted, committed, taps),
            Self::Gemma4Assistant(d) => d.on_verify_taps(proposed, accepted, committed, taps),
        }
    }

    fn reset(&mut self) {
        match self {
            Self::Eagle3(d) => d.reset(),
            Self::Dflash(d) => d.reset(),
            Self::Gemma4Assistant(d) => d.reset(),
        }
    }
}
