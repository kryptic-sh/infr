//! What a call settles from the model, the request and the backend before it emits anything:
//! the model's dimensions, how the decode inputs reach the device, the reply budget and the
//! sampling path.
use super::{check_decode_feed, validate_token_ids};
use crate::{Config, EngineConfig};
use anyhow::{Result as AResult, anyhow};
use infr_core::WeightSource;
use infr_core::backend::Capabilities;
use infr_core::graph::Activation;
use infr_gguf::Gguf;

/// The sizes the call reads off the model.
pub(super) struct ModelDims {
    pub(super) ne: usize,
    pub(super) nh: usize,
    pub(super) max_kvrow: usize,
    pub(super) max_qrow: usize,
    pub(super) mla_key_len: usize,
    pub(super) mla_qrow: usize,
    pub(super) nff: usize,
    pub(super) gemma4: bool,
    pub(super) act: Activation,
    pub(super) e2b: bool,
    pub(super) npl: usize,
}

pub(super) fn model_dims(c: &Config) -> ModelDims {
    let (ne, nh) = (c.n_embd, c.n_head);
    // gemma4 / step35: per-layer SWA/full dims differ; size shared scratch + KV by the max over
    // layers.
    let max_hd = c.max_head_dim();
    let max_kvrow = c.max_n_kv() * max_hd;
    let max_qrow = c.max_n_head() * max_hd;
    // DeepSeek2 / Hy4 MLA: `hy_v4_flash` widens SWA head count (`n_head_swa`) over the same MLA
    // geometry, so size query scratch for `max_n_head()`.
    let mla_key_len = if c.has_mla() {
        c.max_kv_lora_rank() + c.qk_rope_dim
    } else {
        0
    };
    let mla_qhead = if c.has_mla() {
        let has_nope = (0..c.n_layer).any(|l| c.is_nope_layer(l));
        if has_nope {
            c.key_length + c.qk_rope_dim
        } else {
            c.max_head_k_mla() + c.qk_rope_dim
        }
    } else {
        0
    };
    let mla_qrow = c.max_n_head() * mla_qhead;
    let nff = c.n_ff; // max FFN width
    let gemma4 = c.gemma4;
    let act = c
        .ffn_act
        .expect("`Config::from_gguf` sets the FFN activation");
    // gemma4 E2B (gemma3n): per-layer token embeddings (`has_per_layer_tok_embd()`);
    // `gemma-embedding2` has `n_embd_per_layer > 0` via projection alone (no token table).
    let e2b = c.has_per_layer_tok_embd();
    let npl = c.n_embd_per_layer;
    ModelDims {
        ne,
        nh,
        max_kvrow,
        max_qrow,
        mla_key_len,
        mla_qrow,
        nff,
        gemma4,
        act,
        e2b,
        npl,
    }
}

/// How the token ids and the per-layer embeddings reach the device.
pub(super) struct HostFeed {
    pub(super) untied_lm: bool,
    pub(super) gpu_embed: bool,
    pub(super) hash_ids: bool,
    pub(super) gpu_ple: bool,
}

/// Whether the runner uploads `token_embd.weight` and runs `Op::EmbedGather` on it.
pub(in crate::seam) fn gpu_embed_active_tensors(
    c: &Config,
    ec: &EngineConfig,
    tensors: &[infr_core::TensorInfo],
    embed_gather: bool,
) -> bool {
    embed_gather
        && c.n_embd.is_multiple_of(32)
        && tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .is_some_and(|t| infr_core::tensor::embed_gather_supported(t.dtype))
        && ec.spec.gpu_embed
}

/// Whether the runner uploads `token_embd.weight` and runs `Op::EmbedGather` on it.
pub(in crate::seam) fn gpu_embed_active(
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    embed_gather: bool,
) -> bool {
    gpu_embed_active_tensors(c, ec, g.tensors(), embed_gather)
}

/// Whether the runner uploads `per_layer_token_embd.weight` to VRAM and gathers rows on-device
/// when VRAM permits. Only Gemma 3n / Gemma 4 E2B (`Config::has_per_layer_tok_embd`) uses an
/// on-device PLE table; `qwen4exp` (`qwen4_ple`) and `deepseek41` / `hy_v4_flash` (`dsv41_engram`)
/// always gather lazily from host memory, and E2B stays on the host whenever on-device embed
/// gather is off, the per-layer width is not 32-aligned, or its dtype has no `EmbedGather` kernel.
pub(in crate::seam) fn gpu_ple_active_tensors(
    c: &Config,
    ec: &EngineConfig,
    tensors: &[infr_core::TensorInfo],
    embed_gather: bool,
) -> bool {
    gpu_embed_active_tensors(c, ec, tensors, embed_gather)
        && c.has_per_layer_tok_embd()
        && (c.n_layer * c.n_embd_per_layer).is_multiple_of(32)
        && tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .is_some_and(|t| infr_core::tensor::embed_gather_supported(t.dtype))
}

/// [`gpu_ple_active_tensors`] over `g`'s tensor directory.
pub(in crate::seam) fn gpu_ple_active(
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    embed_gather: bool,
) -> bool {
    gpu_ple_active_tensors(c, ec, g.tensors(), embed_gather)
}

pub(super) fn host_feed(
    c: &Config,
    ec: &EngineConfig,
    g: &Gguf,
    caps: &Capabilities,
    _e2b: bool,
    _npl: usize,
) -> HostFeed {
    // GPU embed gather (Op::EmbedGather): the host feeds token IDS (4 bytes each) and
    // the device gathers+dequantizes the embedding rows from the resident quantized table —
    // decode and prefill upload no f32 embedding rows (which for a 512-token chunk would be
    // 4*n_embd*512 bytes, ~8 MB, against 2 KB of ids). Tied-lm_head models reuse the
    // already-uploaded lm_head buffer (same tensor); untied models upload token_embd once more
    // (extra VRAM = its on-disk size). INFR_GPU_EMBED=0 forces the host path (A/B).
    let untied_lm = g.tensors().iter().any(|t| t.name == "output.weight");
    let gpu_embed = gpu_embed_active(c, ec, g, caps.embed_gather);
    // DeepSeek V4 hash-routed MoE: `build_graph` declares the token-id Input for its
    // `Op::GatherI32` selection gathers even when `gpu_embed` is false, so the decode loop uploads
    // the id and the binder binds it under this flag too. Mirrors `declare_inputs`'s
    // `hash_gather`, over the whole model where that one is per span.
    let hash_ids = c.deepseek4 && (0..c.n_layer).any(|l| c.is_hash_moe_layer(l));
    // gemma4-E2B: gather the per-layer TOKEN embedding rows on-device too (the same
    // Op::EmbedGather, table = per_layer_token_embd, scale = sqrt(npl)) — the last host-side
    // per-token gather. Costs the quantized table's on-disk size in VRAM (uploaded once);
    // unlocks the chained decode for E2B (its host ipl gather was the stale-rows blocker).
    // Falls back to host-gathering (`!host_ple_pinned()`) when placement/fit determined the table
    // does not fit VRAM alongside the session.
    let gpu_ple = gpu_ple_active(c, ec, g, caps.embed_gather) && !crate::seam::host_ple_pinned();
    HostFeed {
        untied_lm,
        gpu_embed,
        hash_ids,
        gpu_ple,
    }
}

/// The reply budget this call runs with, and the refusal of a request it cannot serve: a prompt
/// and reply past the context, or, outside a denoise, a bad prompt.
pub(super) fn reply_room(
    c: &Config,
    prompt: &[u32],
    max_new: usize,
    max_ctx: usize,
    cold_reclamped: bool,
    denoise: bool,
) -> AResult<usize> {
    // When cold init shrank the window below what the caller asked for — either against the live
    // free memory reported once the weights were resident (`reclamp_ctx_to_live_room`) or to the
    // model's faithful-context cap — trim the reply budget to the room actually allocated, just as
    // a session's `reply_budget` trims it on warm turns. A prompt that does not fit even with
    // `max_new == 0` still overflows below.
    let max_new = if cold_reclamped || c.faithful_ctx_limit() == Some(max_ctx) {
        crate::seam::model::reply_budget(max_new, max_ctx, prompt.len())
    } else {
        max_new
    };
    // Compared with the room left, so that no `max_new` overflows a sum. A forward that replies
    // nothing (a non-causal single pass, an encoder's embedding) needs only
    // `prompt.len() <= max_ctx`.
    let overflow = if (c.non_causal || c.is_embedding_only()) && max_new == 0 {
        prompt.len() > max_ctx
    } else {
        max_new >= max_ctx.saturating_sub(prompt.len())
    };
    if overflow {
        return Err(crate::ContextOverflow {
            prompt: prompt.len(),
            r#gen: max_new,
            max_ctx,
        }
        .into());
    }
    // Ordinary (non-denoise) generation needs a non-empty prompt (the session start's
    // `.min(prompt.len()-1)` prefix-diff would underflow on empty, and there'd be nothing to
    // sample the first token from), and every prompt id indexes the embedding table directly —
    // range-check both once here so an out-of-vocab id is a clean error, not an OOB slice panic.
    // Denoise carries no prompt (it validates its canvas separately).
    if !denoise {
        if prompt.is_empty() {
            return Err(anyhow!("empty prompt: nothing to generate from"));
        }
        validate_token_ids(prompt, c.vocab)?;
    }
    Ok(max_new)
}

/// Parameters for on-device [`infr_core::graph::Op::Penalties`] when repetition, presence, or
/// frequency penalties run on the device.
#[derive(Clone, Copy, Debug)]
pub(super) struct DevicePenalties {
    pub(super) prompt_len: u32,
    pub(super) seed_len: u32,
    pub(super) last_n: u32,
    pub(super) repeat: f32,
    pub(super) presence: f32,
    pub(super) frequency: f32,
    pub(super) hist_cap: usize,
}

/// How the call picks its tokens.
pub(super) struct Sampling<'a> {
    pub(super) sampler: crate::sampling::Sampler,
    pub(super) rng: u64,
    pub(super) logprobs: Option<usize>,
    pub(super) penalties: Option<crate::sampling::Penalties>,
    pub(super) gpu_penalties: Option<DevicePenalties>,
    pub(super) decode_feed: Option<&'a [u32]>,
    pub(super) gpu_argmax: bool,
    pub(super) gpu_sample: bool,
}

pub(super) fn settle_sampling<'a>(
    c: &Config,
    ec: &EngineConfig,
    caps: &Capabilities,
    req: Option<&'a crate::sampling::RequestCtx>,
    prompt: &[u32],
    max_new: usize,
    constrained: bool,
) -> AResult<Sampling<'a>> {
    // Sampling: greedy unless INFR_TEMP is set (the CLI sets chat defaults for run/serve; the
    // golden/parity tests pin INFR_TEMP=0 or leave it unset). Defined BEFORE `build_graph` — the
    // GPU-sampling ops bake the sampler config into the graph.
    let sampler = crate::sampling::Sampler::resolve(req, &ec.sampling);
    let rng = crate::sampling::resolve_seed(req, &ec.sampling);
    // OpenAI `logprobs`: the row must stay on the host after sampling, so both GPU sampling
    // shortcuts below are off for this request.
    let logprobs = req.and_then(|r| r.sampling().logprobs);
    // Repetition, presence, and frequency penalties run on the device (`Op::Penalties`) when the
    // backend supports them and the request needs no host-only logit modification (`logit_bias`,
    // grammar constraint, `logprobs`). Otherwise they stay on the host (`Penalties::apply`), which
    // forces the host sampling path below.
    let resolved_penalties = match req {
        Some(r) => r.sampling().resolve_penalties(&ec.sampling),
        None => crate::sampling::EffectivePenalties::from_cfg(&ec.sampling),
    };
    let has_logit_bias = req.is_some_and(|r| !r.sampling().logit_bias.is_empty());
    let penalties_active = resolved_penalties.is_active();
    let host_penalize = has_logit_bias || (penalties_active && !caps.gpu_penalties);
    // `infr bench`'s llama-bench workload: the ids each decode step feeds, in place of the
    // sampled ones (`RequestCtx::with_decode_feed`). A grammar forces the tokens it emits, which a
    // feed would override, so the two are never combined.
    let decode_feed = req.and_then(crate::sampling::RequestCtx::decode_feed);
    if let Some(feed) = decode_feed {
        check_decode_feed(feed, constrained, max_new, c.vocab)?;
    }
    // GPU-resident greedy sampling (`Op::Argmax` appended to the decode graph): only the 4-byte
    // token id is read back per step — the [vocab] logits stay in VRAM (downloaded only for the
    // one-time `logits_out` hook). Grammar-constrained decodes need host logits every step
    // (`mskr` grammar masking). INFR_GPU_ARGMAX=0 forces the host path (A/B).
    let gpu_argmax = (sampler.temp <= 0.0 || sampler.top_k == 1)
        && !constrained
        && !host_penalize
        && logprobs.is_none()
        && ec.spec.gpu_argmax;
    // GPU-resident stochastic sampling (`Op::Sample`): temperature + top-k + top-p + min-p ON the
    // device, inverse-CDF'd with a host-drawn uniform uploaded as 4 bytes/token — the host
    // consumes the SAME xorshift stream as the host sampler (`next_uniform`), so the two paths are
    // distribution-identical. Bounded top-k (`2..=SAMPLE_KMAX`) runs directly; full-vocabulary
    // `top_k == 0` with `top_p < 1.0` or `min_p > 0.0` also runs on the device when
    // `caps.gpu_sample_full_vocab` is set (falling back to host sampling only if the kept support
    // overflows `SAMPLE_KMAX`). `top_k == 0` with `top_p >= 1.0` and `min_p <= 0.0`, `logit_bias`,
    // logprobs, and grammar-constrained decodes keep the host path. `gpu_argmax` needs no `min_p`
    // guard: min-p always keeps the top token. INFR_GPU_SAMPLE=0 = A/B.
    let gpu_sample_k_ok = (2..=infr_core::backend::SAMPLE_KMAX).contains(&sampler.top_k)
        || (sampler.top_k == 0
            && (sampler.top_p < 1.0 || sampler.min_p > 0.0)
            && caps.gpu_sample_full_vocab);
    let gpu_sample = !gpu_argmax
        && sampler.temp > 0.0
        && gpu_sample_k_ok
        && !constrained
        && !host_penalize
        && logprobs.is_none()
        && caps.gpu_sample
        && ec.spec.gpu_sample;
    let gpu_penalties = (penalties_active
        && !has_logit_bias
        && !constrained
        && logprobs.is_none()
        && (gpu_argmax || gpu_sample)
        && caps.gpu_penalties)
        .then(|| {
            let seed_len = if resolved_penalties.repeat_active() {
                prompt.len().min(resolved_penalties.last_n)
            } else {
                0
            };
            DevicePenalties {
                prompt_len: prompt.len() as u32,
                seed_len: seed_len as u32,
                last_n: resolved_penalties.last_n as u32,
                repeat: resolved_penalties.repeat,
                presence: resolved_penalties.presence,
                frequency: resolved_penalties.frequency,
                hist_cap: (seed_len + max_new).max(1),
            }
        });
    // Keep host `Penalties` only when penalties/logit_bias are not handled on the device.
    let mut penalties = if gpu_penalties.is_some() {
        None
    } else {
        crate::sampling::Penalties::resolve(req, &ec.sampling)
    };
    if let Some(p) = penalties.as_mut() {
        // Seed `repeat_penalty` from the FULL prompt slice (including any cached prefix `start`
        // skipped), matching llama.cpp; OpenAI presence/frequency counts stay empty until decode.
        p.seed_prompt(prompt);
    }
    Ok(Sampling {
        sampler,
        rng,
        logprobs,
        penalties,
        gpu_penalties,
        decode_feed,
        gpu_argmax,
        gpu_sample,
    })
}
