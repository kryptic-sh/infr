//! The routed-expert (MoE) shape, which layers use it and the interleave step.

use super::dimensions::{
    held_count, largest_tensor_dimension, model_number, positive_model_dimension,
};
use super::ernie::ernie4_5_moe_expert_ff;
use super::glm_dsa::glm_dsa_expert_ff;
use super::granite_hybrid::granite_hybrid_expert_ff;
use super::hy_v3::hy_v3_expert_ff;
use super::hy_v4::hy_v4_expert_ff;
use super::mimo2::mimo2_expert_ff;
use super::nemotron_h::{nemotron_h_expert_ff, nemotron_h_expert_used};
use super::qwen3next::qwen3next_expert_ff;
use super::qwen4exp::qwen4exp_expert_ff;
use super::step35::{step35_expert_ff, step35_moe_gating};
use super::{ArchCtx, Config, SMOLLM3_NO_ROPE_STEP};
use crate::{md_arr, meta_bool, meta_f64, meta_u8, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// Routed-expert (MoE) shape: expert count, top-k, per-expert FFN width, routed-weight scale, and
/// the gating semantics (`gating`/`norm_w`/`weight_before`) that differ between softmax MoE
/// (qwen3moe/qwen35moe/diffusion-gemma) and llama4's sigmoid top-1.
#[derive(Clone, Copy, Debug)]
pub struct MoeConfig {
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub scale: f32,
    /// Router gating function (softmax over experts vs per-expert sigmoid — `infr_core::graph::MoeGating`).
    pub gating: infr_core::graph::MoeGating,
    /// Renormalize the selected top-k weights to sum to 1 (`true` for softmax MoE; `false` for
    /// llama4's un-normalized sigmoid top-1). Threaded into `Op::MoeFfn.norm_w`.
    pub norm_w: bool,
    /// Apply the routing weight to the expert INPUT (llama4 `weight_before_ffn`) vs the output.
    /// Threaded into `Op::MoeFfn.weight_before`.
    pub weight_before: bool,
    /// DeepSeek V3+: number of expert groups for group-limited routing (0 = no grouping).
    pub n_expert_groups: u32,
    /// DeepSeek V3+: number of groups selected per routing decision.
    pub n_expert_groups_used: u32,
}

/// GLM 4.7 Lite's shape, which `llama_model_deepseek2::load_arch_hparams`
/// (`llama.cpp/src/models/deepseek2.cpp`) gives SIGMOID routing when the file has no
/// `expert_gating_func`: either trunk depth, and this vocabulary size.
const GLM47_LITE_N_LAYER: [usize; 2] = [47, 48];

const GLM47_LITE_N_VOCAB: u64 = 154_880;

/// Parse optional `{arch}.expert_gating_func` defaulting `NONE` / absent (`0`) to `Sigmoid`.
fn default_sigmoid_gating(g: &Gguf, key: &str) -> Result<infr_core::graph::MoeGating> {
    let gf = meta_u8(g, key)?.unwrap_or(0);
    Ok(match gf {
        0 | 2 => infr_core::graph::MoeGating::Sigmoid,
        1 => infr_core::graph::MoeGating::Softmax,
        4 => infr_core::graph::MoeGating::SqrtSoftplus,
        other => bail!("{key} = {other} is not supported"),
    })
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// The routed-expert shape ([`MoeConfig`]); `None` on an arch with a dense FFN.
    pub(super) fn moe(
        &self,
        blocks: super::parse::BlockCounts,
        n_ff_layers: &[usize],
        n_ff: usize,
        (n_expert_groups, n_expert_groups_used): (u32, u32),
        expert_gating_func: u8,
        expert_weights_norm: bool,
    ) -> Result<Option<MoeConfig>> {
        let n_layer_all = blocks.total;
        let n_layer = blocks.trunk;
        let Self {
            g,
            arch,
            deepseek,
            deepseek2,
            deepseek32,
            deepseek4,
            deepseek41,
            glm_dsa,
            glm5_next,
            mistral_large4,
            llama4,
            ernie4_5_moe,
            diffusion_gemma,
            gemma4_moe,
            qwen35_moe,
            qwen3next,
            qwen4exp,
            qwen3vl_moe,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            hunyuan_moe,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            mimo2,
            step35,
            nemotron_h,
            granite_hybrid,
            lfm2_moe,
            cohere2_moe,
            bailingmoe2,
            bailingmoe3,
            dots1,
            dots3note,
            minicpm5_moe,
            afmoe,
            mellum,
            nomic_bert_moe,
            llada_moe,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let mimo2_has_moe = mimo2 && meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0);
        let hy_v4_has_moe =
            (hy_v4 || hy_v4_flash) && meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0);
        let nemotron_h_has_moe =
            nemotron_h && meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0);
        let zonos3_has_moe = self.zonos3
            && (meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) < n_layer as u64
                || meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0));
        let granite_hybrid_has_moe =
            granite_hybrid && meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0);
        let deepseek2_ocr_has_moe = self.deepseek2_ocr
            && (meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) < n_layer as u64
                || meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0));
        // diffusion-gemma's MoE shape (128 experts / 8 used, softmax gating, no extra routed-weight
        // scale) is parsed identically to qwen3moe's — only the FFN it feeds differs (dual FFN:
        // dense ∥ MoE, summed, vs qwen3moe's MoE-only), which is a `seam` graph-build detail.
        // qwen35moe's routed bank is parsed the SAME way too (same softmax + top-k-renormalize
        // gating, confirmed against llama.cpp's `qwen35moe.cpp::build_layer_ffn` — hardcoded
        // `LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`/`norm_w=true`, identical to qwen3moe); only its
        // Qwen2-MoE-style SHARED expert (`shexp_ff` below) is genuinely new.
        let moe = if arch == crate::arch::QWEN3_MOE
            || qwen3vl_moe
            || diffusion_gemma
            || qwen35_moe
            || qwen3next
            || qwen4exp
            || gemma4_moe
            || llama4
            || deepseek
            || deepseek2
            || deepseek4
            || ernie4_5_moe
            || gpt_oss
            || minimax_m2
            || minimax_m3
            || hunyuan_moe
            || hy_v3
            || hy_v4_has_moe
            || kimi_linear
            || kimi_k3
            || glm5_next
            || mimo2_has_moe
            || step35
            || nemotron_h_has_moe
            || granite_hybrid_has_moe
            || lfm2_moe
            || cohere2_moe
            || bailingmoe2
            || bailingmoe3
            || dots1
            || (dots3note && meta_u64(g, &mk("expert_count"))?.is_some_and(|n| n > 0))
            || minicpm5_moe
            || afmoe
            || mellum
            || nomic_bert_moe
            || llada_moe
            || deepseek2_ocr_has_moe
            || zonos3_has_moe
        {
            let exp_key = mk("expert_count");
            let n_expert = positive_model_dimension(
                &exp_key,
                meta_u64(g, &exp_key)?.with_context(|| format!("{exp_key} missing"))?,
            )?;
            // The expert banks have a side of this size, and the loader reserves per expert.
            let held = largest_tensor_dimension(g);
            held_count(&exp_key, n_expert, held, "largest tensor dimension")?;
            let used_key = mk("expert_used_count");
            let n_used = if nemotron_h {
                nemotron_h_expert_used(g, &used_key, n_layer_all, n_ff_layers, n_expert)?
            } else {
                let u = positive_model_dimension(
                    &used_key,
                    meta_u64(g, &used_key)?.with_context(|| format!("{used_key} missing"))?,
                )?;
                if u > n_expert {
                    bail!("{used_key} ({u}) exceeds {exp_key} ({n_expert})");
                }
                u
            };
            if n_expert_groups > 0 {
                let grp_key = mk("expert_group_count");
                let grp_used_key = mk("expert_group_used_count");
                if !n_expert.is_multiple_of(n_expert_groups as usize) {
                    bail!(
                        "{exp_key} ({n_expert}) is not divisible by {grp_key} ({n_expert_groups})"
                    );
                }
                if n_expert_groups > 1 {
                    if n_expert_groups_used == 0 || n_expert_groups_used > n_expert_groups {
                        bail!(
                            "{grp_used_key} ({n_expert_groups_used}) must be in \
                             1..={n_expert_groups} when {grp_key} = {n_expert_groups}"
                        );
                    }
                } else if n_expert_groups_used > n_expert_groups {
                    bail!(
                        "{grp_used_key} ({n_expert_groups_used}) exceeds {grp_key} \
                         ({n_expert_groups})"
                    );
                }
            } else if n_expert_groups_used > 0 {
                bail!(
                    "{} ({n_expert_groups_used}) is set without {}",
                    mk("expert_group_used_count"),
                    mk("expert_group_count"),
                );
            }
            let n_ff_exp = if ernie4_5_moe || gpt_oss || minimax_m2 || hunyuan_moe {
                ernie4_5_moe_expert_ff(g, &mk("expert_feed_forward_length"), n_layer)?
            } else if hy_v3 || mellum {
                hy_v3_expert_ff(
                    g,
                    &mk("expert_feed_forward_length"),
                    n_layer_all,
                    n_ff,
                    n_used,
                )?
            } else if hy_v4
                || hy_v4_flash
                || self.deepseek2_ocr
                || lfm2_moe
                || bailingmoe2
                || bailingmoe3
                || dots1
                || dots3note
                || minicpm5_moe
                || afmoe
            {
                hy_v4_expert_ff(g, &mk("expert_feed_forward_length"), n_layer_all)?
            } else if mimo2 {
                mimo2_expert_ff(g, &mk("expert_feed_forward_length"), n_layer_all)?
            } else if step35 {
                step35_expert_ff(g, &mk("expert_feed_forward_length"), n_layer_all)?
            } else if nemotron_h {
                nemotron_h_expert_ff(
                    g,
                    &mk("expert_feed_forward_length"),
                    n_layer_all,
                    n_ff_layers,
                    n_used,
                )?
            } else if granite_hybrid {
                granite_hybrid_expert_ff(n_ff_layers, &mk("feed_forward_length"))?
            } else if cohere2_moe {
                match glm_dsa_expert_ff(g, &mk("expert_feed_forward_length"), n_layer_all)? {
                    0 if n_ff > 0 => n_ff,
                    0 => bail!("{} must be positive", mk("expert_feed_forward_length")),
                    w => w,
                }
            } else if qwen3next || qwen3vl_moe {
                qwen3next_expert_ff(
                    g,
                    &mk("expert_feed_forward_length"),
                    n_layer_all,
                    n_ff / n_used,
                )?
            } else if glm_dsa
                || glm5_next
                || mistral_large4
                || kimi_linear
                || kimi_k3
                || minimax_m3
                || self.zonos3
            {
                glm_dsa_expert_ff(g, &mk("expert_feed_forward_length"), n_layer_all)?
            } else if qwen4exp || deepseek4 {
                qwen4exp_expert_ff(
                    g,
                    &mk("expert_feed_forward_length"),
                    n_layer_all,
                    n_ff / n_used,
                )?
            } else {
                let key = mk("expert_feed_forward_length");
                match g.metadata().get(&key) {
                    Some(infr_core::loader::MetaValue::Arr(arr)) if llada_moe => {
                        crate::check_per_layer_len(&key, arr.len(), n_layer_all)?;
                        let mut first = None;
                        for (i, v) in arr.iter().enumerate() {
                            let w = match v {
                                infr_core::loader::MetaValue::U64(n) => *n,
                                infr_core::loader::MetaValue::I64(n) if *n >= 0 => *n as u64,
                                infr_core::loader::MetaValue::I64(n) => bail!(
                                    "{key}[{i}] is negative ({n}), expected a non-negative integer"
                                ),
                                other => bail!(
                                    "{key}[{i}] is {}, not a non-negative integer",
                                    crate::meta_value_kind(other)
                                ),
                            };
                            let w = model_number(&format!("{key}[{i}]"), w)?;
                            if let Some(prev) = first
                                && w != prev
                            {
                                bail!("{key}: infr runs one expert width across all layers");
                            }
                            first = Some(w);
                        }
                        let w = first.unwrap_or(0);
                        if w > 0 { w } else { n_ff / n_used }
                    }
                    _ => match meta_u64(g, &key)? {
                        Some(v) if v > 0 => model_number(&key, v)?,
                        Some(_) if llada_moe => n_ff / n_used,
                        Some(v) => model_number(&key, v)?,
                        None if nomic_bert_moe => n_ff,
                        None => n_ff / n_used,
                    },
                }
            };
            // llama4 hardcodes SIGMOID gating, NO top-k renormalization, and weight-before-FFN
            // (`models/llama4.cpp::build_arch_graph` → `build_moe_ffn(.., norm_w=false, ..,
            // LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID)` with `weight_before_ffn = arch == LLAMA4`).
            // Its routed-weight scale is `expert_weights_scale` (absent on Scout → unscaled).
            // DeepSeek V1 hardcodes SOFTMAX gating, NO top-k renormalization, weight-after-FFN,
            // and scale from `expert_weights_scale` — matching the reference's
            // `build_deepseek` (`src/models/deepseek.cpp`). Every other MoE arch here is softmax
            // + renormalized top-k, output-weighted, scale 1.0.
            // llama4's and DeepSeek's scale both reach llama.cpp's `build_moe_ffn`, which applies
            // it only when it is neither 0 nor 1, so an absent or zero key means "unscaled".
            // Multiplying by the raw 0 instead silently zeroes every routed expert.
            let routed_weights_scale = || -> Result<f32> {
                Ok(meta_f64(g, &mk("expert_weights_scale"))?
                    .filter(|&s| s != 0.0)
                    .unwrap_or(1.0) as f32)
            };
            let (gating, norm_w, weight_before, scale) = if llama4 {
                (
                    infr_core::graph::MoeGating::Sigmoid,
                    false,
                    true,
                    routed_weights_scale()?,
                )
            } else if deepseek2 || deepseek4 || kimi_linear || kimi_k3 || glm5_next {
                // For the GLM 4.7 Lite test in `config_tests/deepseek.rs`,
                // `deepseek2.cpp::load_arch_hparams` sizes the vocabulary from
                // `{arch}.vocab_size`, else the token list (not the embedding rows `vocab` is
                // read from).
                let glm47_lite =
                    || -> Result<bool> {
                        let n_vocab = match meta_u64(g, &mk("vocab_size"))? {
                            Some(v) => Some(v),
                            None => md_arr(g.metadata(), "tokenizer.ggml.tokens")?
                                .map(|tokens| tokens.len() as u64),
                        };
                        Ok(GLM47_LITE_N_LAYER.contains(&n_layer)
                            && n_vocab == Some(GLM47_LITE_N_VOCAB))
                    };
                let gating = match expert_gating_func {
                    // 0 = the key is absent (or explicitly NONE = 0 on deepseek2 / glm-dsa).
                    // `glm-dsa.cpp` defaults NONE/absent to SIGMOID; `deepseek2.cpp` fills in
                    // sigmoid for GLM 4.7 Lite's shape and softmax otherwise. `deepseek32` and
                    // `deepseek4` require a non-zero key.
                    0 => {
                        if glm_dsa || glm5_next || (deepseek2 && !deepseek32 && glm47_lite()?) {
                            infr_core::graph::MoeGating::Sigmoid
                        } else {
                            infr_core::graph::MoeGating::Softmax
                        }
                    }
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    // 3 is softmax-over-SELECTED-weights, a different function from 1 — there is
                    // no `MoeGating` for it, and falling back to plain softmax would silently
                    // change the routing rather than fail.
                    other => bail!("{arch}.expert_gating_func = {other} is not supported"),
                };
                (
                    gating,
                    if deepseek41 {
                        expert_weights_norm && n_used > 1
                    } else {
                        expert_weights_norm
                    },
                    false, // weight-before-FFN: always false for deepseek2/4/41
                    routed_weights_scale()?,
                )
            } else if deepseek {
                (
                    infr_core::graph::MoeGating::Softmax,
                    false,
                    false,
                    routed_weights_scale()?,
                )
            } else if minimax_m2 {
                // `minimax-m2.cpp` reads `expert_gating_func` (optional in `load_arch_hparams`,
                // defaulting to `NONE` = 0, on which `build_moe_ffn` aborts) and hardcodes
                // `norm_w = true` and `w_scale = hparams.expert_weights_scale` (never read, so 0 =
                // unscaled = 1.0); `weight_before_ffn` is false.
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?
                    .with_context(|| format!("{key} missing (llama.cpp aborts on 0 / absent)"))?;
                let gating = match gf {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported (llama.cpp aborts on it)"),
                };
                (gating, true, false, 1.0)
            } else if minimax_m3 {
                // `minimax-m3.cpp` requires `expert_gating_func` (`build_moe_ffn` aborts on 0),
                // reads optional `expert_weights_norm` (default false) and optional
                // `expert_weights_scale` (0 = unscaled = 1.0), and weights after FFN.
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.with_context(|| format!("{key} missing"))?;
                let gating = match gf {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported (llama.cpp aborts on it)"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if hy_v3 {
                // `hy-v3.cpp` defaults `expert_gating_func` to SIGMOID (2) when NONE (0) or
                // absent, reads optional `expert_weights_norm` (default false) and optional
                // `expert_weights_scale` (0 = unscaled), and weights after FFN.
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.unwrap_or(0);
                let gating = match gf {
                    0 | 2 => infr_core::graph::MoeGating::Sigmoid,
                    1 => infr_core::graph::MoeGating::Softmax,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if hy_v4 || hy_v4_flash {
                // `hy-v4.cpp` reads optional `expert_gating_func` (aborts on `NONE = 0` when MoE
                // layers run), `expert_weights_norm` (default false), and `expert_weights_scale`
                // (0 = unscaled = 1.0).
                let key = mk("expert_gating_func");
                let gating = match expert_gating_func {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    0 => bail!("{key} = 0 (missing or NONE): llama.cpp aborts on MoE layers"),
                    other => bail!("{key} = {other} is not supported"),
                };
                (gating, expert_weights_norm, false, routed_weights_scale()?)
            } else if mimo2 {
                // `mimo2.cpp::build_arch_graph` passes `LLM_FFN_SILU`, `norm_w = true`,
                // `hparams.expert_weights_scale` (unwritten, so 0 = unscaled = 1.0), and
                // `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
                (infr_core::graph::MoeGating::Sigmoid, true, false, 1.0)
            } else if step35 {
                let (gating, norm_w, scale) = step35_moe_gating(g, arch)?;
                (gating, norm_w, false, scale)
            } else if nemotron_h {
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (
                    infr_core::graph::MoeGating::Sigmoid,
                    norm,
                    false,
                    routed_weights_scale()?,
                )
            } else if lfm2_moe {
                let key = mk("expert_gating_func");
                let gating = match expert_gating_func {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    0 => bail!("{key} = 0 (missing or NONE): llama.cpp aborts on MoE layers"),
                    other => bail!("{key} = {other} is not supported"),
                };
                (gating, true, false, 1.0)
            } else if cohere2_moe || afmoe {
                let gating = default_sigmoid_gating(g, &mk("expert_gating_func"))?;
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if minicpm5_moe {
                let gating = default_sigmoid_gating(g, &mk("expert_gating_func"))?;
                let norm_key = mk("expert_weights_norm");
                let norm =
                    meta_bool(g, &norm_key)?.with_context(|| format!("{norm_key} missing"))?;
                let scale_key = mk("expert_weights_scale");
                let scale_raw =
                    meta_f64(g, &scale_key)?.with_context(|| format!("{scale_key} missing"))?;
                let scale = if scale_raw == 0.0 {
                    1.0
                } else {
                    scale_raw as f32
                };
                (gating, norm, false, scale)
            } else if bailingmoe2 || bailingmoe3 || dots3note {
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.with_context(|| format!("{key} missing"))?;
                let gating = match gf {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported (llama.cpp aborts on it)"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if dots1 {
                let dense_lead =
                    meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) as usize;
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.unwrap_or(0);
                let gating = match gf {
                    0 if dense_lead >= n_layer => infr_core::graph::MoeGating::Softmax,
                    0 => bail!("{key} = 0 (missing or NONE): llama.cpp aborts on MoE layers"),
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if mellum {
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.unwrap_or(1);
                let gating = match gf {
                    1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    0 => bail!("{key} = 0 (NONE): llama.cpp aborts on MoE layers"),
                    other => bail!("{key} = {other} is not supported"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(true);
                (gating, norm, false, 1.0)
            } else if nomic_bert_moe {
                (infr_core::graph::MoeGating::Softmax, false, false, 1.0)
            } else if self.deepseek2_ocr {
                // `deepseek2ocr.cpp`: optional `expert_gating_func` (`NONE`/absent -> Softmax),
                // optional `expert_weights_norm` (default false), optional `expert_weights_scale`
                // (0 = unscaled = 1.0).
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.unwrap_or(0);
                let gating = match gf {
                    0 | 1 => infr_core::graph::MoeGating::Softmax,
                    2 => infr_core::graph::MoeGating::Sigmoid,
                    4 => infr_core::graph::MoeGating::SqrtSoftplus,
                    other => bail!("{key} = {other} is not supported"),
                };
                let norm = meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false);
                (gating, norm, false, routed_weights_scale()?)
            } else if llada_moe {
                // `llada-moe.cpp` passes `hparams.expert_weights_scale` to `build_moe_ffn` with
                // `norm_w = false`, but `load_arch_hparams` never reads `expert_weights_scale`, so
                // it stays at `0.0` (unscaled = `1.0`).
                (infr_core::graph::MoeGating::Softmax, false, false, 1.0)
            } else if self.zonos3 {
                // `zonos3.cpp`: picks top-k of `logits + bias`, then takes softmax over the
                // picked logits (`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`), `norm_w = false`,
                // unscaled.
                (
                    infr_core::graph::MoeGating::SoftmaxWeight,
                    false,
                    false,
                    1.0,
                )
            } else {
                // qwen3moe, qwen35moe, gemma4 MoE, diffusion-gemma, gpt-oss (whose builder asks
                // for a softmax over the selected biased logits, the same weights as a full-row
                // softmax renormalized over the selection) and ernie4_5-moe (whose builder
                // passes `hparams.expert_weights_scale`, a key its loader never reads, so it stays
                // at 0 = unscaled).
                (infr_core::graph::MoeGating::Softmax, true, false, 1.0)
            };
            Some(MoeConfig {
                n_expert,
                n_used,
                n_ff_exp,
                scale,
                gating,
                norm_w,
                weight_before,
                n_expert_groups,
                n_expert_groups_used,
            })
        } else {
            None
        };
        Ok(moe)
    }

    /// `(moe_interleave_step, no_rope_step, kq_l2norm)`: llama4's iRoPE and interleave keys,
    /// smollm3's NoPE step and ernie4_5-moe's interleave step.
    pub(super) fn interleave_step(&self, moe: Option<MoeConfig>) -> Result<(usize, usize, bool)> {
        let Self {
            g,
            llama4,
            smollm3,
            ernie4_5_moe,
            afmoe,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // llama4 iRoPE + MoE interleave. `interleave_moe_layer_step` defaults to 1 (every layer MoE,
        // as on Scout). The NoPE step: the reference forces the chunked-attention branch whenever
        // `attention.sliding_window` is absent or nonzero, in which case `n_no_rope_layer_step`
        // stays its default 4; only an explicit `sliding_window == 0` disables NoPE (all-rope). The
        // chunk size and the NoPE attention temperature are hardcoded on that branch too; infr
        // implements neither, so the context is capped where they start to matter — see
        // `Config::faithful_ctx_limit`.
        let (moe_interleave_step, no_rope_step, kq_l2norm) = if llama4 {
            let key = mk("interleave_moe_layer_step");
            let step = model_number(&key, meta_u64(g, &key)?.unwrap_or(1))?;
            let no_rope = match meta_u64(g, &mk("attention.sliding_window"))? {
                Some(0) => 0, // all-rope (swa_type NONE)
                _ => 4,       // chunked branch → default no_rope_layer_step
            };
            // `use_kq_norm = type != LLM_TYPE_17B_128E` (i.e. n_expert != 128).
            let l2 = moe.is_none_or(|m| m.n_expert != 128);
            (step, no_rope, l2)
        } else if smollm3 || afmoe {
            (0, SMOLLM3_NO_ROPE_STEP, false)
        } else if ernie4_5_moe {
            // Required, and asserted positive by the graph builder (`ernie4-5-moe.cpp`).
            let key = mk("interleave_moe_layer_step");
            let step = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
            let step = model_number(&key, step)?;
            if step == 0 {
                bail!("{key} must be positive");
            }
            (step, 0, false)
        } else {
            (0, 0, false)
        };
        Ok((moe_interleave_step, no_rope_step, kq_l2norm))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// Whether the per-layer FFN is the dual GeGLU ∥ MoE block (`FfnW::DiffusionMoe`): both
    /// diffusion-gemma and the autoregressive gemma4 MoE (26B-A4B) share that FFN wiring. Gate
    /// FFN structure on this, NOT `diffusion_gemma` (which additionally implies canvas/denoise).
    pub fn dual_moe(&self) -> bool {
        self.diffusion_gemma || self.gemma4_moe
    }

    /// Whether routed layer `il` carries its gate and up experts as one fused
    /// `ffn_gate_up_exps` bank (see `Config::fused_exps_layers`). `false` for the dual-FFN archs,
    /// whose fused bank is [`Config::dual_moe`]'s.
    pub fn is_fused_exps_layer(&self, il: usize) -> bool {
        self.fused_exps_layers.contains(&il)
    }

    /// Whether every expert gate/up GEMM is one of twice `n_ff_exp`: the dual-FFN archs, and a
    /// model whose every routed layer ships the fused bank.
    pub fn gate_up_experts_fused(&self) -> bool {
        self.dual_moe()
            || (0..self.n_layer)
                .filter(|&l| self.is_moe_layer(l))
                .all(|l| self.is_fused_exps_layer(l))
    }

    /// Whether layer `il` uses the routed-expert (MoE) FFN: past the `n_layer_dense_lead` leading
    /// dense layers AND on the `moe_interleave_step` (when one is set), as `ernie4-5-moe.cpp`
    /// tests both. Each other arch sets at most one of the two: DeepSeek V1/V2/V3.2 a dense lead,
    /// llama4 a step, and every other MoE arch (V4 included) neither, which makes every layer MoE.
    /// `false` for dense models (`self.moe` is `None`).
    pub fn is_moe_layer(&self, il: usize) -> bool {
        if self.nemotron_h {
            return self.moe.is_some() && self.is_nemotron_ffn_layer(il);
        }
        if self.mimo2 {
            return self.moe.is_some()
                && il < self.n_layer
                && !self.mimo2_dense_layers.get(il).copied().unwrap_or(false);
        }
        if self.step35 {
            return self.moe.is_some() && self.moe_layers.get(il).copied().unwrap_or(false);
        }
        if self.nomic_bert_moe {
            return self.moe.is_some()
                && il < self.n_layer
                && self.moe_every_n_layers > 0
                && il % self.moe_every_n_layers == 1;
        }
        self.moe.is_some()
            && il >= self.n_layer_dense_lead
            && (self.moe_interleave_step == 0 || (il + 1).is_multiple_of(self.moe_interleave_step))
    }
}
