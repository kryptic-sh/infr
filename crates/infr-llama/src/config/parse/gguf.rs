//! [`Config::from_gguf_file`]: parsing a [`Config`] from GGUF metadata and tensor headers.

use super::super::apertus::{XieluParams, apertus_checks, parse_xielu_params};
use super::super::bailingmoe2::bailingmoe2_dots1_checks;
use super::super::bailingmoe3::bailingmoe3_checks;
use super::super::cohere2::{
    cohere2_checks, cohere2_logit_scale, cohere2_swa_and_rope, parse_swa_pattern,
    parse_swa_pattern_with_default,
};
use super::super::dflash::{
    dflash_activation, dflash_checks, dflash_rope_sections, parse_dflash_target_layers,
    refuse_unsupported_dflash_variants,
};
use super::super::dimensions::{
    check_size_products, held_count, largest_tensor_dimension, model_number,
    positive_model_dimension,
};
use super::super::dots3note::{
    dots3note_checks, dots3note_indexer_types, dots3note_mla_swa_keys, dots3note_swa_pattern,
};
use super::super::dream_llada::dream_llada_checks;
use super::super::eagle3::{eagle3_checks, parse_eagle3_target_layers, read_d2t_vocab};
use super::super::ernie::ernie4_5_moe_tensors;
use super::super::falcon_h1::falcon_h1_checks;
use super::super::gemma::gemma3_linear_factor;
use super::super::gemma_embed::gemma_embed_checks;
use super::super::gemma3n::{
    GEMMA3N_FINAL_SOFTCAP, GEMMA3N_LAUREL_RANK, GEMMA3N_N_ALTUP, GEMMA3N_N_EMBD_ALTUP,
    GEMMA3N_N_LAYER_KV_FROM_START, GEMMA3N_N_LAYER_SPARSITY, GEMMA3N_SPARSITY_STD_MUL,
    gemma3n_checks,
};
use super::super::gemma4_assistant::gemma4_assistant_checks;
use super::super::glm_dsa::{
    glm_dsa_checks, glm_dsa_indexer_types, parse_indexer_types, parse_per_layer_bools,
};
use super::super::glm5_next::{
    glm5_next_checks, glm5_next_hc_keys, glm5_next_kda_gate_lower_bound, glm5_next_kpool_keys,
};
use super::super::gpt_oss::{
    check_gpt_oss_expert_groups, check_gpt_oss_yarn_bases, gpt_oss_tensors,
};
use super::super::granite_hybrid::{granite_hybrid_checks, granite_hybrid_head_count};
use super::super::hunyuan::{hunyuan_checks, hunyuan_dense_alpha_rope_theta};
use super::super::hy_v3::{hy_v3_checks, hy_v3_dense_lead};
use super::super::hy_v4::{hy_v4_checks, hy_v4_hc_keys};
use super::super::hy_v4_flash::{
    check_hy_v4_flash_mla_swa, hy_v4_flash_checks, hy_v4_flash_engram, hy_v4_flash_indexer_keys,
    hy_v4_flash_rope_sections,
};
use super::super::jina_bert::jina_bert_checks;
use super::super::kimi_k3::kimi_k3_checks;
use super::super::kimi_linear::{kimi_linear_checks, kimi_linear_kda_layers};
use super::super::kokoro::kokoro_checks;
use super::super::lfm2::lfm2_checks;
use super::super::lfm3::lfm3_sandwich_norm;
use super::super::mellum::mellum_checks;
use super::super::mimo2::{
    check_mimo2_moe_keys, mimo2_checks, mimo2_dense_layers, mimo2_swa_pattern,
};
use super::super::minicpm5_afmoe::minicpm5_afmoe_checks;
use super::super::minimax_m2::{check_minimax_m2_expert_groups, minimax_m2_checks};
use super::super::minimax_m3::{
    minimax_m3_checks, minimax_m3_indexer_keys, minimax_m3_indexer_types,
};
use super::super::mistral_large4::{
    mistral_large4_checks, mistral_large4_kv_source_map, mistral_large4_rope_pattern,
};
use super::super::mistral3::check_mistral3;
use super::super::modern_bert::{modern_bert_activation, modern_bert_checks};
use super::super::moshi_pockettts::moshi_pockettts_checks;
use super::super::nemotron_h::{nemotron_h_checks, nemotron_h_layout};
use super::super::nomic_bert::nomic_bert_checks;
use super::super::plamo2::plamo2_checks;
use super::super::qwen3next::qwen3next_checks;
use super::super::qwen3vl::qwen3vl_checks;
use super::super::qwen4exp::qwen4exp_checks;
use super::super::qwen35::{check_recurrent_layers, qwen35_rope_sections};
use super::super::refusals::{
    RopeReads, attn_output_biases, qkv_projection_biases, refuse_unapplied_rope,
    refuse_unapplied_weight_scales,
};
use super::super::rope::RopeScaling;
use super::super::seed_oss::seed_oss_checks;
use super::super::step35::{
    step35_checks, step35_head_counts, step35_kv_heads, step35_moe_layers, step35_swa_pattern,
};
use super::super::vlm_ocr::{parse_mrope_sections, vlm_ocr_checks};
use super::super::zonos3::{zonos3_checks, zonos3_recurrent_layers};
use super::super::{Config, LLAMA4_ATTN_CHUNK, NemotronLayerRole, PoolingType};
use super::{
    ArchCtx, BlockCounts, arch_qk_norm, declared_context_length, fused_exps_layers,
    token_embd_vocab,
};
use crate::yarn::Yarn;
use crate::{md_arr, meta_bool, meta_f64, meta_u32, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// Parse the model config purely from GGUF metadata + tensor shapes — no GPU/Vulkan, no weight
    /// upload. The single source of truth for both the GPU loader (`Llama::load_opt`) and the
    /// CPU-only loader (`SeamModel::load`). `eos_ids` holds only the GGUF `eos` here; chat-end
    /// markers (`<|im_end|>` …) are appended once a tokenizer exists (see `add_chat_eos`).
    ///
    /// What stays here are the reads in their order, which decides the first error a bad file
    /// reports, each a few lines, and the `Config` literal, which takes every result.
    pub(super) fn from_gguf_file(g: &Gguf) -> Result<Self> {
        let arch = g
            .metadata()
            .str("general.architecture")
            .unwrap_or("")
            .to_string();
        let qk_norm = arch_qk_norm(&arch)?;
        let ffn_act = crate::arch::ffn_activation(&arch)
            .with_context(|| format!("no FFN activation is stated for architecture={arch:?}"))?;
        // Qwen2/2.5 keep the HF rotate-half q/k row order (see the `permute_qk_neox` field doc).
        // Their q/k/v projection biases are found by `qkv_projection_biases` below, as every
        // arch's are.
        // bitnet, like qwen2, uses NEOX rope (llama.cpp maps LLM_ARCH_BITNET to LLAMA_ROPE_TYPE_NEOX)
        // and its GGUF keeps attn_q/attn_k in HF rotate-half order — permute the rows at load so the
        // no-qknorm interleaved `Op::Rope` reproduces NEOX (see the `permute_qk_neox` field doc).
        // gpt-oss, minimax-m2, seed_oss, hunyuan-dense, and hunyuan-moe are NEOX too
        // (`llama-model.cpp` maps all of them to LLAMA_ROPE_TYPE_NEOX).
        let permute_qk_neox = arch == crate::arch::QWEN2
            || arch == crate::arch::QWEN2VL
            || arch == crate::arch::PADDLEOCR
            || arch == crate::arch::DEEPSEEK2_OCR
            || arch == crate::arch::GPT_OSS
            || arch == crate::arch::MINIMAX_M2
            || arch == crate::arch::SEED_OSS
            || arch == crate::arch::HUNYUAN_DENSE
            || arch == crate::arch::HUNYUAN_MOE
            || arch == crate::arch::HUNYUAN_VL
            || arch == crate::arch::MIMO2
            || arch == crate::arch::FALCON_H1
            || arch == crate::arch::PLAMO2
            || arch == crate::arch::MINICPM5_MOE
            || arch == crate::arch::DREAM
            || crate::arch::is_bitnet(&arch);
        // bitnet (BitNet b1.58) SubLN: two extra RMSNorms per layer — `attn_sub_norm` on the
        // concatenated-heads attention output BEFORE the o-projection, and `ffn_sub_norm` on the
        // FFN intermediate BEFORE `ffn_down`. Gates both the extra weight loads and the graph ops.
        let sub_norm = crate::arch::is_bitnet(&arch);
        let cx = ArchCtx::new(g, &arch)?;
        let ArchCtx {
            deepseek,
            deepseek32,
            deepseek2,
            deepseek4,
            deepseek41,
            glm_dsa,
            glm5_next,
            mistral_large4,
            llama4,
            ernie4_5_moe,
            diffusion_gemma,
            gemma3n,
            gemma4,
            gemma,
            gemma4_moe,
            qwen35_moe,
            qwen35,
            qwen3next,
            qwen4exp,
            qwen3vl,
            qwen3tts,
            lfm2,
            lfm2_moe,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
            hunyuan_vl,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            kimi_k31,
            mimo2,
            step35,
            nemotron_h,
            falcon_h1,
            granite_hybrid,
            plamo2,
            cohere2,
            cohere2_moe,
            bailingmoe2,
            bailingmoe3,
            dots1,
            dots3note,
            minicpm5_moe,
            afmoe,
            mellum,
            apertus,
            nomic_bert,
            nomic_bert_moe,
            gemma_embedding,
            gemma_embedding2,
            llama_embed,
            modern_bert,
            jina_bert_v2,
            jina_bert_v3,
            dream,
            llada,
            llada_moe,
            eagle3,
            dflash,
            gemma4_assistant,
            qwen2vl,
            paddleocr,
            deepseek2_ocr,
            moshi,
            pockettts,
            zonos3,
            kokoro,
            ..
        } = cx;
        if dflash {
            refuse_unsupported_dflash_variants(g, &arch)?;
        }
        let mk = |k: &str| format!("{arch}.{k}");
        let (q_lora_rank, kv_lora_rank, key_length_mla, value_length_mla, qk_rope_dim) =
            cx.mla_keys()?;
        if hy_v4_flash {
            check_hy_v4_flash_mla_swa(g, &arch, key_length_mla, value_length_mla)?;
        }
        let (expert_gating_func, expert_weights_norm, rope_yarn_log_mul) = cx.moe_gating_keys()?;
        // The model's trained context length (its default max context). Default 8192 if absent.
        let n_ctx_train = declared_context_length(g, &arch)?;
        let yarn_file = Yarn::declared(g, &arch, n_ctx_train)?;
        // A generic-path file's log multiplier (`mistral3`'s); the MoE keys above read none
        // there.
        let rope_yarn_log_mul = yarn_file.map_or(rope_yarn_log_mul, |y| y.log_mul);
        let RopeScaling {
            yarn: rope_scaling_yarn,
            factor: rope_scaling_factor,
            orig_ctx: rope_scaling_orig_ctx,
            attn_factor: rope_attn_factor,
            beta_fast: rope_yarn_beta_fast,
            beta_slow: rope_yarn_beta_slow,
            ext_factor: rope_yarn_ext_factor,
            yarn_attn_factor: rope_yarn_attn_factor,
        } = cx.rope_scaling(n_ctx_train, yarn_file)?;
        let rope_linear_factor = gemma3_linear_factor(g, &arch)?;
        cx.check_mla_rope(
            rope_scaling_yarn,
            rope_yarn_ext_factor,
            rope_yarn_attn_factor,
            rope_scaling_factor,
            rope_yarn_log_mul,
            rope_attn_factor,
        )?;
        let (head_k_mla, v_head_dim) =
            cx.mla_head_dims(key_length_mla, value_length_mla, qk_rope_dim)?;
        let (kv_lora_rank_swa, head_k_mla_swa, v_head_dim_swa) = if dots3note {
            dots3note_mla_swa_keys(g, &arch, qk_rope_dim)?
        } else {
            (0, 0, 0)
        };
        let (n_expert_groups, n_expert_groups_used) = cx.expert_groups()?;
        let (
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_block_size,
            indexer_local_blocks,
        ) = if minimax_m3 {
            minimax_m3_indexer_keys(g, &arch)?
        } else {
            let (nh, hs, tk) = cx.indexer_keys()?;
            (nh, hs, tk, 0, 0)
        };
        // The indexer's `k_norm` is a real (mean-centred) LayerNorm: `deepseek32.cpp` hardcodes
        // `f_norm_eps = 1e-6`, `deepseek41` reads optional `attention.layer_norm_epsilon`,
        // `mistral-large4.cpp` requires `attention.layer_norm_epsilon`, `glm-dsa.cpp` leaves
        // `f_norm_eps = 0.0`, and `hy-v4.cpp` updates it below to `f_norm_rms_eps` (`rms_eps`).
        let norm_eps = if deepseek32 || dots3note {
            1e-6
        } else if mistral_large4 {
            cx.req_f32("attention.layer_norm_epsilon")?
        } else if deepseek41 || glm5_next {
            meta_f64(g, &mk("attention.layer_norm_epsilon"))?.map_or(0.0, |v| v as f32)
        } else if kimi_k31 {
            meta_f64(g, &mk("attention.layer_norm_epsilon"))?.map_or(1e-5, |v| v as f32)
        } else if cohere2 && !cohere2_moe {
            cx.req_f32("attention.layer_norm_epsilon")?
        } else if cohere2_moe {
            meta_f64(g, &mk("attention.layer_norm_epsilon"))?.map_or(0.0, |v| v as f32)
        } else if nomic_bert || modern_bert || jina_bert_v2 || jina_bert_v3 || pockettts || kokoro {
            cx.req_f32("attention.layer_norm_epsilon")?
        } else {
            0.0
        };
        if (nomic_bert || modern_bert || jina_bert_v2 || jina_bert_v3 || pockettts || kokoro)
            && (!norm_eps.is_finite() || norm_eps < 0.0)
        {
            bail!(
                "{} = {norm_eps} must be finite and non-negative",
                mk("attention.layer_norm_epsilon")
            );
        }
        let n_token_types = if nomic_bert || jina_bert_v2 || jina_bert_v3 {
            let count = meta_u64(g, "tokenizer.ggml.token_type_count")?.unwrap_or(0) as usize;
            if count == 0 {
                bail!(
                    "{arch} model needs to define token type count (tokenizer.ggml.token_type_count)"
                );
            }
            count
        } else {
            0
        };
        let moe_every_n_layers = if nomic_bert_moe {
            cx.opt_number("moe_every_n_layers")?
        } else {
            0
        };
        let blocks = cx.block_counts()?;
        let BlockCounts {
            total: n_layer_all,
            trunk: n_layer,
            nextn: n_layer_nextn,
        } = blocks;
        let XieluParams {
            alpha_n: xielu_alpha_n,
            alpha_p: xielu_alpha_p,
            beta: xielu_beta,
            eps: xielu_eps,
        } = if apertus {
            parse_xielu_params(g, n_layer_all, n_layer)?
        } else {
            XieluParams {
                alpha_n: Vec::new(),
                alpha_p: Vec::new(),
                beta: Vec::new(),
                eps: Vec::new(),
            }
        };
        let n_layer_dense_lead = if deepseek
            || deepseek2
            || deepseek2_ocr
            || ernie4_5_moe
            || hy_v4
            || hy_v4_flash
            || kimi_linear
            || kimi_k3
            || minimax_m3
            || glm5_next
            || lfm2_moe
            || bailingmoe2
            || dots1
            || afmoe
        {
            meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) as usize
        } else if cohere2_moe || minicpm5_moe || bailingmoe3 || dots3note || zonos3 {
            model_number(
                &mk("leading_dense_block_count"),
                cx.req_u64("leading_dense_block_count")?,
            )?
        } else if hy_v3 {
            hy_v3_dense_lead(g, &arch, n_layer)?
        } else {
            0
        };
        let indexer_types = if glm_dsa {
            glm_dsa_indexer_types(g, &arch, n_layer, n_ctx_train)?
        } else if glm5_next {
            parse_per_layer_bools(g, &mk("attention.indexer.types"), n_layer, |_| true)?
        } else if hy_v4 && indexer_top_k > 0 {
            parse_indexer_types(g, &mk("attention.indexer.types"), n_layer, |_| false)?
        } else if kimi_k31 && indexer_top_k > 0 {
            parse_per_layer_bools(g, &mk("attention.indexer.types"), n_layer, |_| true)?
        } else if mistral_large4 {
            parse_indexer_types(g, &mk("attention.indexer.types"), n_layer, |_| true)?
        } else if minimax_m3 {
            minimax_m3_indexer_types(g, &arch, n_layer, n_layer_dense_lead)?
        } else {
            Vec::new()
        };
        let (cohere2_swa_layers, cohere2_rope_pattern) = if cohere2 {
            cohere2_swa_and_rope(
                g,
                &arch,
                n_layer_all,
                n_layer,
                n_layer_dense_lead,
                cohere2_moe,
            )?
        } else {
            (Vec::new(), Vec::new())
        };
        let rope_pattern = if mistral_large4 || dflash {
            mistral_large4_rope_pattern(g, &arch, n_layer)?
        } else if cohere2 {
            cohere2_rope_pattern
        } else {
            Vec::new()
        };
        let kv_source_map = if mistral_large4 {
            mistral_large4_kv_source_map(g, &arch, n_layer, &rope_pattern)?
        } else {
            Vec::new()
        };
        let full_attn_interval = cx.full_attn_interval()?;
        // A layout infr cannot place is refused here, before any per-layer key is read against
        // the periodic layout: a file whose `head_count_kv` zeros follow its own recurrent layers
        // would otherwise be refused for a zero on an "attention" layer, naming the wrong key.
        if qwen35 || qwen3next || qwen4exp {
            check_recurrent_layers(
                g,
                &arch,
                &mk("attention.recurrent_layers"),
                n_layer_all,
                n_layer,
                full_attn_interval,
            )?;
        }
        // ── DeepSeek V4 hyperparameters (`deepseek4.cpp::load_arch_hparams`) ──────────────────
        // Everything here is read with a plain `get_key` in the reference, so absence is a broken
        // file rather than an older revision to default around: V4 shipped with all of them.
        let (o_group_count, o_lora_rank, hc_mult, hc_sinkhorn_iters, hash_layer_count) =
            cx.v4_counts()?;
        let (compress_rope_theta, hc_eps) = cx.v4_floats()?;
        let compress_ratios = cx.compress_ratios(n_layer)?;
        let (dsv41_kv_src, dsv41_topk_src) = cx.dsv41_source_layers(n_layer, &compress_ratios)?;
        let (dsv41_cand_src, dsv41_cand_topk_blocks, dsv41_cand_block_size) =
            cx.dsv41_candidate_selection(n_layer, &dsv41_topk_src, &compress_ratios)?;
        let dsv41_engram = if hy_v4_flash {
            hy_v4_flash_engram(g, &arch, n_layer)?
        } else {
            cx.dsv41_engram(n_layer)?
        };
        let (swiglu_clamp_exp, swiglu_clamp_shexp) = if hy_v4 || hy_v4_flash {
            let exp = cx
                .clamp_arr("swiglu_clamp_exp", n_layer_all, n_layer)?
                .unwrap_or_default();
            (exp, Vec::new())
        } else {
            cx.swiglu_clamps(n_layer_all, n_layer)?
        };
        cx.check_v4_keys(expert_gating_func)?;
        let (hy_hc_mult, hy_hc_eps, hc_magnitude) = if hy_v4 || hy_v4_flash {
            hy_v4_hc_keys(g, &arch)?
        } else {
            (0, 0.0, 0.0)
        };
        let (g5_hc_mult, g5_hc_iters, g5_hc_eps) = if glm5_next {
            glm5_next_hc_keys(g, &arch)?
        } else {
            (0, 0, 0.0)
        };
        let (q4_hc_mult, hc_low_rank) = cx.qwen4exp_hc_keys()?;
        let hc_mult = if qwen4exp {
            q4_hc_mult
        } else if hy_v4 || hy_v4_flash {
            hy_hc_mult
        } else if glm5_next {
            g5_hc_mult
        } else if gemma3n {
            GEMMA3N_N_ALTUP
        } else {
            hc_mult
        };
        let hc_sinkhorn_iters = if glm5_next {
            g5_hc_iters
        } else {
            hc_sinkhorn_iters
        };
        let hc_eps = if hy_v4 || hy_v4_flash {
            hy_hc_eps
        } else if glm5_next {
            g5_hc_eps
        } else {
            hc_eps
        };
        let (q4_ix_n_head, q4_ix_head_size, q4_ix_top_k, q4_compress_ratios, q4_kpool) =
            cx.qwen4exp_indexer_keys(n_layer_all, n_layer)?;
        let (g5_kpool, indexer_kpool_select_tail) = if glm5_next {
            glm5_next_kpool_keys(g, &arch, indexer_top_k)?
        } else {
            (0, false)
        };
        let indexer_kpool = if glm5_next { g5_kpool } else { q4_kpool };
        let (indexer_n_head, indexer_head_size, indexer_top_k, compress_ratios) = if qwen4exp {
            (
                q4_ix_n_head,
                q4_ix_head_size,
                q4_ix_top_k,
                q4_compress_ratios,
            )
        } else {
            (
                indexer_n_head,
                indexer_head_size,
                indexer_top_k,
                compress_ratios,
            )
        };
        let qwen4_ple = cx.qwen4exp_ple(n_layer_all, n_layer, full_attn_interval)?;
        // V4 keeps deepseek2's Q-LoRA shape (`wq_a → q_a_norm → wq_b`) and nothing else of MLA, so
        // it reads `q_lora_rank` here rather than through the MLA tuple above — which is gated on
        // `deepseek2` and also parses `kv_lora_rank` and the two MLA head lengths, none of which
        // exist in a V4 file. Mandatory, like `deepseek32`'s: there is no lite variant.
        let q_lora_rank = if deepseek4 {
            cx.req_dim("attention.q_lora_rank")?
        } else {
            q_lora_rank
        };
        let is_lite = cx.is_lite();
        let n_embd = positive_model_dimension(
            &mk("embedding_length"),
            meta_u64(g, &mk("embedding_length"))?.context("embedding_length")?,
        )?;
        let step35_swa_layers = if step35 || hy_v4_flash || gemma4_assistant {
            let swa = step35_swa_pattern(
                g,
                &mk("attention.sliding_window_pattern"),
                n_layer_all,
                n_layer,
            )?;
            if hy_v4_flash && !swa.iter().any(|&b| b) {
                bail!("{arch}: no sliding-window layer, expected a hybrid stack");
            }
            swa
        } else if dots3note {
            dots3note_swa_pattern(
                g,
                &mk("attention.sliding_window_pattern"),
                n_layer_all,
                n_layer,
            )?
        } else {
            Vec::new()
        };
        let (
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            indexer_kpool,
            indexer_kpool_select_tail,
            indexer_types,
        ) = if hy_v4_flash {
            hy_v4_flash_indexer_keys(
                g,
                &arch,
                n_layer_all,
                n_layer,
                &step35_swa_layers,
                qk_rope_dim,
            )?
        } else if dots3note {
            let ix_types =
                dots3note_indexer_types(g, &arch, n_layer_all, n_layer, &step35_swa_layers)?;
            (
                indexer_n_head,
                indexer_head_size,
                indexer_top_k,
                indexer_kpool,
                indexer_kpool_select_tail,
                ix_types,
            )
        } else {
            (
                indexer_n_head,
                indexer_head_size,
                indexer_top_k,
                indexer_kpool,
                indexer_kpool_select_tail,
                indexer_types,
            )
        };
        let moe_layers = if step35 {
            step35_moe_layers(g, n_layer)
        } else {
            Vec::new()
        };
        let n_ff_layers = cx.ff_widths(blocks, &moe_layers)?;
        let n_ff = n_ff_layers.iter().copied().max().unwrap_or(0);
        let (nemotron_layers, nemotron_nh, nemotron_nkv) = if nemotron_h {
            nemotron_h_layout(g, &arch, n_layer_all, n_layer, &n_ff_layers)?
        } else {
            (Vec::new(), None, None)
        };
        let (n_head, n_head_swa, head_count_0) = if step35
            || hy_v4_flash
            || dots3note
            || gemma4_assistant
        {
            step35_head_counts(
                g,
                &mk("attention.head_count"),
                n_layer_all,
                &step35_swa_layers,
            )?
        } else if nemotron_h {
            let nh = nemotron_nh.unwrap_or(1);
            (nh, nh, nh)
        } else if granite_hybrid || plamo2 {
            let nh =
                granite_hybrid_head_count(g, &mk("attention.head_count"), n_layer_all, n_layer)?;
            (nh, nh, nh)
        } else {
            let nh = positive_model_dimension(
                &mk("attention.head_count"),
                meta_u64(g, &mk("attention.head_count"))?.context("head_count")?,
            )?;
            (nh, nh, nh)
        };
        let moe = cx.moe(
            blocks,
            &n_ff_layers,
            n_ff,
            (n_expert_groups, n_expert_groups_used),
            expert_gating_func,
            expert_weights_norm,
        )?;
        let head_dim = if nemotron_h && nemotron_nh.is_none() {
            match meta_u64(g, &mk("attention.key_length"))? {
                Some(v) => positive_model_dimension(&mk("attention.key_length"), v)?,
                None => 1,
            }
        } else {
            cx.head_dim(key_length_mla, n_embd, head_count_0)?
        };
        let rope_theta = meta_f64(g, &mk("rope.freq_base"))?
            .map_or(if qwen35 || qwen4exp { 1e7 } else { 10000.0 }, |f| f as f32);
        let rope_theta = if hunyuan_dense || hunyuan_vl {
            hunyuan_dense_alpha_rope_theta(g, &arch, rope_theta, head_dim)?
        } else {
            rope_theta
        };
        let rms_eps = cx.rms_eps()?;
        let layer_norm = (cohere2 && !cohere2_moe)
            || (cohere2_moe && rms_eps == 0.0)
            || modern_bert
            || pockettts
            || kokoro;
        if layer_norm && (!norm_eps.is_finite() || norm_eps < 0.0) {
            bail!(
                "{} = {norm_eps} must be finite and non-negative",
                mk("attention.layer_norm_epsilon")
            );
        }
        if cohere2_moe && (!rms_eps.is_finite() || rms_eps < 0.0) {
            bail!(
                "{} = {rms_eps} must be finite and non-negative",
                mk("attention.layer_norm_rms_epsilon")
            );
        }
        let norm_eps = if hy_v4 && indexer_top_k > 0 {
            rms_eps
        } else {
            norm_eps
        };
        let (swa_window, swa_pattern, swa_rope_theta) = cx.sliding_window(n_layer, rope_theta)?;
        let mimo2_swa = if mimo2 {
            mimo2_swa_pattern(
                g,
                &mk("attention.sliding_window_pattern"),
                n_layer_all,
                n_layer,
            )?
        } else {
            Vec::new()
        };
        let zonos3_recr_layers = if zonos3 {
            zonos3_recurrent_layers(g, &arch, n_layer_all, n_layer)?
        } else {
            Vec::new()
        };
        let (n_kv, n_kv_swa, mixer_layers) = if step35 || gemma4_assistant {
            let (full, swa) = step35_kv_heads(
                g,
                &mk("attention.head_count_kv"),
                n_layer_all,
                &step35_swa_layers,
                &mk("attention.head_count"),
                n_head,
                n_head_swa,
            )?;
            (full, swa, Vec::new())
        } else if nemotron_h {
            let nkv = nemotron_nkv.unwrap_or(1);
            (nkv, nkv, Vec::new())
        } else {
            cx.kv_layout(
                blocks,
                n_head,
                full_attn_interval,
                swa_window,
                swa_pattern,
                &mimo2_swa,
                &zonos3_recr_layers,
            )?
        };
        let (shortconv_layers, mamba2_layers) = if granite_hybrid || plamo2 {
            (Vec::new(), mixer_layers)
        } else {
            (mixer_layers, Vec::new())
        };
        if gpt_oss {
            check_gpt_oss_expert_groups(g, &arch)?;
            check_gpt_oss_yarn_bases(&arch, yarn_file.is_some(), rope_theta, swa_rope_theta)?;
        }
        if minimax_m2 {
            check_minimax_m2_expert_groups(g, &arch)?;
        }
        if mimo2 {
            check_mimo2_moe_keys(g, &arch)?;
        }
        let rope_dim = cx.rope_dim(qk_rope_dim, head_dim)?;
        let (head_dim, rope_dim, head_dim_swa, rope_dim_swa) =
            cx.swa_head_dims(head_dim, rope_dim)?;
        // The rope divisors are a list of one value per rotary pair.
        let (widest, swa) = if rope_dim_swa > rope_dim {
            (rope_dim_swa, "_swa")
        } else {
            (rope_dim, "")
        };
        held_count(
            &cx.rope_width_key(swa),
            widest,
            largest_tensor_dimension(g),
            "largest tensor dimension",
        )?;
        refuse_unapplied_rope(
            g,
            &arch,
            RopeReads {
                deepseek2,
                deepseek4,
                gemma4: gemma4 || gemma4_assistant,
                step35,
                qwen35: qwen35 || qwen4exp || qwen3vl,
                yarn: yarn_file.is_some(),
                linear: rope_linear_factor != 1.0,
                head_dim,
                swa_base: lfm3
                    || dots3note
                    || gemma4_assistant
                    || ((afmoe || mellum) && swa_window > 0)
                    || (swa_window > 0 && !deepseek4 && !lfm2 && !cohere2 && !dflash),
            },
            rope_dim,
            rope_theta,
        )?;
        cx.check_indexer_width(indexer_head_size, rope_dim, &compress_ratios)?;
        cx.check_head_rows(n_head, n_head_swa, head_dim, head_dim_swa)?;
        let (final_softcap, n_embd_per_layer, n_layer_kv_from_start) = if gemma3n {
            (
                GEMMA3N_FINAL_SOFTCAP,
                GEMMA3N_N_EMBD_ALTUP,
                GEMMA3N_N_LAYER_KV_FROM_START,
            )
        } else {
            cx.gemma4_keys(n_layer)?
        };
        let (laurel_rank, n_layer_sparsity, sparsity_std_mul) = if gemma3n {
            (
                GEMMA3N_LAUREL_RANK,
                GEMMA3N_N_LAYER_SPARSITY,
                GEMMA3N_SPARSITY_STD_MUL,
            )
        } else {
            (0, 0, 0.0)
        };
        let final_softcap = if mistral_large4 {
            meta_f64(g, &mk("final_logit_softcapping"))?.unwrap_or(0.0) as f32
        } else {
            final_softcap
        };
        let eos = crate::eos_token_id(g.metadata())?;
        let draft_vocab = if eagle3 || dflash {
            read_d2t_vocab(g)?
        } else {
            0
        };
        let vocab = token_embd_vocab(g, &arch, eagle3, dflash, draft_vocab)?;
        let output_vocab = if moshi {
            if let Some(t) = g.tensors().iter().find(|t| t.name == "output.weight") {
                let rows = *t.shape.get(1).unwrap_or(&0);
                if rows == 0 || rows > vocab {
                    bail!(
                        "moshi: output.weight has invalid head size {rows} (expected 1..={vocab})"
                    );
                }
                if rows < vocab { rows } else { 0 }
            } else {
                0
            }
        } else if qwen3vl && !cx.qwen3vl_moe {
            g.tensors()
                .iter()
                .find(|t| t.name == "output.weight")
                .and_then(|t| t.shape.get(1).copied())
                .filter(|&rows| rows > 0 && rows < vocab)
                .unwrap_or(0)
        } else {
            0
        };
        let (ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank) = cx.ssm_dims()?;
        let (ssm_d_conv, kda_head_dim, kda_gate_lower_bound) =
            if kimi_linear || glm5_next || kimi_k3 || bailingmoe3 {
                let lb = if glm5_next {
                    glm5_next_kda_gate_lower_bound(g, &arch)?
                } else if kimi_k3 {
                    meta_f64(g, &mk("kda.gate_lower_bound"))?
                        .map(|v| v as f32)
                        .filter(|v| v.is_finite())
                } else if bailingmoe3 {
                    if meta_bool(g, &mk("kda.safe_gate"))? == Some(false) {
                        bail!("{} = false is not supported on {arch}", mk("kda.safe_gate"));
                    }
                    let lb = cx.req_f32("kda.gate_lower_bound")?;
                    if !lb.is_finite() || lb >= 0.0 {
                        bail!(
                            "{} = {lb} must be finite and negative",
                            mk("kda.gate_lower_bound")
                        );
                    }
                    Some(lb)
                } else {
                    None
                };
                (
                    cx.req_dim("ssm.conv_kernel")?,
                    cx.req_dim("kda.head_dim")?,
                    lb,
                )
            } else {
                (ssm_d_conv, 0, None)
            };
        let kda_layers = if kimi_linear || glm5_next || kimi_k3 || bailingmoe3 {
            kimi_linear_kda_layers(
                g,
                &mk("attention.head_count_kv"),
                n_layer_all,
                n_layer,
                &mk("attention.head_count"),
                n_head,
            )?
        } else {
            Vec::new()
        };
        let rope_sections: [u32; 4] = if qwen35 || qwen4exp || qwen3vl {
            qwen35_rope_sections(g, &arch)?
        } else if qwen2vl || paddleocr || hunyuan_vl {
            parse_mrope_sections(g, &arch, qwen2vl)?
        } else if hy_v4_flash || bailingmoe3 {
            hy_v4_flash_rope_sections(g, &arch, qk_rope_dim)?
        } else if dflash {
            dflash_rope_sections(g, &arch, rope_dim)?
        } else {
            [0u32; 4]
        };
        let n_deepstack_layers = if qwen3vl {
            cx.opt_number("n_deepstack_layers")?
        } else {
            0
        };
        let attn_out_gate = qwen35 || qwen3next || qwen4exp;
        let hadamard = crate::hadamard::PrismHadamard::from_gguf(
            g,
            &arch,
            n_layer,
            n_embd,
            (ssm_d_inner, ssm_dt_rank, ssm_n_group),
        )?;
        let (swa_layers, shortconv_l_cache) = if mimo2 {
            (mimo2_swa, 0)
        } else if step35 || hy_v4_flash || dots3note || gemma4_assistant {
            (step35_swa_layers, 0)
        } else if dflash && swa_window > 0 {
            (
                step35_swa_pattern(
                    g,
                    &mk("attention.sliding_window_pattern"),
                    n_layer_all,
                    n_layer,
                )?,
                0,
            )
        } else if cohere2 {
            (cohere2_swa_layers, 0)
        } else if (afmoe || mellum) && swa_window > 0 {
            (parse_swa_pattern(g, &arch, n_layer_all, n_layer, false)?, 0)
        } else if modern_bert && swa_window > 0 {
            (
                parse_swa_pattern_with_default(g, &arch, n_layer_all, n_layer, 3, true)?,
                0,
            )
        } else if lfm2 {
            cx.lfm2_extras(swa_window, &shortconv_layers)?
        } else {
            cx.lfm3_extras(n_layer, &shortconv_layers)?
        };
        let attn_value_scale = if dflash {
            match meta_f64(g, &mk("attention.value_scale"))? {
                Some(v) => {
                    let v = v as f32;
                    if !v.is_finite() {
                        bail!("{} = {v} is not finite", mk("attention.value_scale"));
                    }
                    if v == 1.0 || v == 0.0 { 0.0 } else { v }
                }
                None => 0.0,
            }
        } else {
            cx.mimo2_value_scale()?
        };
        let mimo2_dense_layers = if mimo2 {
            mimo2_dense_layers(g, n_layer)
        } else {
            Vec::new()
        };
        let sandwich_norm = gemma
            || gemma4_assistant
            || hy_v4_flash
            || plamo2
            || afmoe
            || (lfm3 && lfm3_sandwich_norm(g, n_layer)?);
        // DeepSeek: first N layers are dense FFN, the rest are MoE.
        // ernie4_5-moe reads the same key, optional (`ernie4-5.cpp::load_arch_hparams`).
        // hy_v3 reads optional `leading_dense_block_count` or infers it from absent routers.
        // Computed above alongside `indexer_types` (which reads it on `minimax-m3`).
        let expert_latent_length = if hy_v4_flash {
            cx.opt_number("expert_latent_length")?
        } else {
            0
        };
        let shexp_ff = cx.shared_expert_ff(moe, n_ff, n_layer, n_layer_dense_lead)?;
        // llama4 shared expert is summed in PLAIN (no per-token gate); qwen35moe, qwen3next and
        // qwen4exp gate by sigmoid. DeepSeek's shared expert is also plain-summed (no gate).
        let shexp_gated = qwen35_moe || qwen3next || qwen4exp;
        let (moe_interleave_step, no_rope_step, kq_l2norm) = cx.interleave_step(moe)?;
        let (canvas_length, mask_token_id) = cx.diffusion_canvas()?;
        let (
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
        ) = cx.diffusion_sampler()?;
        let moe_latent_size = if nemotron_h {
            cx.opt_number("moe_latent_size")?
        } else if zonos3 {
            cx.req_dim("moe_latent_size")?
        } else if kimi_k3 {
            cx.opt_number("expert_latent_length")?
        } else {
            0
        };
        let (attn_res_block_size, situ_beta, situ_linear_beta) = if kimi_k3 {
            let res_key = mk("attn_res.block_size");
            let bs = model_number(
                &res_key,
                meta_u64(g, &res_key)?.with_context(|| format!("{res_key} missing"))?,
            )?;
            let sb = cx.req_f32("activation.situ_beta")?;
            if !sb.is_finite() || sb <= 0.0 {
                bail!(
                    "{} = {sb} must be finite and positive",
                    mk("activation.situ_beta")
                );
            }
            let slb = cx.req_f32("activation.situ_linear_beta")?;
            if !slb.is_finite() {
                bail!(
                    "{} = {slb} must be finite",
                    mk("activation.situ_linear_beta")
                );
            }
            (bs, sb, slb)
        } else {
            (0, 0.0, 0.0)
        };
        let ffn_act = if modern_bert {
            modern_bert_activation(g, &arch)?
        } else if dflash {
            dflash_activation(g, &arch)?
        } else if kimi_k3 {
            infr_core::graph::Activation::Situ {
                beta: situ_beta,
                linear_beta: situ_linear_beta,
            }
        } else {
            ffn_act
        };
        refuse_unapplied_weight_scales(g, &arch, gemma4_moe || diffusion_gemma)?;
        let attn_mask: Option<Vec<bool>> = if nemotron_h {
            Some(
                nemotron_layers
                    .iter()
                    .map(|r| *r == NemotronLayerRole::Attention)
                    .collect(),
            )
        } else if granite_hybrid {
            Some(mamba2_layers.iter().map(|&m| !m).collect())
        } else if lfm2 || lfm3 {
            Some(shortconv_layers.iter().map(|&sc| !sc).collect())
        } else {
            None
        };
        let (embedding_scale, residual_scale, attention_scale, logit_scale) = if cohere2 {
            (0.0, 0.0, 0.0, cohere2_logit_scale(g, &arch)?)
        } else if dflash {
            let es = meta_f64(g, &mk("embedding_scale"))?.map_or(0.0, |v| v as f32);
            let asc = meta_f64(g, &mk("attention.scale"))?.map_or(0.0, |v| v as f32);
            if !es.is_finite() {
                bail!("{} = {es} must be finite", mk("embedding_scale"));
            }
            if !asc.is_finite() {
                bail!("{} = {asc} must be finite", mk("attention.scale"));
            }
            (es, 0.0, asc, 0.0)
        } else if gemma4_assistant {
            (0.0, 0.0, 1.0, 0.0)
        } else {
            cx.granite_hybrid_scales()?
        };
        let target_layers = if eagle3 {
            parse_eagle3_target_layers(g, &mk("target_layers"))?
        } else if dflash {
            parse_dflash_target_layers(g, &mk("target_layers"))?
        } else {
            Vec::new()
        };
        let target_hidden_size = if eagle3 {
            cx.req_dim("target_hidden_size")?
        } else {
            0
        };
        let norm_before_residual =
            eagle3 && meta_bool(g, &mk("norm_before_residual"))?.unwrap_or(false);
        let norm_before_fc = eagle3 && meta_bool(g, &mk("norm_before_fc"))?.unwrap_or(false);
        let dflash_block_size = if dflash {
            cx.opt_number("block_size")?
        } else {
            0
        };
        let granite_nope =
            granite_hybrid && !meta_bool(g, &mk("rope.scaling.finetuned"))?.unwrap_or(true);
        let qkv_bias = qkv_projection_biases(g, &arch, n_layer, attn_mask.as_deref())?;
        let attn_output_bias = attn_output_biases(g, &arch, n_layer)?;
        let non_causal = nomic_bert
            || modern_bert
            || jina_bert_v2
            || jina_bert_v3
            || gemma_embedding
            || gemma_embedding2
            || kokoro
            || ((llama_embed || dflash) && !meta_bool(g, &mk("attention.causal"))?.unwrap_or(true))
            || dream
            || llada
            || llada_moe;
        let shift_logits = if dream || llada || llada_moe {
            match g.metadata().get("diffusion.shift_logits") {
                Some(MetaValue::Bool(b)) => *b,
                Some(MetaValue::Str(s)) => match s.as_str() {
                    "true" => true,
                    "false" => false,
                    other => bail!(
                        "diffusion.shift_logits = {other:?} is invalid (expected \"true\" or \"false\")"
                    ),
                },
                Some(other) => bail!(
                    "diffusion.shift_logits is {}, expected bool or string",
                    meta_value_kind(other)
                ),
                None => dream,
            }
        } else {
            false
        };
        let (mask_token_id, mask_token) = if diffusion_gemma {
            (mask_token_id, Some(mask_token_id))
        } else if dream || llada || llada_moe {
            let explicit = meta_u32(g, "tokenizer.ggml.mask_token_id")?;
            let resolved = match explicit {
                Some(id) => {
                    if (id as usize) >= vocab {
                        bail!(
                            "tokenizer.ggml.mask_token_id = {id} is out of range for vocab size {vocab}"
                        );
                    }
                    Some(id)
                }
                None => md_arr(g.metadata(), "tokenizer.ggml.tokens")?.and_then(|tokens| {
                    tokens
                        .iter()
                        .position(|v| {
                            matches!(
                                v.as_str(),
                                Some("<|mask|>" | "<|mdm_mask|>" | "<mask>" | "[MASK]")
                            )
                        })
                        .and_then(|idx| u32::try_from(idx).ok())
                }),
            };
            (resolved.unwrap_or(0), resolved)
        } else {
            (mask_token_id, None)
        };
        let max_alibi_bias = if jina_bert_v2 { 8.0 } else { 0.0 };
        let n_embd_tok = if kokoro {
            let pos_t = g
                .tensors()
                .iter()
                .find(|t| t.name == "position_embd.weight")
                .context("kokoro: position_embd.weight is missing")?;
            if pos_t.shape.len() != 2 {
                bail!(
                    "kokoro: position_embd.weight must be 2D, got shape {:?}",
                    pos_t.shape
                );
            }
            let tok_dim = pos_t.shape[0];
            if tok_dim == 0 || tok_dim > n_embd {
                bail!("kokoro: position_embd.weight ne[0] = {tok_dim} must be in 1..={n_embd}");
            }
            if pos_t.shape[1] != n_ctx_train {
                bail!(
                    "kokoro: position_embd.weight shape {:?} does not match context_length {n_ctx_train}",
                    pos_t.shape
                );
            }
            tok_dim
        } else {
            0
        };
        let n_embd_out = if gemma_embedding2 {
            cx.opt_number("embedding_length_out")?
        } else if gemma4_assistant {
            cx.req_dim("embedding_length_out")?
        } else {
            0
        };
        let (dense_2_feat_out, dense_3_feat_in) = if gemma_embedding {
            let d2_in = cx.opt_number("dense_2_feat_in")?;
            let d2_out = cx.opt_number("dense_2_feat_out")?;
            let d3_in = cx.opt_number("dense_3_feat_in")?;
            let d3_out = cx.opt_number("dense_3_feat_out")?;
            if d2_in != 0 && d2_in != n_embd {
                bail!(
                    "{} = {d2_in} must equal embedding_length ({n_embd})",
                    mk("dense_2_feat_in")
                );
            }
            if d3_out != 0 && d3_out != n_embd {
                bail!(
                    "{} = {d3_out} must equal embedding_length ({n_embd})",
                    mk("dense_3_feat_out")
                );
            }
            (d2_out, d3_in)
        } else {
            (0, 0)
        };
        let pooling_type = match meta_u64(g, &mk("pooling_type"))? {
            None => None,
            Some(0) => Some(PoolingType::None),
            Some(1) => Some(PoolingType::Mean),
            Some(2) => Some(PoolingType::Cls),
            Some(3) => Some(PoolingType::Last),
            Some(4) => Some(PoolingType::Rank),
            Some(other) => bail!(
                "{} = {other} is not supported (expected 0=none, 1=mean, 2=cls, 3=last, 4=rank)",
                mk("pooling_type")
            ),
        };
        // See `Config::faithful_ctx_limit`.
        let ctx_limit = if llama4 && no_rope_step > 0 {
            Some(LLAMA4_ATTN_CHUNK - 1)
        } else {
            None
        };
        let (attn_temp_scale, attn_temp_floor_scale) = cx.attn_temperature(n_ctx_train)?;
        let mtp_embed_chain_bytes = if qwen35
            && n_layer_nextn == 1
            && moe.is_none()
            && hadamard.is_none()
            && n_embd.is_multiple_of(32)
        {
            let own_name = format!("blk.{n_layer}.nextn.embed_tokens.weight");
            let emb_tensor = g
                .tensors()
                .iter()
                .find(|t| t.name == own_name)
                .or_else(|| g.tensors().iter().find(|t| t.name == "token_embd.weight"));
            emb_tensor
                .filter(|t| infr_core::tensor::embed_gather_supported(t.dtype))
                .and_then(|t| g.tensor_bytes(&t.name).ok().map(<[u8]>::len))
                .unwrap_or(0)
        } else {
            0
        };
        let cfg = Self {
            n_layer,
            n_head,
            n_head_swa,
            n_kv,
            n_embd,
            n_ff,
            n_ff_layers,
            n_embd_per_layer,
            n_layer_kv_from_start,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            vocab,
            eos,
            eos_ids: eos
                .filter(|&id| (id as usize) < vocab)
                .into_iter()
                .collect(),
            qk_norm,
            full_proj_qk_norm: minimax_m2 || jina_bert_v2,
            post_rope_qk_norm: hunyuan_dense || hunyuan_moe || hunyuan_vl,
            qkv_bias,
            attn_output_bias,
            permute_qk_neox,
            rope_freq_factors: arch == crate::arch::LLAMA
                || arch == crate::arch::LLAMA_EMBED
                || cx.mistral3
                || llama4
                || (gemma4 && !gemma_embedding2)
                || lfm3
                || step35
                || mistral_large4
                || granite_hybrid
                || apertus
                || eagle3
                || dflash
                || gemma4_assistant,
            gemma,
            gemma3n,
            laurel_rank,
            n_layer_sparsity,
            sparsity_std_mul,
            gemma4,
            diffusion_gemma,
            gemma4_moe,
            canvas_length,
            mask_token_id,
            eb_max_steps,
            eb_t_min,
            eb_t_max,
            eb_entropy_bound,
            eb_stability_threshold,
            eb_confidence_threshold,
            head_dim_swa,
            n_kv_swa,
            rope_dim_swa,
            final_softcap,
            swa_window,
            swa_pattern,
            swa_rope_theta,
            moe,
            n_ctx_train,
            qwen35,
            qwen3next,
            qwen4exp,
            hc_low_rank,
            indexer_kpool,
            indexer_kpool_select_tail,
            qwen4_ple,
            hadamard,
            full_attn_interval,
            ssm_d_conv,
            ssm_d_state,
            ssm_d_inner,
            ssm_n_group,
            ssm_dt_rank,
            rope_sections,
            qwen3vl,
            qwen3tts,
            n_deepstack_layers,
            attn_out_gate,
            lfm2,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
            hunyuan_vl,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            expert_latent_length,
            hc_magnitude,
            mimo2,
            attn_value_scale,
            mimo2_dense_layers,
            step35,
            moe_layers,
            nemotron_h,
            nemotron_layers,
            moe_latent_size,
            falcon_h1,
            granite_hybrid,
            plamo2,
            cohere2,
            bailingmoe2,
            bailingmoe3,
            dots1,
            dots3note,
            minicpm5_moe,
            afmoe,
            mellum,
            apertus,
            nomic_bert,
            nomic_bert_moe,
            gemma_embedding,
            gemma_embedding2,
            llama_embed,
            dream,
            llada,
            llada_moe,
            eagle3,
            dflash,
            gemma4_assistant,
            target_layers,
            target_hidden_size,
            norm_before_residual,
            norm_before_fc,
            draft_vocab,
            output_vocab,
            dflash_block_size,
            shift_logits,
            mask_token,
            n_embd_out,
            dense_2_feat_out,
            dense_3_feat_in,
            modern_bert,
            jina_bert_v2,
            jina_bert_v3,
            qwen2vl,
            paddleocr,
            deepseek2_ocr,
            moshi,
            pockettts,
            zonos3,
            zonos3_recr_layers,
            kokoro,
            n_embd_tok,
            max_alibi_bias,
            non_causal,
            n_token_types,
            moe_every_n_layers,
            xielu_alpha_n,
            xielu_alpha_p,
            xielu_beta,
            xielu_eps,
            layer_norm,
            mamba2_layers,
            granite_nope,
            embedding_scale,
            residual_scale,
            attention_scale,
            logit_scale,
            shortconv_layers,
            shortconv_l_cache,
            swa_layers,
            sandwich_norm,
            n_layer_nextn,
            mtp_embed_chain_bytes,
            shexp_ff,
            llama4,
            moe_interleave_step,
            no_rope_step,
            ctx_limit,
            attn_temp_scale,
            attn_temp_floor_scale,
            kq_l2norm,
            shexp_gated,
            sub_norm,
            ffn_act: Some(ffn_act),
            deepseek,
            n_layer_dense_lead,
            optional_router_bias: (deepseek2 && !mistral_large4)
                || deepseek2_ocr
                || ernie4_5_moe
                || hy_v3
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || mimo2
                || step35
                || bailingmoe2
                || dots1,
            deepseek2,
            deepseek2_arch: arch == crate::arch::DEEPSEEK2,
            fused_exps_layers: if (deepseek2 && !deepseek32 && !glm_dsa && !mistral_large4)
                || deepseek2_ocr
                || qwen4exp
                || qwen3next
                || hy_v3
                || cohere2_moe
            {
                fused_exps_layers(g)
            } else {
                std::collections::BTreeSet::new()
            },
            deepseek32,
            glm_dsa,
            mistral_large4,
            indexer_types,
            indexer_block_size,
            indexer_local_blocks,
            rope_pattern,
            kv_source_map,
            kimi_linear,
            glm5_next,
            kimi_k3,
            kimi_k31,
            kda_gate_lower_bound,
            attn_res_block_size,
            situ_beta,
            situ_linear_beta,
            kda_head_dim,
            kda_layers,
            deepseek4,
            deepseek41,
            dsv41_kv_src,
            dsv41_topk_src,
            dsv41_cand_src,
            dsv41_cand_topk_blocks,
            dsv41_cand_block_size,
            dsv41_engram,
            compress_ratios,
            swiglu_clamp_exp,
            swiglu_clamp_shexp,
            hash_layer_count,
            o_group_count,
            o_lora_rank,
            compress_rope_theta,
            hc_mult,
            hc_sinkhorn_iters,
            hc_eps,
            indexer_n_head,
            indexer_head_size,
            indexer_top_k,
            norm_eps,
            q_lora_rank,
            kv_lora_rank,
            kv_lora_rank_swa,
            qk_rope_dim,
            key_length: key_length_mla,
            head_k_mla,
            v_head_dim,
            head_k_mla_swa,
            v_head_dim_swa,
            expert_gating_func,
            n_expert_groups: n_expert_groups as usize,
            n_expert_groups_used: n_expert_groups_used as usize,
            rope_yarn_log_mul,
            rope_scaling_yarn,
            rope_scaling_factor,
            rope_scaling_orig_ctx,
            rope_attn_factor,
            rope_yarn_beta_fast,
            rope_yarn_beta_slow,
            rope_yarn_ext_factor,
            rope_yarn_attn_factor,
            rope_linear_factor,
            is_lite,
            pooling_type,
            #[cfg(feature = "mutations")]
            planted: None,
        };
        check_size_products(&arch, &cfg)?;
        if gpt_oss {
            gpt_oss_tensors(g, &cfg)?;
        }
        if ernie4_5_moe {
            ernie4_5_moe_tensors(g, &cfg)?;
        }
        if minimax_m2 {
            minimax_m2_checks(g, &cfg)?;
        }
        if minimax_m3 {
            minimax_m3_checks(g, &cfg)?;
        }
        if hunyuan_dense || hunyuan_moe || hunyuan_vl {
            hunyuan_checks(g, &cfg)?;
        }
        if cx.mistral3 {
            check_mistral3(g, &cfg)?;
        }
        if qwen4exp {
            qwen4exp_checks(g, &cfg)?;
        }
        if qwen3vl {
            qwen3vl_checks(g, &cfg)?;
        }
        if qwen3next {
            qwen3next_checks(g, &cfg)?;
        }
        if seed_oss {
            seed_oss_checks(g, &cfg)?;
        }
        if hy_v3 {
            hy_v3_checks(g, &cfg)?;
        }
        if hy_v4 {
            hy_v4_checks(g, &cfg)?;
        }
        if hy_v4_flash {
            hy_v4_flash_checks(g, &cfg)?;
        }
        if mimo2 {
            mimo2_checks(g, &cfg)?;
        }
        if step35 {
            step35_checks(g, &cfg)?;
        }
        if glm_dsa {
            glm_dsa_checks(g, &cfg)?;
        }
        if mistral_large4 {
            mistral_large4_checks(g, &cfg)?;
        }
        if nemotron_h {
            nemotron_h_checks(g, &cfg)?;
        }
        if kimi_linear {
            kimi_linear_checks(g, &cfg)?;
        }
        if glm5_next {
            glm5_next_checks(g, &cfg)?;
        }
        if kimi_k3 {
            kimi_k3_checks(g, &cfg)?;
        }
        if lfm2 {
            lfm2_checks(g, &cfg, lfm2_moe)?;
        }
        if falcon_h1 {
            falcon_h1_checks(g, &cfg)?;
        }
        if granite_hybrid {
            granite_hybrid_checks(g, &cfg)?;
        }
        if plamo2 {
            plamo2_checks(g, &cfg)?;
        }
        if cohere2 {
            cohere2_checks(g, &cfg, cohere2_moe)?;
        }
        if bailingmoe2 || dots1 {
            bailingmoe2_dots1_checks(g, &cfg, dots1)?;
        }
        if bailingmoe3 {
            bailingmoe3_checks(g, &cfg)?;
        }
        if dots3note {
            dots3note_checks(g, &cfg)?;
        }
        if minicpm5_moe || afmoe {
            minicpm5_afmoe_checks(g, &cfg, afmoe)?;
        }
        if mellum {
            mellum_checks(g, &cfg)?;
        }
        if apertus {
            apertus_checks(g, &cfg)?;
        }
        if nomic_bert {
            nomic_bert_checks(g, &cfg)?;
        }
        if gemma_embedding || gemma_embedding2 || llama_embed {
            gemma_embed_checks(g, &cfg)?;
        }
        if modern_bert {
            modern_bert_checks(g, &cfg)?;
        }
        if jina_bert_v2 || jina_bert_v3 {
            jina_bert_checks(g, &cfg)?;
        }
        if gemma3n {
            gemma3n_checks(g, &cfg)?;
        }
        if dream || llada || llada_moe {
            dream_llada_checks(g, &cfg)?;
        }
        if eagle3 {
            eagle3_checks(g, &cfg)?;
        }
        if dflash {
            dflash_checks(g, &cfg)?;
        }
        if gemma4_assistant {
            gemma4_assistant_checks(g, &cfg)?;
        }
        if qwen2vl || paddleocr || deepseek2_ocr {
            vlm_ocr_checks(g, &cfg)?;
        }
        if moshi || pockettts {
            moshi_pockettts_checks(g, &cfg)?;
        }
        if zonos3 {
            zonos3_checks(g, &cfg)?;
        }
        if kokoro {
            kokoro_checks(g, &cfg)?;
        }
        Ok(cfg)
    }
}
