//! What a file may carry that llama.cpp applies and infr does not, refused by name.

use super::qwen35::{imrope_unrotated_pair, qwen35_rope_sections};
use super::vlm_ocr::{mrope_unrotated_pair, parse_mrope_sections};
use crate::{meta_f64, meta_u64, meta_value_kind};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// `build_qkv` (`llama-graph.cpp`): the separate or fused q/k/v projections, each through
/// `build_lora_mm` with its `.scale`.
const QKV_SCALES: [&str; 4] = ["attn_q", "attn_k", "attn_v", "attn_qkv"];

const FFN_SCALES: [&str; 3] = ["ffn_up", "ffn_gate", "ffn_down"];

const EXPS_SCALES: [&str; 3] = ["ffn_up_exps", "ffn_gate_exps", "ffn_down_exps"];

const SHEXP_SCALES: [&str; 3] = ["ffn_up_shexp", "ffn_gate_shexp", "ffn_down_shexp"];

/// The per-tensor `.scale` weights llama.cpp APPLIES for `arch` on the path infr runs — the
/// projections (named as in `blk.N.<projection>.scale`) plus `output` for the LM head.
///
/// llama.cpp's loader creates an optional `.scale` beside EVERY projection generically (the
/// "generic pass" in `llama_model::load_tensors`), but a scale only takes effect where the arch's
/// builder hands it to `build_lora_mm`/`build_lora_mm_id`, `build_attn` (its `wo_s`), `build_ffn`
/// or `build_moe_ffn`; everywhere else the builder passes NULL and the scale is loaded and
/// ignored. Each row transcribes one builder in `src/models/`. NextN/MTP heads (`nextn.eh_proj`,
/// `nextn.shared_head_head`) are left out of every row: they only feed the draft head, never the
/// output infr verifies.
fn applied_weight_scales(arch: &str) -> Vec<&'static str> {
    use crate::arch;
    let mut v: Vec<&'static str> = Vec::new();
    let mut add = |names: &[&'static str]| v.extend_from_slice(names);
    match arch {
        // `llama_model_llama::graph`, `llama_model_mimo2::graph`, `llama_model_moshi::graph`:
        // build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s), build_moe_ffn(*_exps_s),
        // output_s.
        arch::LLAMA | arch::MIMO2 | arch::MOSHI => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
        }
        // `llama_model_pockettts::graph` / `llama_model_kokoro::graph`: build_qkv,
        // build_attn(wo_s), ungated build_ffn(up/down_s).
        arch::POCKETTTS | arch::KOKORO => {
            add(&QKV_SCALES);
            add(&["attn_output", "ffn_up", "ffn_down"]);
        }
        // `llama_model_llama4::graph`, `llama_model_qwen2::graph`, `llama_model_gemma3::graph`,
        // `llama_model_deepseek::graph`, `llama_model_smollm3::graph`, `llama_model_ernie4_5::graph`,
        // `llama_model_ernie4_5_moe::graph`, `llama_model_minimax_m2::graph`,
        // `llama_model_mellum::graph`: build_qkv, build_attn(wo_s), output_s; every FFN scale
        // NULL (ernie4_5-moe, minimax-m2, and mellum call the `build_moe_ffn` overload without
        // `*_exps_s`).
        arch::LLAMA4
        | arch::QWEN2
        | arch::QWEN2VL
        | arch::GEMMA3
        | arch::DEEPSEEK
        | arch::DEEPSEEK2_OCR
        | arch::SMOLLM3
        | arch::ERNIE4_5
        | arch::PADDLEOCR
        | arch::ERNIE4_5_MOE
        | arch::MINIMAX_M2
        | arch::MELLUM
        | arch::LLADA_MOE => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
        }
        // `llama_model_openai_moe::graph`: build_qkv; its build_attn, build_moe_ffn and LM head
        // are handed no scale.
        arch::GPT_OSS => add(&QKV_SCALES),
        // `llama_model_mistral3::graph`: build_qkv; its build_attn, build_ffn, build_moe_ffn and
        // LM head are handed no scale.
        arch::MISTRAL3 => add(&QKV_SCALES),
        // `llama_model_qwen3::graph`, `llama_model_seed_oss::graph`,
        // `llama_model_hunyuan_vl::graph` (used by `hunyuan-dense`), and
        // `llama_model_lfm2::graph`: build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s),
        // shortconv in/out_proj, output_s.
        arch::QWEN3
        | arch::QWEN3VL
        | arch::QWEN3TTS
        | arch::SEED_OSS
        | arch::HUNYUAN_DENSE
        | arch::HUNYUAN_VL
        | arch::DREAM
        | arch::LLADA => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
        }
        arch::NOMIC_BERT | arch::NOMIC_BERT_MOE => {
            add(&QKV_SCALES);
            add(&["attn_output"]);
            add(&FFN_SCALES);
        }
        arch::GEMMA_EMBEDDING => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
        }
        arch::GEMMA_EMBEDDING2 => {
            add(&[
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "output",
                "per_layer_model_proj",
                "inp_gate",
                "proj",
            ]);
            add(&FFN_SCALES);
        }
        arch::LLAMA_EMBED => {
            add(&QKV_SCALES);
            add(&["attn_output"]);
            add(&FFN_SCALES);
        }
        arch::MODERN_BERT | arch::JINA_BERT_V3 => {
            add(&QKV_SCALES);
            add(&["attn_output", "ffn_up", "ffn_down"]);
        }
        arch::JINA_BERT_V2 => {
            add(&QKV_SCALES);
            add(&["attn_output", "cls"]);
            add(&FFN_SCALES);
        }
        arch::LFM2 | arch::LFM2MOE => {
            add(&QKV_SCALES);
            add(&[
                "attn_output",
                "output",
                "shortconv.in_proj",
                "shortconv.out_proj",
            ]);
            add(&FFN_SCALES);
        }
        // `llama_model_cohere2::graph`: build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s),
        // output_s.
        arch::COHERE2 => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
        }
        // `llama_model_cohere2moe::graph`, `llama_model_bailingmoe2::graph`,
        // `llama_model_dots1::graph`, `llama_model_minicpm5_moe::graph`,
        // `llama_model_afmoe::graph`: build_qkv, build_attn(wo_s), dense and shared-expert
        // build_ffn, output_s (build_moe_ffn takes no `*_exps_s`).
        arch::COHERE2MOE | arch::BAILINGMOE2 | arch::DOTS1 => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        arch::MINICPM5_MOE | arch::AFMOE => {
            add(&QKV_SCALES);
            add(&["attn_gate", "attn_output", "output"]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_hunyuan_moe::graph`: build_qkv, build_attn(wo_s), build_ffn(*_shexp_s),
        // output_s; its build_moe_ffn overload takes no `*_exps_s`.
        arch::HUNYUAN_MOE => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&SHEXP_SCALES);
        }
        // `llama_model_minimax_m3::graph`: build_qkv, build_attn(wo_s)/build_lora_mm(wo),
        // indexer q/k proj, dense + shared-expert build_ffn, output_s (build_moe_ffn takes no
        // `*_exps_s`).
        arch::MINIMAX_M3 => {
            add(&QKV_SCALES);
            add(&["attn_output", "output", "indexer.q_proj", "indexer.k_proj"]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_hy_v3::graph`: build_qkv, build_attn(wo_s), dense build_ffn,
        // build_moe_ffn, shared-expert build_ffn, output_s.
        arch::HY_V3 => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
            add(&["ffn_gate_up_exps"]);
            add(&SHEXP_SCALES);
        }
        // `llama_model_step35::graph`: build_qkv, build_lora_mm(wo), build_lora_mm(wqkv_gate),
        // build_ffn (dense + shared expert), output_s; its build_moe_ffn overload takes no `*_exps_s`.
        arch::STEP35 => {
            add(&QKV_SCALES);
            add(&["attn_gate", "attn_output", "output"]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_hy_v4::graph`: iHC mixers, MLA projections + gate + wo, indexer q/k/proj,
        // dense build_ffn, shared-expert build_ffn, and output_s (build_moe_ffn takes no
        // `*_exps_s`).
        arch::HY_V4 | arch::HY_V4_FLASH => {
            add(&[
                "hc_attn_fn",
                "hc_ffn_fn",
                "output_hc_fn",
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_gate",
                "attn_output",
                "output",
                "indexer.attn_q_b",
                "indexer.attn_k",
                "indexer.proj",
                "indexer_compressor_value",
                "indexer_compressor_gate",
                "engram_kv",
                "ffn_routed_down",
                "ffn_routed_up",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_nemotron_h::graph`: Mamba-2 (`ssm_in`, `ssm_out`), attention (`build_qkv`,
        // `attn_output`), dense FFN (`ffn_up`, `ffn_down`), MoE (`ffn_latent_down`, `ffn_latent_up`,
        // `ffn_up_exps`, `ffn_down_exps`, `ffn_up_shexp`, `ffn_down_shexp`), and `output`.
        arch::NEMOTRON_H | arch::NEMOTRON_H_MOE => {
            add(&["ssm_in", "ssm_out"]);
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&["ffn_up", "ffn_down"]);
            add(&[
                "ffn_latent_down",
                "ffn_latent_up",
                "ffn_up_exps",
                "ffn_down_exps",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ]);
        }
        // `llama_model_falcon_h1::graph`: Mamba-2 (`ssm_in`, `ssm_out`), attention (`build_qkv`,
        // `attn_output`), dense FFN (`ffn_up`, `ffn_gate`, `ffn_down`), and `output`.
        arch::FALCON_H1 => {
            add(&["ssm_in", "ssm_out"]);
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
        }
        // `llama_model_granite_hybrid::graph`: Mamba-2 (`ssm_in`, `ssm_out`), attention
        // (`build_qkv`, `attn_output`), dense/shared-expert `build_ffn`, and `output`
        // (`build_moe_ffn` takes no `*_exps_s`).
        arch::GRANITE_HYBRID => {
            add(&["ssm_in", "ssm_out"]);
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_plamo2::graph`: Mamba-2 (`ssm_in`, `ssm_x`, `ssm_dt`, `ssm_out`), attention
        // (`attn_qkv`, `attn_output`), fused SwiGLU FFN (`ffn_up`, `ffn_down`), and `output`.
        arch::PLAMO2 => {
            add(&[
                "ssm_in",
                "ssm_x",
                "ssm_dt",
                "ssm_out",
                "attn_qkv",
                "attn_output",
                "ffn_up",
                "ffn_down",
                "output",
            ]);
        }
        // `llama_model_qwen3moe::graph` / `llama_model_qwen3vlmoe::graph`:
        // build_qkv, build_attn(wo_s), build_moe_ffn(*_exps_s), output_s.
        arch::QWEN3_MOE | arch::QWEN3VLMOE => {
            add(&QKV_SCALES);
            add(&["attn_output", "output"]);
            add(&EXPS_SCALES);
        }
        // `llama_model_gemma4::graph` (diffusion-gemma shares its backbone; the checkout has no
        // builder of its own): q/k/v/o through build_lora_mm/build_attn, the dense build_ffn, the
        // MoE's build_moe_ffn(*_exps_s), output_s. Its router-input `ffn_gate_inp.scale` is a
        // ggml_mul on the router input, applied by infr, so not listed.
        arch::GEMMA4 | arch::DIFFUSION_GEMMA => {
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
        }
        // `llama_model_gemma3n::graph`: build_qkv, build_attn(wo_s), build_ffn(up/gate/down_s),
        // per-layer embedding gate/proj, laurel, altup router/coefs, output_s.
        arch::GEMMA3N => {
            add(&QKV_SCALES);
            add(&[
                "attn_output",
                "output",
                "inp_gate",
                "proj",
                "laurel_l",
                "laurel_r",
                "altup_router",
                "altup_predict_coef",
                "altup_correct_coef",
            ]);
            add(&FFN_SCALES);
        }
        // `llama_model_bitnet::graph`: build_qkv, wo_s, build_ffn(up/gate_s), the ffn_down
        // build_lora_mm; its LM head takes no scale. `bitnet-b1.58` takes the same scales: it
        // differs from `bitnet` in the FFN activation (`arch::ffn_activation`).
        arch::BITNET | arch::BITNET_B158 => {
            add(&QKV_SCALES);
            add(&["attn_output"]);
            add(&FFN_SCALES);
        }
        // `llama_model_deepseek2::graph`: build_attn(wo_s) and output_s only — the MLA projections
        // and both FFN shapes take no scale. `mistral4` reuses that graph unchanged.
        arch::DEEPSEEK2 | arch::MISTRAL4 => add(&["attn_output", "output"]),
        arch::EAGLE3 => {
            add(&["fc", "attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&FFN_SCALES);
        }
        arch::DFLASH => {
            add(&["fc", "attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&FFN_SCALES);
        }
        arch::GEMMA4_ASSISTANT => {
            add(&[
                "nextn.pre_projection",
                "nextn.post_projection",
                "attn_q",
                "attn_output",
                "output",
            ]);
            add(&FFN_SCALES);
        }
        // `llama_model_deepseek32::graph` / `llama_model_glm_dsa::graph`: build_attn(wo_s), the
        // dense build_ffn, build_moe_ffn(*_exps_s), the shared expert's build_ffn(*_shexp_s),
        // output_s.
        arch::DEEPSEEK32 | arch::GLM_DSA => {
            add(&["attn_output", "output"]);
            add(&FFN_SCALES);
            add(&EXPS_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_mistral_large4::graph`: build_lora_mm on attn/indexer/dense/shexp/output,
        // build_attn(wo_s).
        arch::MISTRAL_LARGE4 => {
            add(&[
                "attn_q",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_output",
                "indexer.attn_q_b",
                "indexer.attn_k",
                "indexer.proj",
                "output",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_kimi_linear::graph`: KDA (`attn_q/k/v/qkv`, `ssm_f_a`, `ssm_f_b`,
        // `ssm_beta`, `ssm_g_a`, `ssm_g_b`, `attn_output`), MLA (`attn_q`, `attn_kv_a_mqa`,
        // `attn_k_b`), dense `build_ffn`, shared-expert `build_ffn`, and `output_s`.
        arch::KIMI_LINEAR => {
            add(&QKV_SCALES);
            add(&[
                "ssm_f_a",
                "ssm_f_b",
                "ssm_beta",
                "ssm_g_a",
                "ssm_g_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_output",
                "output",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_bailingmoe3::graph`: KDA (`attn_q/k/v/qkv`, `ssm_f_a`, `ssm_beta`,
        // `ssm_g_a`, `attn_output`), MLA (`attn_q_a`, `attn_q_b`, `attn_q`, `attn_kv_a_mqa`,
        // `attn_k_b`, `attn_gate`, `attn_output`), dense `build_ffn`, shared-expert `build_ffn`,
        // and `output`.
        arch::BAILINGMOE3 => {
            add(&QKV_SCALES);
            add(&[
                "ssm_f_a",
                "ssm_beta",
                "ssm_g_a",
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_gate",
                "attn_output",
                "output",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_dots3note::graph`: MLA (`attn_q_a`, `attn_q_b`, `attn_kv_a_mqa`,
        // `attn_k_b`, `attn_gate`, `attn_output`), DSA indexer (`indexer.attn_q_b`,
        // `indexer.attn_k`, `indexer.proj`), dense `build_ffn`, shared-expert `build_ffn`, and
        // `output`.
        arch::DOTS3NOTE => {
            add(&[
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_gate",
                "attn_output",
                "indexer.attn_q_b",
                "indexer.attn_k",
                "indexer.proj",
                "output",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_glm5_next::graph`: mHC mixers, KDA projections, nope MLA projections,
        // kpool indexer, dense `build_ffn`, shared-expert `build_ffn`, and `output`.
        arch::GLM5_NEXT => {
            add(&QKV_SCALES);
            add(&[
                "hc_attn_fn",
                "hc_ffn_fn",
                "ssm_f_a",
                "ssm_f_b",
                "ssm_beta",
                "ssm_g_a",
                "ssm_g_b",
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_output",
                "indexer.attn_q_b",
                "indexer.attn_k",
                "indexer_compressor_gate",
                "indexer.proj",
                "output",
            ]);
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_kimi_k3::graph` / `llama_model_kimi_k31::graph`: KDA (`attn_q/k/v/qkv`,
        // `ssm_f_a`, `ssm_f_b`, `ssm_beta`, `ssm_g`, `attn_output`), MLA (`attn_q_a`, `attn_q_b`,
        // `attn_q`, `attn_kv_a_mqa`, `attn_k_b`, `attn_gate`, `attn_output`), dense `build_ffn`,
        // LatentMoE (`ffn_routed_down`, `ffn_routed_up`, `ffn_gate_inp`), shared-expert
        // `build_ffn`, optional K3.1 indexer (`indexer.attn_q_b`, `indexer.attn_k`,
        // `indexer.proj`), and `output`.
        arch::KIMI_K3 | arch::KIMI_K31 => {
            add(&QKV_SCALES);
            add(&[
                "ssm_f_a",
                "ssm_f_b",
                "ssm_beta",
                "ssm_g",
                "attn_q_a",
                "attn_q_b",
                "attn_kv_a_mqa",
                "attn_k_b",
                "attn_gate",
                "attn_output",
                "ffn_routed_down",
                "ffn_routed_up",
                "ffn_gate_inp",
                "output",
            ]);
            if arch == arch::KIMI_K31 {
                add(&["indexer.attn_q_b", "indexer.attn_k", "indexer.proj"]);
            }
            add(&FFN_SCALES);
            add(&SHEXP_SCALES);
        }
        // `llama_model_qwen35::graph` / `llama_model_qwen35moe::graph`: the DeltaNet in-proj (`attn_qkv`), its z gate
        // (`attn_gate`), `ssm_alpha`/`ssm_beta`/`ssm_out`, the gated attention's q/k/v/o, output_s,
        // and the dense FFN (qwen35) or routed + shared experts (qwen35moe).
        arch::QWEN35 | arch::QWEN35_MOE => {
            add(&["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"]);
            // The merged spellings, whose tensors load under the names above
            // (`infr_gguf::Gguf::open`) while a scale of theirs keeps its own.
            add(&["attn_qkv_gate", "ssm_beta_alpha"]);
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            if arch == arch::QWEN35 {
                add(&FFN_SCALES);
            } else {
                add(&EXPS_SCALES);
                add(&SHEXP_SCALES);
            }
        }
        // `llama_model_zonos3::graph`: DeltaNet (`attn_qkv`, `attn_gate`, `ssm_alpha`, `ssm_beta`,
        // `ssm_out`), attention (`QKV_SCALES`, `attn_gate`, `attn_output`), dense `build_ffn`,
        // LatentMoE (`ffn_gate_inp`, `ffn_latent_down`, `ffn_latent_up`), and `output`.
        arch::ZONOS3 => {
            add(&["ssm_alpha", "ssm_beta", "ssm_out", "attn_gate"]);
            add(&QKV_SCALES);
            add(&[
                "attn_output",
                "output",
                "ffn_gate_inp",
                "ffn_latent_down",
                "ffn_latent_up",
            ]);
            add(&FFN_SCALES);
        }
        // `llama_model_qwen3next::graph`: DeltaNet (`attn_qkv`+`attn_gate` or legacy `ssm_in`,
        // `ssm_ba`, `ssm_out`), gated attention (`attn_q`/`attn_k`/`attn_v`/`attn_output`),
        // routed + gated shared experts, output_s.
        arch::QWEN3NEXT => {
            add(&["attn_qkv", "attn_gate", "ssm_in", "ssm_ba", "ssm_out"]);
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&EXPS_SCALES);
            add(&["ffn_gate_up_exps", "ffn_gate_inp_shexp"]);
            add(&SHEXP_SCALES);
        }
        // `llama_model_qwen4exp::graph`: HC, PLE, QSA indexer, DeltaNet, gated attention, MoE +
        // shared expert, LM head (no `output_norm`).
        arch::QWEN4EXP => {
            add(&["attn_qkv", "attn_gate", "ssm_alpha", "ssm_beta", "ssm_out"]);
            add(&["attn_qkv_gate", "ssm_beta_alpha"]);
            add(&[
                "hc_attn_down",
                "hc_attn_up",
                "hc_attn_inject",
                "hc_attn_down_inject",
                "hc_ffn_down",
                "hc_ffn_up",
                "hc_ffn_inject",
                "hc_ffn_down_inject",
            ]);
            add(&["ple_key", "ple_value"]);
            add(&["indexer.q_proj", "indexer.k_proj"]);
            add(&["attn_q", "attn_k", "attn_v", "attn_output", "output"]);
            add(&EXPS_SCALES);
            add(&["ffn_gate_up_exps"]);
            add(&SHEXP_SCALES);
        }
        // `llama_model_deepseek4::graph` applies none (its only scale use is the NextN head), and
        // an arch without a row is one infr does not load.
        _ => {}
    }
    v
}

/// Refuse a file carrying a per-tensor `.scale` weight scale that llama.cpp applies for this
/// arch and infr does not (see [`applied_weight_scales`] for which ones apply where). The
/// converter writes them for NVFP4 (ModelOpt) checkpoints whose second-level scale is not 1.
/// infr applies only the two the dual-FFN gemma4 block consumes (`dual_moe`): the router input
/// scale `ffn_gate_inp.scale` and the per-expert `ffn_down_exps.scale`. A scale the reference
/// IGNORES for this arch loads exactly as it always did — ignoring it is what the reference does.
///
/// `.input_scale` (an activation-quantization scale) is never refused: llama.cpp loads it but no
/// graph reads it.
pub(super) fn refuse_unapplied_weight_scales(g: &Gguf, arch: &str, dual_moe: bool) -> Result<()> {
    let reference = applied_weight_scales(arch);
    let projection = |name: &str| -> Option<String> {
        let stem = name.strip_suffix(".scale")?;
        if stem == "output" {
            return Some(stem.to_string());
        }
        let (layer, proj) = stem.strip_prefix("blk.")?.split_once('.')?;
        layer.parse::<usize>().ok()?;
        Some(proj.to_string())
    };
    let infr_applies = |proj: &str| dual_moe && matches!(proj, "ffn_gate_inp" | "ffn_down_exps");
    let unapplied: Vec<&str> = g
        .tensors()
        .iter()
        .map(|t| t.name.as_str())
        .filter(|name| {
            projection(name).is_some_and(|p| reference.contains(&p.as_str()) && !infr_applies(&p))
        })
        .collect();
    if let Some(first) = unapplied.first() {
        bail!(
            "{first}: this {arch} model carries per-tensor weight scales ({} `.scale` tensors) \
             that llama.cpp multiplies into their matmuls and infr does not apply — it would run \
             with those weights off by their scale",
            unapplied.len()
        );
    }
    Ok(())
}

/// The archs whose llama.cpp builder loads q/k/v through `create_tensor_qkv` and projects them
/// through `build_qkv` on the attention path infr runs for them: the loader takes
/// `attn_q.bias` / `attn_k.bias` / `attn_v.bias` as optional, and `build_qkv` adds each one the
/// file carries, whatever the arch. Qwen2/2.5 are the files that ship them.
const QKV_BIAS_ARCHS: [&str; 50] = [
    crate::arch::LLAMA,
    crate::arch::MISTRAL3,
    crate::arch::LLAMA4,
    crate::arch::QWEN2,
    crate::arch::QWEN2VL,
    crate::arch::QWEN3,
    crate::arch::QWEN3_MOE,
    crate::arch::QWEN3VL,
    crate::arch::QWEN3VLMOE,
    crate::arch::QWEN3TTS,
    crate::arch::GEMMA3,
    crate::arch::DEEPSEEK,
    crate::arch::DEEPSEEK2_OCR,
    crate::arch::SMOLLM3,
    crate::arch::ERNIE4_5,
    crate::arch::PADDLEOCR,
    crate::arch::ERNIE4_5_MOE,
    crate::arch::LFM2,
    crate::arch::LFM2MOE,
    crate::arch::GPT_OSS,
    crate::arch::MINIMAX_M2,
    crate::arch::MINIMAX_M3,
    crate::arch::SEED_OSS,
    crate::arch::HUNYUAN_DENSE,
    crate::arch::HUNYUAN_MOE,
    crate::arch::HUNYUAN_VL,
    crate::arch::HY_V3,
    crate::arch::MIMO2,
    crate::arch::STEP35,
    crate::arch::NEMOTRON_H,
    crate::arch::NEMOTRON_H_MOE,
    crate::arch::FALCON_H1,
    crate::arch::GRANITE_HYBRID,
    crate::arch::COHERE2,
    crate::arch::COHERE2MOE,
    crate::arch::DOTS1,
    crate::arch::MINICPM5_MOE,
    crate::arch::AFMOE,
    crate::arch::MELLUM,
    crate::arch::APERTUS,
    crate::arch::NOMIC_BERT,
    crate::arch::NOMIC_BERT_MOE,
    crate::arch::GEMMA_EMBEDDING,
    crate::arch::LLAMA_EMBED,
    crate::arch::JINA_BERT_V2,
    crate::arch::JINA_BERT_V3,
    crate::arch::DREAM,
    crate::arch::LLADA,
    crate::arch::LLADA_MOE,
    crate::arch::KOKORO,
];

pub(super) fn attn_output_biases(g: &Gguf, arch: &str, n_layer: usize) -> Result<bool> {
    use crate::arch;
    if arch == arch::GPT_OSS {
        // gpt-oss requires one on every layer (`gpt_oss_tensors` names a missing one).
        return Ok(true);
    }
    if arch != arch::MISTRAL3 {
        return Ok(false);
    }
    let has = |l: usize| {
        g.tensors()
            .iter()
            .any(|t| t.name == format!("blk.{l}.attn_output.bias"))
    };
    let present: Vec<usize> = (0..n_layer).filter(|&l| has(l)).collect();
    if present.is_empty() {
        return Ok(false);
    }
    let missing: Vec<usize> = (0..n_layer).filter(|&l| !has(l)).collect();
    if let Some(l) = missing.first() {
        bail!(
            "blk.{l}.attn_output.bias is missing while blk.{}.attn_output.bias is present: infr \
             adds the attention output bias only when every layer carries one ({} of {} found)",
            present[0],
            present.len(),
            n_layer
        );
    }
    Ok(true)
}

/// Whether this file's attention layers carry q/k/v projection biases that infr must add
/// (`Config::qkv_bias`). For a [`QKV_BIAS_ARCHS`] arch that is decided by the tensors, as the
/// reference decides it: all three on every layer turns the bias path on, none leaves it off, and
/// anything in between — which the reference would apply bias by bias and layer by layer, and
/// infr's single flag cannot — is refused naming the first missing tensor. qwen35/qwen35moe also
/// build through `build_qkv`, but infr's gated-Q attention takes no bias, so a file carrying one
/// is refused. The other archs' builders never load these tensors, so they are left unread as the
/// reference leaves them.
pub(super) fn qkv_projection_biases(
    g: &Gguf,
    arch: &str,
    n_layer: usize,
    attn_mask: Option<&[bool]>,
) -> Result<bool> {
    const BIASES: [&str; 3] = ["attn_q.bias", "attn_k.bias", "attn_v.bias"];
    let names: std::collections::HashSet<&str> =
        g.tensors().iter().map(|t| t.name.as_str()).collect();
    if matches!(
        arch,
        crate::arch::NOMIC_BERT
            | crate::arch::NOMIC_BERT_MOE
            | crate::arch::GEMMA_EMBEDDING
            | crate::arch::LLAMA_EMBED
            | crate::arch::JINA_BERT_V2
            | crate::arch::JINA_BERT_V3
            | crate::arch::DREAM
            | crate::arch::LLADA
            | crate::arch::LLADA_MOE
            | crate::arch::MOSHI
            | crate::arch::POCKETTTS
            | crate::arch::KOKORO
    ) {
        let mut any_qkv_b = Vec::new();
        let mut missing_qkv_b = Vec::new();
        let mut any_split = Vec::new();
        let mut missing_split = Vec::new();
        let check_layers = if arch == crate::arch::KOKORO {
            1
        } else {
            n_layer
        };
        for l in 0..check_layers {
            let qkv_b = format!("blk.{l}.attn_qkv.bias");
            let has_qkv = names.contains(qkv_b.as_str());
            let split_names = BIASES.map(|b| format!("blk.{l}.{b}"));
            let split_present: Vec<_> = split_names
                .iter()
                .filter(|n| names.contains(n.as_str()))
                .cloned()
                .collect();
            if has_qkv && !split_present.is_empty() {
                bail!(
                    "{qkv_b} cannot appear beside split {} on layer {l}",
                    split_present[0]
                );
            }
            if has_qkv {
                any_qkv_b.push(qkv_b);
            } else {
                missing_qkv_b.push(qkv_b);
            }
            for s in split_names {
                if names.contains(s.as_str()) {
                    any_split.push(s);
                } else {
                    missing_split.push(s);
                }
            }
        }
        if !any_qkv_b.is_empty() && !any_split.is_empty() {
            bail!(
                "{} cannot be mixed with {} across layers",
                any_qkv_b[0],
                any_split[0]
            );
        }
        if !any_qkv_b.is_empty() {
            if let Some(first) = missing_qkv_b.first() {
                bail!(
                    "{first} is missing while {} is present: infr adds qkv biases only when every layer carries one ({} of {} found)",
                    any_qkv_b[0],
                    any_qkv_b.len(),
                    n_layer
                );
            }
            return Ok(true);
        }
        if !any_split.is_empty() {
            if let Some(first) = missing_split.first() {
                bail!(
                    "{first} is missing while {} is present: infr adds q/k/v projection biases only when every layer carries all three ({} of {} found)",
                    any_split[0],
                    any_split.len(),
                    any_split.len() + missing_split.len()
                );
            }
            return Ok(true);
        }
        return Ok(false);
    }
    let wanted = (0..n_layer)
        .filter(|&l| attn_mask.is_none_or(|m| m.get(l).copied().unwrap_or(false)))
        .flat_map(|l| BIASES.map(|b| format!("blk.{l}.{b}")));
    let (present, missing): (Vec<String>, Vec<String>) =
        wanted.partition(|n| names.contains(n.as_str()));
    if present.is_empty() {
        return Ok(false);
    }
    if !QKV_BIAS_ARCHS.contains(&arch) {
        if matches!(
            arch,
            crate::arch::QWEN35
                | crate::arch::QWEN35_MOE
                | crate::arch::QWEN3NEXT
                | crate::arch::QWEN4EXP
        ) {
            bail!(
                "{}: this {arch} model carries attention projection biases, which llama.cpp \
                 adds and infr's {arch} attention does not",
                present[0]
            );
        }
        return Ok(false);
    }
    if let Some(first) = missing.first() {
        bail!(
            "{first} is missing while {} is present: infr adds q/k/v projection biases only when \
             every layer carries all three ({} of {} found)",
            present[0],
            present.len(),
            present.len() + missing.len()
        );
    }
    Ok(true)
}

/// What `Config::from_gguf` reads of the rope for this file, for [`refuse_unapplied_rope`].
pub(super) struct RopeReads {
    pub(super) deepseek2: bool,
    pub(super) deepseek4: bool,
    pub(super) gemma4: bool,
    pub(super) step35: bool,
    pub(super) qwen35: bool,
    /// The file declares YaRN on an arch that applies it on the generic path (`Yarn::declared`).
    pub(super) yarn: bool,
    /// The file declares `linear` scaling on an arch that applies it (`gemma3_linear_factor`).
    pub(super) linear: bool,
    /// The attention head width, which the YaRN score gain assumes the rope covers.
    pub(super) head_dim: usize,
    /// infr reads `rope.freq_base_swa` (`Config::swa_rope_theta`).
    pub(super) swa_base: bool,
}

/// Refuse a file whose rope differs from plain RoPE in a way llama.cpp applies and infr does not
/// for this arch (docs/config.md): running it would drift from the reference at
/// every position, silently. What llama.cpp reads, and so what is checked here:
///
/// - **A scaling type and factor** (`load_hparams`): an absent `rope.scaling.type` is `linear`;
///   an absent or zero factor (`rope.scaling.factor`, else the older `rope.scale_linear`) is no
///   scaling, as is a factor of 1 and the type `none`. Anything else scales. infr applies it on
///   deepseek2 / mistral4 / deepseek32 and qwen2 / qwen3 / qwen3moe / gpt-oss / mistral3 for
///   `yarn` (the last five through `Yarn::declared`, whose rope must cover the whole head) and on
///   deepseek4 (whose branch above checks the type itself) and for `linear` on gemma3
///   (`gemma3_linear_factor`: its global layers), and nowhere else: `linear` on any other arch and
///   `yarn` on any other arch are refused.
/// - **`longrope`**, and the LongRoPE factor tensors `rope_factors_long` / `rope_factors_short`
///   (`get_rope_factors` hands them to `ggml_rope_ext`), on any arch. A type llama.cpp does not
///   know is refused too, as llama.cpp asserts on one.
/// - **`rope.scaling.attn_factor`** other than 1, which multiplies every rope's cos and sin
///   (`cparams.yarn_attn_factor`). The deepseek2 path and the generic YaRN path apply it;
///   deepseek4's reference does not read it.
/// - **`rope.dimension_count_swa`** other than the rope dimension: `get_rope_params` ropes the
///   sliding-window layers over it, and infr reads it only for gemma4.
/// - **`rope.freq_base_swa`** other than `rope.freq_base` on an arch whose llama.cpp loader reads
///   it (gemma3, gemma4, lfm3, llama4: the chunked layers' base) where infr does not
///   (`Config::swa_rope_theta` reads it for lfm3 and for gemma's sliding-window files).
/// - **qwen35 / qwen35moe `rope.dimension_sections`** that leave a rotary pair to the fourth
///   stream: llama.cpp ropes them as interleaved M-RoPE with the text positions `(p, p, p, 0)`,
///   so such a pair is never rotated, where infr rotates every pair (see
///   [`imrope_unrotated_pair`]). The key itself is required and holds integers, as llama.cpp
///   reads it ([`qwen35_rope_sections`]).
/// - **A `rope.scaling.type` that is not a string**: llama.cpp's typed `get_key` throws on it.
///
/// `rope_freqs.weight` is applied wherever llama.cpp applies it (`Config::rope_freq_factors`), and
/// `rope.scaling.alpha`, which only other archs' loaders read, cannot change these archs' math.
/// The `yarn_*` keys are not checked here: what each path reads of them is `ArchCtx::rope_scaling`'s
/// (the ramp corners and the extrapolation and attention factors of a `mistral4` file, not those
/// of a `deepseek*` one; a `mistral3` file's are checked by `check_mistral3` too).
pub(super) fn refuse_unapplied_rope(
    g: &Gguf,
    arch: &str,
    reads: RopeReads,
    rope_dim: usize,
    rope_theta: f32,
) -> Result<()> {
    let RopeReads {
        deepseek2,
        deepseek4,
        gemma4,
        step35,
        qwen35,
        yarn,
        linear,
        head_dim,
        swa_base,
    } = reads;
    let mk = |k: &str| format!("{arch}.{k}");
    let type_key = mk("rope.scaling.type");
    if let Some(v) = g.metadata().get(&type_key).filter(|v| v.as_str().is_none()) {
        bail!(
            "{type_key} is {}, not a string: llama.cpp refuses a mistyped key",
            meta_value_kind(v)
        );
    }
    if let Some(t) = g.tensors().iter().find(|t| {
        t.name.starts_with("rope_factors_long") || t.name.starts_with("rope_factors_short")
    }) {
        bail!(
            "{}: this {arch} model carries LongRoPE factors (`rope_factors_long` / \
             `rope_factors_short`), which llama.cpp applies to every rope and infr does not yet \
             (docs/config.md)",
            t.name
        );
    }
    if !deepseek4 {
        let declared = g.metadata().get(&type_key).and_then(MetaValue::as_str);
        let ty = declared.unwrap_or("linear");
        if !matches!(ty, "none" | "linear" | "yarn" | "longrope") {
            bail!(
                "{type_key} = {ty:?} is not a rope scaling type llama.cpp knows (none, linear, \
                 yarn, longrope)"
            );
        }
        if ty == "longrope" {
            bail!(
                "{arch}: the file declares rope scaling \"longrope\", which infr does not apply \
                 (docs/config.md)"
            );
        }
        let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
            Some(f) => Some(f),
            None => meta_f64(g, &mk("rope.scale_linear"))?,
        }
        .filter(|&f| ty != "none" && f != 0.0 && f != 1.0);
        let applied = (deepseek2 && ty == "yarn") || yarn || linear;
        if let Some(factor) = factor.filter(|_| !applied) {
            bail!(
                "{arch}: the file declares rope scaling {ty:?} with factor {factor}, which infr \
                 does not apply to this arch yet (docs/config.md); on plain RoPE its \
                 output would drift from llama.cpp's, so it is refused"
            );
        }
    }
    let ext_key = mk("rope.scaling.yarn_ext_factor");
    if let Some(v) = meta_f64(g, &ext_key)?.filter(|&v| linear && v > 0.0) {
        bail!(
            "{ext_key} = {v} on a {arch} model with `linear` scaling: llama.cpp then ramps the \
             angles and scales their magnitude as YaRN does, which infr applies only to a \
             `yarn` file (docs/config.md)"
        );
    }
    let yarn_attn_key = mk("rope.scaling.yarn_attn_factor");
    if let Some(v) = meta_f64(g, &yarn_attn_key)?.filter(|&v| linear && v != 1.0) {
        bail!(
            "{yarn_attn_key} = {v} on a {arch} model with `linear` scaling: llama.cpp scales \
             every rope's cos and sin by it even without a ramp, which infr applies only to a \
             `yarn` file (docs/config.md)"
        );
    }
    if yarn && rope_dim != head_dim {
        bail!(
            "{arch}: the file declares YaRN with a rope of {rope_dim} dims over heads of \
             {head_dim}; infr applies YaRN's magnitude through the attention score, which is \
             exact only when the rope covers the whole head (docs/config.md)"
        );
    }
    let attn_key = mk("rope.scaling.attn_factor");
    if let Some(v) =
        meta_f64(g, &attn_key)?.filter(|&v| v != 1.0 && !deepseek2 && !deepseek4 && !yarn)
    {
        bail!(
            "{attn_key} = {v}: llama.cpp scales every rope's cos and sin by it, which infr does \
             not apply to {arch} yet (docs/config.md)"
        );
    }
    let swa_key = mk("rope.dimension_count_swa");
    if let Some(v) = meta_u64(g, &swa_key)?.filter(|&v| {
        !gemma4 && arch != crate::arch::GEMMA4_ASSISTANT && !step35 && v != rope_dim as u64
    }) {
        bail!(
            "{swa_key} = {v} differs from the rope dimension {rope_dim}: llama.cpp ropes the \
             sliding-window layers over it, and infr reads it only for gemma4 and step35 \
             (docs/config.md)"
        );
    }
    let reference_reads_swa_base = matches!(
        arch,
        crate::arch::GEMMA3
            | crate::arch::GEMMA3N
            | crate::arch::GEMMA4
            | crate::arch::GEMMA4_ASSISTANT
            | crate::arch::GEMMA_EMBEDDING
            | crate::arch::GEMMA_EMBEDDING2
            | crate::arch::LFM3
            | crate::arch::LLAMA4
            | crate::arch::MIMO2
            | crate::arch::STEP35
            | crate::arch::AFMOE
            | crate::arch::MELLUM
            | crate::arch::DOTS3NOTE
            | crate::arch::MODERN_BERT
    );
    let base_key = mk("rope.freq_base_swa");
    if let Some(v) = meta_f64(g, &base_key)?
        .filter(|&v| reference_reads_swa_base && !swa_base && v as f32 != rope_theta)
    {
        bail!(
            "{base_key} = {v} differs from {} = {rope_theta}: llama.cpp ropes this {arch} \
             model's sliding-window or chunked layers at that base, and infr does not read it \
             (docs/config.md)",
            mk("rope.freq_base")
        );
    }
    if qwen35 {
        let sections = qwen35_rope_sections(g, arch)?;
        if let Some(pair) = imrope_unrotated_pair(sections, rope_dim / 2) {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream, \
                 which llama.cpp never rotates for text and infr does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    if arch == crate::arch::QWEN2VL || arch == crate::arch::PADDLEOCR {
        let sections = parse_mrope_sections(g, arch, arch == crate::arch::QWEN2VL)?;
        if let Some(pair) = mrope_unrotated_pair(sections, rope_dim / 2) {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream \
                 (or all zero active sections), which llama.cpp never rotates for text and infr \
                 does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    if arch == crate::arch::HUNYUAN_VL {
        let sections = parse_mrope_sections(g, arch, false)?;
        if sections[0] > 0
            && sections[1] > 0
            && let Some(pair) = mrope_unrotated_pair(sections, rope_dim / 2)
        {
            bail!(
                "{} = {sections:?} leaves rotary pair {pair} of {} to the fourth M-RoPE stream, \
                 which llama.cpp never rotates for text and infr does (docs/config.md)",
                mk("rope.dimension_sections"),
                rope_dim / 2
            );
        }
    }
    Ok(())
}
