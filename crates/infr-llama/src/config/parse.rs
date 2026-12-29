//! [`Config`] from a GGUF: the loader's entry points, and [`ArchCtx`], what the parse's readers
//! share.

mod gguf;
mod layout;

use super::Config;
use super::dimensions::{model_number, positive_model_dimension};
use crate::{meta_f64, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::config::RopeCfg;
use infr_gguf::Gguf;

/// The `<arch>.context_length` a GGUF declares: the model's trained context, 8192 when the file
/// names none. The one reading both [`Config::from_gguf`] (`n_ctx_train`) and
/// [`trained_context`] use.
fn declared_context_length(g: &Gguf, arch: &str) -> Result<usize> {
    let key = format!("{arch}.context_length");
    model_number(&key, meta_u64(g, &key)?.unwrap_or(8192))
}

/// The trained context length of the GGUF (or HF model directory) at `path`, as
/// `Config::n_ctx_train` reads it, without building the rest of the configuration.
pub fn trained_context(path: &std::path::Path) -> Result<usize> {
    let g = Gguf::open(path)?;
    let arch = g
        .metadata()
        .str("general.architecture")
        .unwrap_or("")
        .to_string();
    declared_context_length(&g, &arch)
}

/// Whether `arch` normalizes Q and K with learned weights ([`Config::qk_norm`]); an
/// architecture infr does not load is refused here.
fn arch_qk_norm(arch: &str) -> Result<bool> {
    Ok(match arch {
        // llama4 has no LEARNED q/k-norm weights; its weightless per-head L2-norm on Q/K is
        // applied AFTER rope (see [`Config::kq_l2norm`]), not via the qwen3-style QkNormRope.
        // bitnet (BitNet b1.58) is the llama skeleton + SubLN (two extra RMSNorms, gated by
        // [`Config::sub_norm`]) — no learned q/k-norm, like llama/qwen2.
        crate::arch::LLAMA
        | crate::arch::MISTRAL3
        | crate::arch::LLAMA4
        | crate::arch::QWEN2
        | crate::arch::DEEPSEEK
        | crate::arch::DEEPSEEK2
        | crate::arch::MISTRAL4
        | crate::arch::DEEPSEEK32
        | crate::arch::DEEPSEEK4
        | crate::arch::DEEPSEEK41
        | crate::arch::BITNET
        | crate::arch::BITNET_B158
        | crate::arch::SMOLLM3
        | crate::arch::ERNIE4_5
        | crate::arch::ERNIE4_5_MOE
        | crate::arch::GPT_OSS
        | crate::arch::SEED_OSS
        | crate::arch::HY_V4
        | crate::arch::HY_V4_FLASH
        | crate::arch::MIMO2
        | crate::arch::GLM_DSA
        | crate::arch::GLM5_NEXT
        | crate::arch::MISTRAL_LARGE4
        | crate::arch::KIMI_LINEAR
        | crate::arch::KIMI_K3
        | crate::arch::KIMI_K31
        | crate::arch::NEMOTRON_H
        | crate::arch::NEMOTRON_H_MOE
        | crate::arch::FALCON_H1
        | crate::arch::GRANITE_HYBRID
        | crate::arch::COHERE2
        | crate::arch::COHERE2MOE
        | crate::arch::BAILINGMOE3
        | crate::arch::DOTS3NOTE
        | crate::arch::MINICPM5_MOE
        | crate::arch::NOMIC_BERT
        | crate::arch::NOMIC_BERT_MOE
        | crate::arch::LLAMA_EMBED
        | crate::arch::MODERN_BERT
        | crate::arch::JINA_BERT_V3
        | crate::arch::DREAM
        | crate::arch::LLADA
        | crate::arch::EAGLE3
        | crate::arch::QWEN2VL
        | crate::arch::PADDLEOCR
        | crate::arch::DEEPSEEK2_OCR
        | crate::arch::MOSHI
        | crate::arch::POCKETTTS
        | crate::arch::KOKORO => false,
        crate::arch::QWEN3
        | crate::arch::QWEN3_MOE
        | crate::arch::QWEN3VL
        | crate::arch::QWEN3VLMOE
        | crate::arch::QWEN3TTS
        | crate::arch::GEMMA3
        | crate::arch::GEMMA3N
        | crate::arch::GEMMA4
        | crate::arch::DIFFUSION_GEMMA
        | crate::arch::GEMMA_EMBEDDING
        | crate::arch::GEMMA_EMBEDDING2
        | crate::arch::LLADA_MOE
        | crate::arch::DFLASH
        | crate::arch::GEMMA4_ASSISTANT
        | crate::arch::LFM2
        | crate::arch::LFM2MOE
        | crate::arch::LFM3
        | crate::arch::MINIMAX_M2
        | crate::arch::MINIMAX_M3
        | crate::arch::HUNYUAN_DENSE
        | crate::arch::HUNYUAN_MOE
        | crate::arch::HUNYUAN_VL
        | crate::arch::HY_V3
        | crate::arch::STEP35
        | crate::arch::PLAMO2
        | crate::arch::BAILINGMOE2
        | crate::arch::DOTS1
        | crate::arch::AFMOE
        | crate::arch::MELLUM
        | crate::arch::APERTUS
        | crate::arch::JINA_BERT_V2
        | crate::arch::ZONOS3 => true,
        // qwen35's full-attention layers are qk-normed like qwen3/gemma (see `docs/models/qwen35.md`).
        // Kept as its own match arm (rather than folded into `arch::TRANSFORMER` above) because
        // `qwen35` gates a handful of qwen35-only fields; the error message renders both lists so
        // the supported set can't drift from the match arms above. `QWEN35_MOE` (Qwen3.6 MoE)
        // shares the exact same attention/qk-norm shape as dense `QWEN35` — only its FFN differs
        // (see [`Config::moe`] and [`Config::shexp_ff`]).
        crate::arch::QWEN35
        | crate::arch::QWEN35_MOE
        | crate::arch::QWEN3NEXT
        | crate::arch::QWEN4EXP => true,
        other => bail!(
            "infr-llama supports architecture={} (plus {}|{}|{}|{}), got {other:?}",
            crate::arch::TRANSFORMER.join("|"),
            crate::arch::QWEN35,
            crate::arch::QWEN35_MOE,
            crate::arch::QWEN3NEXT,
            crate::arch::QWEN4EXP,
        ),
    })
}

/// A file's blocks: `total` is `{arch}.block_count`, of which the leading `trunk` blocks are the
/// model's layers and the trailing `nextn` blocks are NextN ([`Config::n_layer_nextn`]).
#[derive(Clone, Copy)]
pub(super) struct BlockCounts {
    pub(super) total: usize,
    pub(super) trunk: usize,
    pub(super) nextn: usize,
}

/// What [`Config::from_gguf`]'s readers share: the file, its architecture and the flags the
/// architecture sets.
#[derive(Clone, Copy)]
pub(super) struct ArchCtx<'a> {
    pub(super) g: &'a Gguf,
    pub(super) arch: &'a str,
    pub(super) deepseek: bool,
    pub(super) deepseek32: bool,
    pub(super) deepseek2: bool,
    pub(super) deepseek4: bool,
    pub(super) deepseek41: bool,
    pub(super) glm_dsa: bool,
    pub(super) glm5_next: bool,
    pub(super) mistral_large4: bool,
    pub(super) llama4: bool,
    pub(super) smollm3: bool,
    pub(super) ernie4_5_moe: bool,
    pub(super) diffusion_gemma: bool,
    pub(super) gemma3n: bool,
    pub(super) gemma4: bool,
    pub(super) gemma: bool,
    pub(super) gemma4_moe: bool,
    pub(super) qwen35_moe: bool,
    pub(super) qwen35: bool,
    pub(super) qwen3next: bool,
    pub(super) qwen4exp: bool,
    pub(super) qwen3vl_moe: bool,
    pub(super) qwen3vl: bool,
    pub(super) qwen3tts: bool,
    pub(super) lfm2: bool,
    pub(super) lfm2_moe: bool,
    pub(super) lfm3: bool,
    pub(super) gpt_oss: bool,
    pub(super) minimax_m2: bool,
    pub(super) minimax_m3: bool,
    pub(super) seed_oss: bool,
    pub(super) hunyuan_dense: bool,
    pub(super) hunyuan_moe: bool,
    pub(super) hunyuan_vl: bool,
    pub(super) hy_v3: bool,
    pub(super) hy_v4: bool,
    pub(super) hy_v4_flash: bool,
    pub(super) kimi_linear: bool,
    pub(super) kimi_k3: bool,
    pub(super) kimi_k31: bool,
    pub(super) mimo2: bool,
    pub(super) step35: bool,
    pub(super) nemotron_h: bool,
    pub(super) falcon_h1: bool,
    pub(super) granite_hybrid: bool,
    pub(super) plamo2: bool,
    pub(super) cohere2: bool,
    pub(super) cohere2_moe: bool,
    pub(super) bailingmoe2: bool,
    pub(super) bailingmoe3: bool,
    pub(super) dots1: bool,
    pub(super) dots3note: bool,
    pub(super) minicpm5_moe: bool,
    pub(super) afmoe: bool,
    pub(super) mellum: bool,
    pub(super) apertus: bool,
    pub(super) nomic_bert: bool,
    pub(super) nomic_bert_moe: bool,
    pub(super) gemma_embedding: bool,
    pub(super) gemma_embedding2: bool,
    pub(super) llama_embed: bool,
    pub(super) modern_bert: bool,
    pub(super) jina_bert_v2: bool,
    pub(super) jina_bert_v3: bool,
    pub(super) dream: bool,
    pub(super) llada: bool,
    pub(super) llada_moe: bool,
    pub(super) eagle3: bool,
    pub(super) dflash: bool,
    pub(super) gemma4_assistant: bool,
    pub(super) mistral3: bool,
    pub(super) qwen2vl: bool,
    pub(super) paddleocr: bool,
    pub(super) deepseek2_ocr: bool,
    pub(super) moshi: bool,
    pub(super) pockettts: bool,
    pub(super) zonos3: bool,
    pub(super) kokoro: bool,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl<'a> ArchCtx<'a> {
    fn new(g: &'a Gguf, arch: &'a str) -> Result<Self> {
        // DeepSeek V1: the llama skeleton (NORM/interleaved rope, no bias, no qk-norm) plus a
        // softmax-gated MoE (no top-k renormalization, shared expert summed in plain). See
        // docs/models/deepseek.md § Stage 1. All the divergent semantics are HARDCODED in the reference
        // loader (`src/models/deepseek.cpp`), not metadata-driven.
        let deepseek = arch == crate::arch::DEEPSEEK;
        // DeepSeek V3.2 IS deepseek2 plus the lightning indexer: the same absorbed MLA, the same
        // one-compressed-row KV geometry, the same group-limited MoE with router bias, the same
        // dense-lead threshold and the same YaRN. Mistral Small 4 (`mistral4`) is the same alias:
        // llama.cpp's `llama_model_mistral4` subclasses `llama_model_deepseek2` and reuses its
        // loaders and graph, with only `mistral4.*` metadata keys. So `deepseek2` — which is what
        // every one of those gates reads, here and in `seam` — widens to cover both, exactly as
        // `gemma4` widens over `diffusion-gemma` and `qwen35` over `qwen35moe` below. `deepseek32`
        // alone gates the parts that genuinely differ (mandatory MLA / q_lora_rank /
        // expert_gating_func, the indexer).
        let deepseek32 = arch == crate::arch::DEEPSEEK32;
        let glm_dsa = arch == crate::arch::GLM_DSA;
        let glm5_next = arch == crate::arch::GLM5_NEXT;
        let mistral_large4 = arch == crate::arch::MISTRAL_LARGE4;
        let deepseek2 = arch == crate::arch::DEEPSEEK2
            || arch == crate::arch::MISTRAL4
            || deepseek32
            || glm_dsa
            || mistral_large4;
        // DeepSeek V4 does NOT widen `deepseek2`, and that is the whole point: V4 is not MLA. It
        // has no `kv_lora_rank`, no `wk_b`/`wv_b` and no compressed-KV row, so every `deepseek2`
        // gate — the MLA mixer, `kv_row_elems`' 576-wide row, the f16-only cache, the group-limited
        // router — is wrong for it. Sharing is limited to the MoE block, the shared expert, the
        // Q-LoRA projection and generic plumbing, each of which is picked up by name below.
        let deepseek41 = arch == crate::arch::DEEPSEEK41;
        let deepseek4 = arch == crate::arch::DEEPSEEK4 || deepseek41;
        // llama4 (Scout etc.): shares the llama attention skeleton (NORM/interleaved rope, no bias,
        // converter-permuted q/k) but adds a 16-expert sigmoid top-1 MoE + iRoPE (per-layer NoPE) +
        // a weightless post-rope Q/K L2-norm. All the divergent semantics are HARDCODED for `llama4`
        // in the reference loader (`models/llama4.cpp`), not metadata-driven.
        let llama4 = arch == crate::arch::LLAMA4;
        // smollm3 is the llama block with a hardcoded NoPE step and nothing else (see
        // `arch::SMOLLM3`), so it gates only `no_rope_step` below; every llama4 gate stays off.
        let smollm3 = arch == crate::arch::SMOLLM3;
        // ernie4_5-moe is the dense ernie4_5 (llama) block with an FFN swapped in on its MoE
        // layers; it gates only the MoE parses below (`moe`, `n_layer_dense_lead`,
        // `moe_interleave_step`, `shexp_ff`, `optional_router_bias`).
        let ernie4_5_moe = arch == crate::arch::ERNIE4_5_MOE;
        let diffusion_gemma = arch == crate::arch::DIFFUSION_GEMMA;
        let gemma3n = arch == crate::arch::GEMMA3N;
        let gemma_embedding = arch == crate::arch::GEMMA_EMBEDDING;
        let gemma_embedding2 = arch == crate::arch::GEMMA_EMBEDDING2;
        let llama_embed = arch == crate::arch::LLAMA_EMBED;
        // diffusion-gemma and gemma-embedding2 share gemma4's backbone (heterogeneous per-layer
        // dims, V-norm, attention scale = 1.0, per-layer residual projection).
        let gemma4 = arch == crate::arch::GEMMA4 || diffusion_gemma || gemma_embedding2;
        let gemma = arch == crate::arch::GEMMA3 || gemma4 || gemma3n || gemma_embedding;
        // gemma4 MoE (26B-A4B): the same gemma4 backbone with a routed-expert FFN — structurally
        // identical to diffusion-gemma's dual FFN (dense GeGLU ∥ 128-expert MoE, fused `gate_up_exps`
        // + per-expert `down_exps` scale + router-input rmsnorm/scale, summed), minus the diffusion
        // decode. Detected by expert tensors on a plain `gemma4` arch (dense E2B/E4B carry none).
        // Gates the `FfnW::DiffusionMoe` FFN build via `dual_moe()`; every other gemma4-shared field
        // (attention, softcap, `layer_output_scale`) is unchanged.
        let gemma4_moe =
            arch == crate::arch::GEMMA4 && meta_u64(g, &format!("{arch}.expert_count"))?.is_some();
        // qwen35moe (Qwen3.6 MoE) runs the identical DeltaNet/full-attention skeleton as dense
        // qwen35 — `qwen35` gates every shared field below; `qwen35_moe` alone gates the FFN
        // shape (routed-expert bank + shared expert vs plain dense).
        let qwen35_moe = arch == crate::arch::QWEN35_MOE;
        let qwen35 = arch == crate::arch::QWEN35 || qwen35_moe;
        let qwen3next = arch == crate::arch::QWEN3NEXT;
        let qwen4exp = arch == crate::arch::QWEN4EXP;
        let qwen3vl_moe = arch == crate::arch::QWEN3VLMOE;
        let qwen3tts = arch == crate::arch::QWEN3TTS;
        let qwen3vl = arch == crate::arch::QWEN3VL || qwen3vl_moe || qwen3tts;
        // LFM2 / LFM2-MoE: gated short-convolution layers interleaved with QK-normed NEOX-RoPE
        // attention layers (no `attn_gate`, no sandwich norms, final norm `token_embd_norm.weight`).
        let lfm2_moe = arch == crate::arch::LFM2MOE;
        let lfm2 = arch == crate::arch::LFM2 || lfm2_moe;
        // LFM3 is its own skeleton (short-convolution layers between QK-normed, head-gated
        // attention layers); it gates only its own parses below and shares no other arch's flag.
        let lfm3 = arch == crate::arch::LFM3;
        // gpt-oss is the llama attention block with sinks, windows and biases of its own, and a
        // biased routed MoE (see `arch::GPT_OSS`).
        let gpt_oss = arch == crate::arch::GPT_OSS;
        // Mistral 3 is the llama block with YaRN and a query temperature (see `arch::MISTRAL3`).
        let mistral3 = arch == crate::arch::MISTRAL3;
        // MiniMax M2: GQA with full-projection QK-norm, partial NEOX RoPE, and routed-only MoE.
        let minimax_m2 = arch == crate::arch::MINIMAX_M2;
        // MiniMax M3: GQA with per-head pre-RoPE QK-norm, partial NEOX RoPE, MiniMax Sparse
        // Attention (MSA), and swigluoai leading-dense + routed/shared-expert MoE.
        let minimax_m3 = arch == crate::arch::MINIMAX_M3;
        // ByteDance Seed-OSS: dense GQA with NEOX RoPE and `post_attention_norm` pre-FFN norm.
        let seed_oss = arch == crate::arch::SEED_OSS;
        // Hunyuan Dense & Hunyuan MoE: GQA with post-RoPE per-head QK-norm, full-head NEOX RoPE.
        let hunyuan_dense = arch == crate::arch::HUNYUAN_DENSE;
        let hunyuan_moe = arch == crate::arch::HUNYUAN_MOE;
        let hunyuan_vl = arch == crate::arch::HUNYUAN_VL;
        // Tencent Hy3 / Hy-MT3: pre-RoPE Q/K RMSNorm + NEOX RoPE, leading dense + sigmoid MoE
        // with selection bias, ungated shared expert, and skipped inline NextN blocks.
        let hy_v3 = arch == crate::arch::HY_V3;
        // Tencent Hy4: iHC, gated MLA with sinks, NORM RoPE, optional DSA indexer, dense lead + MoE.
        let hy_v4 = arch == crate::arch::HY_V4;
        let hy_v4_flash = arch == crate::arch::HY_V4_FLASH;
        let kimi_linear = arch == crate::arch::KIMI_LINEAR;
        let kimi_k31 = arch == crate::arch::KIMI_K31;
        let kimi_k3 = arch == crate::arch::KIMI_K3 || kimi_k31;
        // Xiaomi MiMo-V2: alternating SWA/full GQA, partial NEOX RoPE, optional sinks, value scale,
        // dense/sigmoid-MoE layers, and skipped trailing NextN blocks.
        let mimo2 = arch == crate::arch::MIMO2;
        let step35 = arch == crate::arch::STEP35;
        let nemotron_h = arch == crate::arch::NEMOTRON_H || arch == crate::arch::NEMOTRON_H_MOE;
        let falcon_h1 = arch == crate::arch::FALCON_H1;
        let granite_hybrid = arch == crate::arch::GRANITE_HYBRID;
        let plamo2 = arch == crate::arch::PLAMO2;
        let cohere2_moe = arch == crate::arch::COHERE2MOE;
        let cohere2 = arch == crate::arch::COHERE2 || cohere2_moe;
        let bailingmoe2 = arch == crate::arch::BAILINGMOE2;
        let bailingmoe3 = arch == crate::arch::BAILINGMOE3;
        let dots1 = arch == crate::arch::DOTS1;
        let dots3note = arch == crate::arch::DOTS3NOTE;
        let minicpm5_moe = arch == crate::arch::MINICPM5_MOE;
        let afmoe = arch == crate::arch::AFMOE;
        let mellum = arch == crate::arch::MELLUM;
        let apertus = arch == crate::arch::APERTUS;
        let nomic_bert_moe = arch == crate::arch::NOMIC_BERT_MOE;
        let nomic_bert = nomic_bert_moe || arch == crate::arch::NOMIC_BERT;
        let modern_bert = arch == crate::arch::MODERN_BERT;
        let jina_bert_v2 = arch == crate::arch::JINA_BERT_V2;
        let jina_bert_v3 = arch == crate::arch::JINA_BERT_V3;
        let dream = arch == crate::arch::DREAM;
        let llada = arch == crate::arch::LLADA;
        let llada_moe = arch == crate::arch::LLADA_MOE;
        let eagle3 = arch == crate::arch::EAGLE3;
        let dflash = arch == crate::arch::DFLASH;
        let gemma4_assistant = arch == crate::arch::GEMMA4_ASSISTANT;
        let qwen2vl = arch == crate::arch::QWEN2VL;
        let paddleocr = arch == crate::arch::PADDLEOCR;
        let deepseek2_ocr = arch == crate::arch::DEEPSEEK2_OCR;
        let moshi = arch == crate::arch::MOSHI;
        let pockettts = arch == crate::arch::POCKETTTS;
        let zonos3 = arch == crate::arch::ZONOS3;
        let kokoro = arch == crate::arch::KOKORO;
        Ok(Self {
            g,
            arch,
            deepseek,
            deepseek32,
            deepseek2,
            deepseek4,
            deepseek41,
            glm_dsa,
            glm5_next,
            mistral_large4,
            llama4,
            smollm3,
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
            qwen3vl_moe,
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
            mistral3,
            qwen2vl,
            paddleocr,
            deepseek2_ocr,
            moshi,
            pockettts,
            zonos3,
            kokoro,
        })
    }

    /// The metadata key `k` of this architecture.
    pub(super) fn mk(&self, k: &str) -> String {
        format!("{}.{k}", self.arch)
    }

    /// `{arch}.{k}` as an integer the file must carry.
    pub(super) fn req_u64(&self, k: &str) -> Result<u64> {
        let g = self.g;
        let mk = |k: &str| self.mk(k);
        let key = mk(k);
        meta_u64(g, &key)?.with_context(|| format!("{key} missing"))
    }

    /// [`ArchCtx::req_u64`] as a model dimension ([`positive_model_dimension`]).
    pub(super) fn req_dim(&self, k: &str) -> Result<usize> {
        let mk = |k: &str| self.mk(k);
        positive_model_dimension(&mk(k), self.req_u64(k)?)
    }

    /// `{arch}.{k}` as a [`model_number`], zero when the file omits it.
    pub(super) fn opt_number(&self, k: &str) -> Result<usize> {
        let key = self.mk(k);
        model_number(&key, meta_u64(self.g, &key)?.unwrap_or(0))
    }

    /// `{arch}.{k}` as a float the file must carry.
    pub(super) fn req_f32(&self, k: &str) -> Result<f32> {
        let g = self.g;
        let mk = |k: &str| self.mk(k);
        let key = mk(k);
        meta_f64(g, &key)?
            .map(|v| v as f32)
            .with_context(|| format!("{key} missing"))
    }

    /// `{arch}.{k}` as a finite positive float the file must carry.
    pub(super) fn req_pos_f32(&self, k: &str) -> Result<f32> {
        let key = self.mk(k);
        crate::meta_pos_f32(self.g, &key)?.with_context(|| format!("{key} missing"))
    }
}

/// [`Config::vocab`]: the rows of `token_embd.weight` (GGUF shape `[n_embd, vocab]`), read from
/// the tensor header, no load. On `eagle3` / `dflash` checkpoints that inherit target embeddings
/// without carrying `token_embd.weight`, falls back to `{arch}.vocab_size`,
/// `tokenizer.ggml.tokens` length, or `output.weight` when no `d2t` remapping is active.
fn token_embd_vocab(
    g: &Gguf,
    arch: &str,
    eagle3: bool,
    dflash: bool,
    draft_vocab: usize,
) -> Result<usize> {
    if let Some(t) = g.tensors().iter().find(|t| t.name == "token_embd.weight") {
        let shape = t.shape.as_slice();
        // A zero dimension makes the tensor empty, so the file's length would not bound the others.
        if shape.contains(&0) {
            bail!("token_embd.weight has shape {shape:?}: no dimension may be zero");
        }
        let rows = *shape.last().context("token_embd.weight shape")?;
        return token_rows(rows);
    }
    if eagle3 || dflash {
        if let Some(v) = meta_u64(g, &format!("{arch}.vocab_size"))? {
            return positive_model_dimension(&format!("{arch}.vocab_size"), v);
        }
        if let Some(toks) = crate::md_arr(g.metadata(), "tokenizer.ggml.tokens")?
            && !toks.is_empty()
        {
            return positive_model_dimension("tokenizer.ggml.tokens", toks.len() as u64);
        }
        if draft_vocab == 0
            && let Some(t) = g.tensors().iter().find(|t| t.name == "output.weight")
        {
            let shape = t.shape.as_slice();
            if shape.contains(&0) {
                bail!("output.weight has shape {shape:?}: no dimension may be zero");
            }
            let rows = *shape.last().context("output.weight shape")?;
            return token_rows(rows);
        }
        bail!(
            "{arch}: token_embd.weight is missing and neither {arch}.vocab_size nor tokenizer.ggml.tokens gives vocab size"
        );
    }
    bail!("token_embd.weight shape missing");
}

/// The layers whose file carries a fused `blk.{l}.ffn_gate_up_exps.weight` bank.
fn fused_exps_layers(g: &Gguf) -> std::collections::BTreeSet<usize> {
    g.tensors()
        .iter()
        .filter_map(|t| {
            t.name
                .strip_prefix("blk.")?
                .strip_suffix(".ffn_gate_up_exps.weight")?
                .parse()
                .ok()
        })
        .collect()
}

/// The vocabulary a token embedding of `rows` rows gives.
pub(super) fn token_rows(rows: usize) -> Result<usize> {
    model_number("token_embd.weight's row count", rows as u64)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// [`Config::from_gguf_with_rope`] with `rope.scaling = file`: the file's own rope, as every
    /// model loaded before run-time scaling existed.
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        Self::from_gguf_with_rope(g, &RopeCfg::default())
    }

    /// [`Config::from_gguf`] with the run-time rope scaling `rope` asks for
    /// (`Config::apply_rope_opt_in`). The loader's entry point: every model an engine
    /// configuration loads goes through here.
    pub fn from_gguf_with_rope(g: &Gguf, rope: &RopeCfg) -> Result<Self> {
        let mut cfg = Self::from_gguf_file(g)?;
        cfg.apply_rope_opt_in(g, rope)?;
        Ok(cfg)
    }
}
