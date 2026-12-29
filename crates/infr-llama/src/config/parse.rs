//! [`Config`] from a GGUF: the loader's entry points, and [`ArchCtx`], what the parse's readers
//! share.

use super::dimensions::{
    check_size_products, held_count, kv_head_count, largest_tensor_dimension, model_number,
    positive_model_dimension, size_fits,
};
use super::ernie::ernie4_5_moe_tensors;
use super::gemma::{gemma3_linear_factor, gemma4_kv_heads, periodic_swa_layer};
use super::glm_dsa::{
    glm_dsa_checks, glm_dsa_indexer_types, parse_indexer_types, parse_per_layer_bools,
};
use super::glm5_next::{
    glm5_next_checks, glm5_next_hc_keys, glm5_next_kda_gate_lower_bound, glm5_next_kpool_keys,
};
use super::gpt_oss::{check_gpt_oss_expert_groups, check_gpt_oss_yarn_bases, gpt_oss_tensors};
use super::hunyuan::{hunyuan_checks, hunyuan_dense_alpha_rope_theta};
use super::hy_v3::{hy_v3_checks, hy_v3_dense_lead, hy_v3_shared_expert_ff};
use super::hy_v4::{hy_v4_checks, hy_v4_hc_keys};
use super::hy_v4_flash::{
    check_hy_v4_flash_kv_heads, check_hy_v4_flash_mla_swa, hy_v4_flash_checks, hy_v4_flash_engram,
    hy_v4_flash_indexer_keys, hy_v4_flash_rope_sections,
};
use super::kimi_k3::{kimi_k3_checks, kimi_k3_shared_expert_ff};
use super::kimi_linear::{
    kimi_linear_checks, kimi_linear_kda_layers, kimi_linear_shared_expert_ff,
};
use super::lfm3::{lfm3_layer_kinds, lfm3_sandwich_norm};
use super::mimo2::{
    check_mimo2_moe_keys, mimo2_checks, mimo2_dense_layers, mimo2_kv_heads, mimo2_swa_pattern,
};
use super::minimax_m2::{check_minimax_m2_expert_groups, minimax_m2_checks};
use super::minimax_m3::{minimax_m3_checks, minimax_m3_indexer_keys, minimax_m3_indexer_types};
use super::mistral_large4::{
    mistral_large4_checks, mistral_large4_kv_source_map, mistral_large4_rope_pattern,
};
use super::mistral3::check_mistral3;
use super::nemotron_h::{nemotron_h_checks, nemotron_h_layout};
use super::qwen3next::qwen3next_checks;
use super::qwen4exp::qwen4exp_checks;
use super::qwen35::{check_recurrent_layers, qwen35_recurrent_block, qwen35_rope_sections};
use super::refusals::{
    RopeReads, attn_output_biases, qkv_projection_biases, refuse_unapplied_rope,
    refuse_unapplied_weight_scales,
};
use super::rope::{RopeScaling, rope_dimension_count};
use super::seed_oss::seed_oss_checks;
use super::step35::{
    step35_checks, step35_head_counts, step35_kv_heads, step35_moe_layers, step35_swa_pattern,
};
use super::{Config, LLAMA4_ATTN_CHUNK, MoeConfig, NemotronLayerRole, PoolingType};
use crate::yarn::Yarn;
use crate::{check_per_layer_len, meta_f64, meta_u64, meta_value_kind};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::config::RopeCfg;
use infr_core::loader::MetaValue;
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
        | crate::arch::NEMOTRON_H_MOE => false,
        crate::arch::QWEN3
        | crate::arch::QWEN3_MOE
        | crate::arch::GEMMA3
        | crate::arch::GEMMA4
        | crate::arch::DIFFUSION_GEMMA
        | crate::arch::LFM3
        | crate::arch::MINIMAX_M2
        | crate::arch::MINIMAX_M3
        | crate::arch::HUNYUAN_DENSE
        | crate::arch::HUNYUAN_MOE
        | crate::arch::HY_V3
        | crate::arch::STEP35 => true,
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
    pub(super) gemma4: bool,
    pub(super) gemma: bool,
    pub(super) gemma4_moe: bool,
    pub(super) qwen35_moe: bool,
    pub(super) qwen35: bool,
    pub(super) qwen3next: bool,
    pub(super) qwen4exp: bool,
    pub(super) lfm3: bool,
    pub(super) gpt_oss: bool,
    pub(super) minimax_m2: bool,
    pub(super) minimax_m3: bool,
    pub(super) seed_oss: bool,
    pub(super) hunyuan_dense: bool,
    pub(super) hunyuan_moe: bool,
    pub(super) hy_v3: bool,
    pub(super) hy_v4: bool,
    pub(super) hy_v4_flash: bool,
    pub(super) kimi_linear: bool,
    pub(super) kimi_k3: bool,
    pub(super) kimi_k31: bool,
    pub(super) mimo2: bool,
    pub(super) step35: bool,
    pub(super) nemotron_h: bool,
    pub(super) mistral3: bool,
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
        // diffusion-gemma's backbone IS gemma4's (heterogeneous per-layer dims, V-norm,
        // freq_factors, softcap) verbatim — see docs/models/diffusion-gemma.md — so it folds into the same
        // gate as every other gemma4-shared parse below. `diffusion_gemma` gates only what's
        // actually different (dual FFN, canvas/mask fields, encoder-scalar tensor name).
        let gemma4 = arch == crate::arch::GEMMA4 || diffusion_gemma;
        let gemma = arch == crate::arch::GEMMA3 || gemma4;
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
            gemma4,
            gemma,
            gemma4_moe,
            qwen35_moe,
            qwen35,
            qwen3next,
            qwen4exp,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            kimi_k31,
            mimo2,
            step35,
            nemotron_h,
            mistral3,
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

    /// The trailing NextN blocks split off the trunk, refused on an arch that does not handle
    /// the split.
    fn block_counts(&self) -> Result<BlockCounts> {
        let Self {
            g,
            arch,
            deepseek32,
            glm_dsa,
            glm5_next,
            hy_v3,
            hy_v4_flash,
            nemotron_h,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // Every block has tensors of its own, and the loader reserves lists by this count.
        let count_key = mk("block_count");
        let n_layer_all = held_count(
            &count_key,
            model_number(&count_key, meta_u64(g, &count_key)?.context("block_count")?)?,
            g.tensors().len(),
            "tensor count",
        )?;
        // MTP/NextN (Qwen3.5/3.6, issue #33 — see docs/models/mtp.md): `{arch}.nextn_predict_layers`
        // extra decoder block(s) appended AFTER the trunk — `block_count` INCLUDES them. Ported
        // from the reference loader's `hparams.n_layer_nextn`
        // (`llama.cpp/src/models/qwen35.cpp::load_arch_hparams`). The confirmed 4B MTP GGUF sets
        // `block_count=33`/`nextn_predict_layers=1`: the trunk is 32 layers and `blk.32` is the
        // MTP head — without this split, the trunk's layer count would include it and the trunk
        // layer loop (`seam.rs`'s `wload`) would misclassify `blk.32` as a gated-DeltaNet layer
        // (`(32+1) % full_attn_interval != 0`) and fail on missing `ssm_*` tensors.
        let n_layer_nextn = meta_u64(g, &mk("nextn_predict_layers"))?.unwrap_or(0) as usize;
        // The bail exists because a NextN block that is NOT split off the trunk gets fed to the
        // per-layer loop as if it were an ordinary block, and then either fails on missing tensors
        // or (worse) misreads the ones it finds. It is not "MTP is unimplemented": qwen35 splits
        // and USES the block, and `deepseek32` splits and SKIPS it, which is exactly what
        // `deepseek32.cpp::load_arch_tensors` does with its `i >= n_layer` → `TENSOR_SKIP` arm. So
        // the arch list here is "arches that handle the split", and an arch missing from it still
        // fails loudly rather than silently.
        if n_layer_nextn > 0
            && arch != crate::arch::QWEN35
            && arch != crate::arch::QWEN35_MOE
            && arch != crate::arch::QWEN3NEXT
            && arch != crate::arch::QWEN4EXP
            && arch != crate::arch::STEP35
            && !nemotron_h
            && !deepseek32
            && !glm_dsa
            && !glm5_next
            && !hy_v3
            && !hy_v4_flash
            && arch != crate::arch::MIMO2
        {
            bail!(
                "{arch}.nextn_predict_layers is only supported on arch={}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{} \
                 (MTP/NextN); got nextn_predict_layers={n_layer_nextn} on arch={arch:?}",
                crate::arch::QWEN35,
                crate::arch::QWEN35_MOE,
                crate::arch::QWEN3NEXT,
                crate::arch::QWEN4EXP,
                crate::arch::STEP35,
                crate::arch::NEMOTRON_H,
                crate::arch::NEMOTRON_H_MOE,
                crate::arch::DEEPSEEK32,
                crate::arch::GLM_DSA,
                crate::arch::GLM5_NEXT,
                crate::arch::HY_V3,
                crate::arch::HY_V4_FLASH,
                crate::arch::MIMO2,
            );
        }
        // The reference caps qwen35, qwen4exp, and glm-dsa MTP graphs at a single MTP block, while
        // infr skips trailing NextN blocks cleanly across deepseek32, glm-dsa, glm5-next, hy_v3,
        // hy_v4_flash, mimo2, step35, nemotron_h*, and qwen3next.
        if n_layer_nextn > 1
            && !deepseek32
            && !glm_dsa
            && !glm5_next
            && !hy_v3
            && !hy_v4_flash
            && !nemotron_h
            && arch != crate::arch::MIMO2
            && arch != crate::arch::STEP35
            && arch != crate::arch::QWEN3NEXT
        {
            bail!(
                "{arch} MTP: nextn_predict_layers={n_layer_nextn} > 1 not supported (the \
                 reference implementation caps at a single MTP block — see docs/models/mtp.md)",
            );
        }
        if n_layer_nextn >= n_layer_all {
            bail!(
                "{arch} NextN: nextn_predict_layers={n_layer_nextn} must be < block_count={n_layer_all}",
            );
        }
        Ok(BlockCounts {
            total: n_layer_all,
            trunk: n_layer_all - n_layer_nextn,
            nextn: n_layer_nextn,
        })
    }

    /// The FFN inner widths from `{arch}.feed_forward_length`. An array gives one width per
    /// block, NextN blocks included. A scalar, or the scratch width of an arch whose files have
    /// no dense FFN, is one value repeated over the trunk.
    fn ff_widths(&self, blocks: BlockCounts, moe_layers: &[bool]) -> Result<Vec<usize>> {
        let Self {
            g,
            qwen35_moe,
            qwen3next,
            qwen4exp,
            deepseek4,
            glm_dsa,
            glm5_next,
            mistral_large4,
            kimi_linear,
            kimi_k3,
            minimax_m2,
            minimax_m3,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            step35,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let ff_key = mk("feed_forward_length");
        Ok(match g.metadata().get(&ff_key) {
            Some(MetaValue::Arr(arr)) => {
                // `llama-model.cpp` reads it with `get_key_or_arr(.., n_layer_all)`, which throws
                // "wrong array length" unless the array has exactly `block_count` entries.
                check_per_layer_len(&ff_key, arr.len(), blocks.total)?;
                let mut widths = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let w = match v {
                        MetaValue::U64(n) => *n,
                        MetaValue::I64(n) if *n >= 0 => *n as u64,
                        MetaValue::I64(n) => {
                            bail!(
                                "{ff_key}[{i}] is negative ({n}), expected a non-negative integer"
                            )
                        }
                        other => bail!(
                            "{ff_key}[{i}] is {}, not a non-negative integer",
                            meta_value_kind(other)
                        ),
                    };
                    widths.push(model_number(&ff_key, w)?);
                }
                widths
            }
            Some(_) => {
                let ff = meta_u64(g, &ff_key)?.expect("key present");
                vec![model_number(&ff_key, ff)?; blocks.trunk]
            }
            None if qwen35_moe || qwen4exp || qwen3next => {
                // qwen35moe / qwen4exp / qwen3next carry NO dense `feed_forward_length` — every
                // layer is MoE + shared expert (`expert_shared_feed_forward_length`). `n_ff` sizes
                // shared dense-FFN-shaped scratch at the shared-expert width when present.
                vec![self.opt_number("expert_shared_feed_forward_length")?; blocks.trunk]
            }
            None if deepseek4 => {
                // V4 has no dense FFN on any layer — no dense lead, every layer routed — so its GGUF
                // need not carry `feed_forward_length` at all, and `load_arch_hparams` never reads one.
                // As for qwen35moe above, `n_ff`/`n_ff_layers` only size the dense-FFN-SHAPED scratch
                // the shared-expert branch reuses at ITS width, which for DeepSeek is
                // `expert_feed_forward_length * expert_shared_count` (see [`Config::shexp_ff`]). Both
                // keys were required by the V4 reads before this one, so neither fallback here can
                // fire.
                let n_ff_exp = self.opt_number("expert_feed_forward_length")?;
                vec![self.shared_experts_width(n_ff_exp)?; blocks.trunk]
            }
            None if minimax_m2 || self.mimo2 || self.nemotron_h => {
                // `minimax-m2.cpp` never reads `feed_forward_length`, and an all-MoE `mimo2` or
                // FFN-less `nemotron_h` file needs no dense FFN scratch (`mimo2_checks` /
                // `nemotron_h_layout` inspect layer roles).
                vec![0; blocks.trunk]
            }
            None if glm_dsa
                || glm5_next
                || mistral_large4
                || kimi_linear
                || kimi_k3
                || minimax_m3 =>
            {
                // `glm-dsa.cpp`, `glm5-next.cpp`, `mistral-large4.cpp`, `kimi-linear.cpp`,
                // `kimi-k3.cpp`, and `minimax-m3.cpp` read
                // `feed_forward_length` optionally; when every trunk layer is MoE it is unused,
                // and the arch check refuses 0 on any leading dense layer.
                let n_ff_exp = self.opt_number("expert_feed_forward_length")?;
                vec![self.shared_experts_width(n_ff_exp)?; blocks.trunk]
            }
            None if hy_v3 || hy_v4 || hy_v4_flash || (step35 && moe_layers.iter().all(|&m| m)) => {
                // When every trunk layer is MoE, `feed_forward_length` is optional; if a dense
                // layer exists, `hy_v3_checks` / `hy_v4_checks` / `step35_checks` requires a
                // positive `feed_forward_length`.
                vec![self.opt_number("expert_shared_feed_forward_length")?; blocks.trunk]
            }
            None => {
                bail!("{ff_key} missing (and not an array)");
            }
        })
    }

    /// The head dimension of the full-attention layers: the MLA key width on deepseek2/hy_v4,
    /// otherwise `attention.key_length` or `n_embd / n_head`.
    fn head_dim(&self, key_length_mla: usize, n_embd: usize, n_head: usize) -> Result<usize> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        Ok(
            if deepseek2 || hy_v4 || hy_v4_flash || kimi_linear || kimi_k3 || glm5_next {
                key_length_mla
            } else {
                let key = mk("attention.key_length");
                match meta_u64(g, &key)? {
                    Some(value) => positive_model_dimension(&key, value)?,
                    // The reference's default (`llama_model::load_hparams`), which truncates: fewer
                    // embedding columns than heads leaves no head dimension at all.
                    None if n_embd < n_head => bail!(
                        "{} = {n_embd} gives {} = {n_head} heads no head dimension (and {key} is \
                     absent)",
                        mk("embedding_length"),
                        mk("attention.head_count"),
                    ),
                    None => n_embd / n_head,
                }
            },
        )
    }

    /// The norm epsilon, [`Config::rms_eps`]: required on LFM3 and gpt-oss, defaulted elsewhere.
    fn rms_eps(&self) -> Result<f32> {
        let Self {
            g,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            mimo2,
            step35,
            glm_dsa,
            mistral_large4,
            nemotron_h,
            qwen35,
            qwen3next,
            qwen4exp,
            mistral3,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let rms_eps = meta_f64(g, &mk("attention.layer_norm_rms_epsilon"))?.map(|f| f as f32);
        if nemotron_h {
            // `nemotron-h.cpp`: `layer_norm_epsilon` required; `layer_norm_rms_epsilon` falls back
            // to it when absent.
            let norm_eps = self.req_f32("attention.layer_norm_epsilon")?;
            return Ok(rms_eps.unwrap_or(norm_eps));
        }
        // `lfm3.cpp`, `openai-moe.cpp`, `mistral3.cpp`, `minimax-m2.cpp`, `hunyuan-vl.cpp`,
        // `hunyuan-moe.cpp`, `qwen4exp.cpp`, `qwen3next.cpp`, `seed-oss.cpp`, `hy-v3.cpp`,
        // `hy-v4.cpp`, `mimo2.cpp`, `step35.cpp`, `glm-dsa.cpp`, `mistral-large4.cpp`, and
        // `kimi-linear.cpp` read the epsilon with a plain `get_key`: required there.
        if (lfm3
            || gpt_oss
            || mistral3
            || minimax_m2
            || minimax_m3
            || seed_oss
            || hunyuan_dense
            || hunyuan_moe
            || hy_v3
            || hy_v4
            || hy_v4_flash
            || qwen3next
            || qwen4exp
            || mimo2
            || step35
            || glm_dsa
            || glm5_next
            || mistral_large4
            || kimi_linear
            || kimi_k3)
            && rms_eps.is_none()
        {
            bail!("{} missing", mk("attention.layer_norm_rms_epsilon"));
        }
        // qwen35's old seam (`Cfg::from_gguf`) defaults this to 1e-6, not the generic 1e-5.
        Ok(rms_eps.unwrap_or(if qwen35 || qwen4exp { 1e-6 } else { 1e-5 }))
    }

    /// `(swa_window, swa_pattern, swa_rope_theta)`, `rope_theta` being the full layers' base.
    fn sliding_window(&self, n_layer: usize, rope_theta: f32) -> Result<(usize, usize, f32)> {
        let Self {
            g,
            deepseek4,
            lfm3,
            mimo2,
            gemma,
            gpt_oss,
            step35,
            hy_v4_flash,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // deepseek4 reads `attention.sliding_window` with a plain `get_key` — its raw attention is
        // sliding-window on EVERY layer, so the window is not optional decoration there.
        // LFM3, `openai-moe.cpp`, `mimo2.cpp`, `step35.cpp`, and `hy-v4-flash.cpp` read it too.
        let swa_window = if deepseek4 || lfm3 || gpt_oss || mimo2 || step35 || hy_v4_flash {
            self.req_dim("attention.sliding_window")?
        } else if gemma {
            self.opt_number("attention.sliding_window")?
        } else {
            0
        };
        let swa_pattern = self.swa_pattern(swa_window, n_layer)?;
        // gemma3's SWA layers rope at a SMALLER base than its full layers, which is what this
        // field is for. deepseek4's sliding-window layers do not: a ratio-0 layer ropes at the
        // plain `rope_theta`, and the compressed tiers use `compress_rope_theta` (a separate field)
        // — so V4 keeps them equal rather than picking up gemma's 10000 fallback.
        let swa_rope_theta = if lfm3 || hy_v4_flash {
            // Required, as `lfm3.cpp` reads it with a plain `get_key`.
            meta_f64(g, &mk("rope.freq_base_swa"))?
                .with_context(|| format!("{} missing", mk("rope.freq_base_swa")))?
                as f32
        } else if swa_window > 0 && !deepseek4 && !gpt_oss {
            meta_f64(g, &mk("rope.freq_base_swa"))?.map_or(10000.0, |f| f as f32)
        } else if gpt_oss {
            // `openai-moe.cpp` starts the window layers' base at the model's own, which the
            // key overrides; the converter writes no such key.
            meta_f64(g, &mk("rope.freq_base_swa"))?.map_or(rope_theta, |f| f as f32)
        } else {
            rope_theta
        };
        Ok((swa_window, swa_pattern, swa_rope_theta))
    }

    /// `(n_kv, n_kv_swa, shortconv_layers)` from `attention.head_count_kv`.
    fn kv_layout(
        &self,
        blocks: BlockCounts,
        n_head: usize,
        full_attn_interval: usize,
        swa_window: usize,
        swa_pattern: usize,
        mimo2_swa: &[bool],
    ) -> Result<(usize, usize, Vec<bool>)> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            lfm3,
            mimo2,
            gemma4,
            qwen35,
            qwen3next,
            qwen4exp,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let kv_key = mk("attention.head_count_kv");
        let head_key = mk("attention.head_count");
        Ok(
            if deepseek2 || hy_v4 || hy_v4_flash || kimi_linear || kimi_k3 || glm5_next {
                if hy_v4_flash {
                    check_hy_v4_flash_kv_heads(g, self.arch, blocks.total, blocks.trunk)?;
                }
                // MLA: one key head shared by all query heads.
                (1, 1, Vec::new())
            } else if lfm3 {
                // LFM3's `attention.head_count_kv` is a per-layer array whose zeros are the
                // short-convolution layers (`lfm3.cpp`: `is_recr = n_head_kv(il) == 0`); the
                // attention layers' shared count is the model's `n_kv`.
                let (n_kv, shortconv) =
                    lfm3_layer_kinds(g, &kv_key, blocks.trunk, &head_key, n_head)?;
                (n_kv, n_kv, shortconv)
            } else if mimo2 {
                let (full, swa) = mimo2_kv_heads(
                    g,
                    &kv_key,
                    blocks.total,
                    blocks.trunk,
                    mimo2_swa,
                    &head_key,
                    n_head,
                )?;
                (full, swa, Vec::new())
            } else if gemma4 {
                let (full, swa) = gemma4_kv_heads(
                    g,
                    &kv_key,
                    blocks.trunk,
                    |il| periodic_swa_layer(il, swa_window, swa_pattern),
                    &head_key,
                    n_head,
                )?;
                (full, swa, Vec::new())
            } else {
                let n_kv = kv_head_count(
                    g,
                    &kv_key,
                    blocks.total,
                    // A qwen35 / qwen3next / qwen4exp file's trailing NextN entries are not held to the
                    // trunk's count: what a converter writes there is not known from any real file.
                    |il| {
                        !(qwen35 || qwen3next || qwen4exp)
                            || (il < blocks.trunk
                                && !qwen35_recurrent_block(il, blocks.trunk, full_attn_interval))
                    },
                    &head_key,
                    n_head,
                )?;
                (n_kv, n_kv, Vec::new())
            },
        )
    }

    /// [`Config::rope_dim`] of the full-attention layers: `qk_rope_dim` on deepseek2/hy_v4,
    /// otherwise `rope.dimension_count` held to `head_dim`.
    fn rope_dim(&self, qk_rope_dim: usize, head_dim: usize) -> Result<usize> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            nemotron_h,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        Ok(
            if deepseek2 || hy_v4 || hy_v4_flash || kimi_linear || kimi_k3 || glm5_next {
                qk_rope_dim
            } else if nemotron_h {
                // Nemotron-H is NoPE (`LLAMA_ROPE_TYPE_NONE`): RoPE is never applied.
                head_dim
            } else {
                let key = mk("rope.dimension_count");
                rope_dimension_count(
                    &key,
                    meta_u64(g, &key)?.unwrap_or(head_dim as u64),
                    head_dim,
                )?
            },
        )
    }

    /// The key the rope width of the full (`""`) or the sliding-window (`"_swa"`) layers came
    /// from: the rope's own, else the head dimension's (the full layers' where the window layers
    /// state none), else the two keys the head dimension is derived from.
    fn rope_width_key(&self, swa: &str) -> String {
        let mut keys = vec![
            format!("rope.dimension_count{swa}"),
            format!("attention.key_length{swa}"),
        ];
        if !swa.is_empty() {
            keys.push("attention.key_length".to_string());
        }
        keys.iter()
            .map(|key| self.mk(key))
            .find(|key| self.g.metadata().get(key).is_some())
            .unwrap_or_else(|| {
                format!(
                    "{} / {}",
                    self.mk("embedding_length"),
                    self.mk("attention.head_count")
                )
            })
    }

    /// Refuse a head dimension whose query row, `n_head` wide of it, does not fit 32 bits.
    fn check_head_rows(
        &self,
        n_head: usize,
        n_head_swa: usize,
        head_dim: usize,
        head_dim_swa: usize,
    ) -> Result<()> {
        let mk = |k: &str| self.mk(k);
        let head_key = mk("attention.head_count");
        // The attention's rows are `heads x head dimension` wide, and the graph's ops carry those
        // widths as `u32`; the KV rows are no wider, since a KV head count divides the head count.
        let key_length = if self.deepseek2
            || self.hy_v4
            || self.hy_v4_flash
            || self.kimi_linear
            || self.kimi_k3
            || self.glm5_next
        {
            "attention.key_length_mla"
        } else {
            "attention.key_length"
        };
        for (key, nh, dim) in [
            (mk(key_length), n_head, head_dim),
            (mk("attention.key_length_swa"), n_head_swa, head_dim_swa),
        ] {
            if !size_fits(nh.checked_mul(dim)) {
                bail!(
                    "{head_key} = {nh} heads of head dimension {dim} ({key}) make a row \
                     that does not fit 32 bits"
                );
            }
        }
        Ok(())
    }

    /// DeepSeek's shared expert, `expert_shared_count` experts of width `n_ff_exp` fused into one.
    fn shared_experts_width(&self, n_ff_exp: usize) -> Result<usize> {
        let key = self.mk("expert_shared_count");
        let n_shared = self.opt_number("expert_shared_count")?;
        let width = n_ff_exp as u64 * n_shared as u64;
        model_number(&format!("{key} x expert_feed_forward_length"), width)
    }

    /// Shared-expert FFN width, [`Config::shexp_ff`]; `moe` is the routed bank's config.
    fn shared_expert_ff(
        &self,
        moe: Option<MoeConfig>,
        n_ff: usize,
        n_layer: usize,
        n_layer_dense_lead: usize,
    ) -> Result<usize> {
        let Self {
            g,
            arch,
            qwen35_moe,
            qwen3next,
            qwen4exp,
            ernie4_5_moe,
            hunyuan_moe,
            step35,
            nemotron_h,
            llama4,
            deepseek,
            deepseek2,
            deepseek4,
            minimax_m3,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            ..
        } = *self;
        // qwen35moe, ernie4_5-moe and step35 read `expert_shared_feed_forward_length` (optional,
        // 0 = no shared expert) and sum the branch in with no gate (except qwen35moe which gates).
        // llama4 has NO such key — its shared expert is the SAME width as a routed expert
        // (`models/llama4.cpp`: `n_ff_shexp = n_ff_exp`). DeepSeek's shared expert is
        // `n_ff_exp * n_expert_shared` wide (llama.cpp fuses `n_expert_shared` experts into one
        // wider branch — see docs/models/deepseek.md § Stage 1). `0` = no shared expert.
        // qwen4exp and hunyuan-moe read `expert_shared_feed_forward_length`, falling back to `n_ff`
        // when 0.
        // hy_v3 reads optional `expert_shared_feed_forward_length`, falling back to `n_ff_exp` when
        // shared-expert tensors are present on MoE layers (`hy-v3.cpp::load_arch_tensors`).
        Ok(
            if qwen35_moe || ernie4_5_moe || step35 || (nemotron_h && moe.is_some()) {
                self.opt_number("expert_shared_feed_forward_length")?
            } else if qwen4exp || qwen3next || hunyuan_moe {
                match self.opt_number("expert_shared_feed_forward_length")? {
                    0 => n_ff,
                    w => w,
                }
            } else if hy_v3 {
                hy_v3_shared_expert_ff(
                    g,
                    arch,
                    n_layer,
                    n_layer_dense_lead,
                    moe.map_or(0, |m| m.n_ff_exp),
                )?
            } else if kimi_linear {
                kimi_linear_shared_expert_ff(
                    g,
                    arch,
                    n_layer,
                    n_layer_dense_lead,
                    moe.map_or(0, |m| m.n_ff_exp),
                )?
            } else if kimi_k3 {
                kimi_k3_shared_expert_ff(
                    g,
                    arch,
                    n_layer,
                    n_layer_dense_lead,
                    moe.map_or(0, |m| m.n_ff_exp),
                )?
            } else if llama4 {
                moe.map_or(0, |m| m.n_ff_exp)
            } else if deepseek
                || deepseek2
                || deepseek4
                || hy_v4
                || hy_v4_flash
                || minimax_m3
                || glm5_next
            {
                self.shared_experts_width(moe.map_or(0, |m| m.n_ff_exp))?
            } else {
                0
            },
        )
    }
}

/// [`Config::vocab`]: the rows of `token_embd.weight` (GGUF shape `[n_embd, vocab]`), read from
/// the tensor header, no load.
fn token_embd_vocab(g: &Gguf) -> Result<usize> {
    let shape = g
        .tensors()
        .iter()
        .find(|t| t.name == "token_embd.weight")
        .map(|t| t.shape.as_slice())
        .context("token_embd.weight shape")?;
    // A zero dimension makes the tensor empty, so the file's length would not bound the others.
    if shape.contains(&0) {
        bail!("token_embd.weight has shape {shape:?}: no dimension may be zero");
    }
    let rows = *shape.last().context("token_embd.weight shape")?;
    token_rows(rows)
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

    /// Parse the model config purely from GGUF metadata + tensor shapes — no GPU/Vulkan, no weight
    /// upload. The single source of truth for both the GPU loader (`Llama::load_opt`) and the
    /// CPU-only loader (`SeamModel::load`). `eos_ids` holds only the GGUF `eos` here; chat-end
    /// markers (`<|im_end|>` …) are appended once a tokenizer exists (see `add_chat_eos`).
    ///
    /// What stays here are the reads in their order, which decides the first error a bad file
    /// reports, each a few lines, and the `Config` literal, which takes every result.
    fn from_gguf_file(g: &Gguf) -> Result<Self> {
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
            || arch == crate::arch::GPT_OSS
            || arch == crate::arch::MINIMAX_M2
            || arch == crate::arch::SEED_OSS
            || arch == crate::arch::HUNYUAN_DENSE
            || arch == crate::arch::HUNYUAN_MOE
            || arch == crate::arch::MIMO2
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
            gemma4,
            gemma,
            gemma4_moe,
            qwen35_moe,
            qwen35,
            qwen3next,
            qwen4exp,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
            hy_v3,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            kimi_k31,
            mimo2,
            step35,
            nemotron_h,
            ..
        } = cx;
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
        let norm_eps = if deepseek32 {
            1e-6
        } else if mistral_large4 {
            cx.req_f32("attention.layer_norm_epsilon")?
        } else if deepseek41 || glm5_next {
            meta_f64(g, &mk("attention.layer_norm_epsilon"))?.map_or(0.0, |v| v as f32)
        } else if kimi_k31 {
            meta_f64(g, &mk("attention.layer_norm_epsilon"))?.map_or(1e-5, |v| v as f32)
        } else {
            0.0
        };
        let blocks = cx.block_counts()?;
        let BlockCounts {
            total: n_layer_all,
            trunk: n_layer,
            nextn: n_layer_nextn,
        } = blocks;
        let n_layer_dense_lead = if deepseek
            || deepseek2
            || ernie4_5_moe
            || hy_v4
            || hy_v4_flash
            || kimi_linear
            || kimi_k3
            || minimax_m3
            || glm5_next
        {
            meta_u64(g, &mk("leading_dense_block_count"))?.unwrap_or(0) as usize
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
        let rope_pattern = if mistral_large4 {
            mistral_large4_rope_pattern(g, &arch, n_layer)?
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
        let step35_swa_layers = if step35 || hy_v4_flash {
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
            hy_v4_flash_indexer_keys(g, &arch, n_layer, &step35_swa_layers, qk_rope_dim)?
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
        let (n_head, n_head_swa, head_count_0) = if step35 || hy_v4_flash {
            step35_head_counts(
                g,
                &mk("attention.head_count"),
                n_layer_all,
                &step35_swa_layers,
            )?
        } else if nemotron_h {
            let nh = nemotron_nh.unwrap_or(1);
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
        let rope_theta = if hunyuan_dense {
            hunyuan_dense_alpha_rope_theta(g, &arch, rope_theta, head_dim)?
        } else {
            rope_theta
        };
        let rms_eps = cx.rms_eps()?;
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
        let (n_kv, n_kv_swa, shortconv_layers) = if step35 {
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
            )?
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
                gemma4,
                step35,
                qwen35: qwen35 || qwen4exp,
                yarn: yarn_file.is_some(),
                linear: rope_linear_factor != 1.0,
                head_dim,
                swa_base: lfm3 || (swa_window > 0 && !deepseek4),
            },
            rope_dim,
            rope_theta,
        )?;
        cx.check_indexer_width(indexer_head_size, rope_dim, &compress_ratios)?;
        cx.check_head_rows(n_head, n_head_swa, head_dim, head_dim_swa)?;
        let (final_softcap, n_embd_per_layer, n_layer_kv_from_start) = cx.gemma4_keys(n_layer)?;
        let final_softcap = if mistral_large4 {
            meta_f64(g, &mk("final_logit_softcapping"))?.unwrap_or(0.0) as f32
        } else {
            final_softcap
        };
        let eos = crate::eos_token_id(g.metadata())?;
        let vocab = token_embd_vocab(g)?;
        let (ssm_d_conv, ssm_d_state, ssm_d_inner, ssm_n_group, ssm_dt_rank) = cx.ssm_dims()?;
        let (ssm_d_conv, kda_head_dim, kda_gate_lower_bound) =
            if kimi_linear || glm5_next || kimi_k3 {
                let lb = if glm5_next {
                    glm5_next_kda_gate_lower_bound(g, &arch)?
                } else if kimi_k3 {
                    meta_f64(g, &mk("kda.gate_lower_bound"))?
                        .map(|v| v as f32)
                        .filter(|v| v.is_finite())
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
        let kda_layers = if kimi_linear || glm5_next || kimi_k3 {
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
        let rope_sections: [u32; 4] = if qwen35 || qwen4exp {
            qwen35_rope_sections(g, &arch)?
        } else if hy_v4_flash {
            hy_v4_flash_rope_sections(g, &arch, qk_rope_dim)?
        } else {
            [0u32; 4]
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
        } else if step35 || hy_v4_flash {
            (step35_swa_layers, 0)
        } else {
            cx.lfm3_extras(n_layer, &shortconv_layers)?
        };
        let attn_value_scale = cx.mimo2_value_scale()?;
        let mimo2_dense_layers = if mimo2 {
            mimo2_dense_layers(g, n_layer)
        } else {
            Vec::new()
        };
        let sandwich_norm = gemma || hy_v4_flash || (lfm3 && lfm3_sandwich_norm(g, n_layer)?);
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
        let ffn_act = if kimi_k3 {
            infr_core::graph::Activation::Situ {
                beta: situ_beta,
                linear_beta: situ_linear_beta,
            }
        } else {
            ffn_act
        };
        refuse_unapplied_weight_scales(g, &arch, gemma4_moe || diffusion_gemma)?;
        let nemotron_attn_mask: Option<Vec<bool>> = nemotron_h.then(|| {
            nemotron_layers
                .iter()
                .map(|r| *r == NemotronLayerRole::Attention)
                .collect()
        });
        let qkv_bias = qkv_projection_biases(g, &arch, n_layer, nemotron_attn_mask.as_deref())?;
        let attn_output_bias = attn_output_biases(g, &arch, n_layer)?;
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
            full_proj_qk_norm: minimax_m2,
            post_rope_qk_norm: hunyuan_dense || hunyuan_moe,
            qkv_bias,
            attn_output_bias,
            permute_qk_neox,
            rope_freq_factors: arch == crate::arch::LLAMA
                || cx.mistral3
                || llama4
                || gemma4
                || lfm3
                || step35
                || mistral_large4,
            gemma,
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
            attn_out_gate,
            lfm3,
            gpt_oss,
            minimax_m2,
            minimax_m3,
            seed_oss,
            hunyuan_dense,
            hunyuan_moe,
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
            shortconv_layers,
            shortconv_l_cache,
            swa_layers,
            sandwich_norm,
            n_layer_nextn,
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
                || ernie4_5_moe
                || hy_v3
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || mimo2
                || step35,
            deepseek2,
            deepseek2_arch: arch == crate::arch::DEEPSEEK2,
            fused_exps_layers: if (deepseek2 && !deepseek32 && !glm_dsa && !mistral_large4)
                || qwen4exp
                || qwen3next
                || hy_v3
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
            qk_rope_dim,
            key_length: key_length_mla,
            head_k_mla,
            v_head_dim,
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
        if hunyuan_dense || hunyuan_moe {
            hunyuan_checks(g, &cfg)?;
        }
        if cx.mistral3 {
            check_mistral3(g, &cfg)?;
        }
        if qwen4exp {
            qwen4exp_checks(g, &cfg)?;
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
        Ok(cfg)
    }
}
