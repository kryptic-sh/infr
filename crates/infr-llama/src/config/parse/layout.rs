//! Model shape and per-layer geometry readers on [`ArchCtx`].

use super::super::MoeConfig;
use super::super::dimensions::{
    held_count, kv_head_count, model_number, positive_model_dimension, size_fits,
};
use super::super::gemma::{gemma4_kv_heads, periodic_swa_layer};
use super::super::granite_hybrid::granite_hybrid_layer_kinds;
use super::super::hy_v3::hy_v3_shared_expert_ff;
use super::super::hy_v4_flash::check_hy_v4_flash_kv_heads;
use super::super::kimi_k3::kimi_k3_shared_expert_ff;
use super::super::kimi_linear::kimi_linear_shared_expert_ff;
use super::super::lfm2::lfm2_layer_kinds;
use super::super::lfm3::lfm3_layer_kinds;
use super::super::mimo2::mimo2_kv_heads;
use super::super::qwen35::qwen35_recurrent_block;
use super::super::rope::rope_dimension_count;
use super::super::zonos3::zonos3_kv_heads;
use super::{ArchCtx, BlockCounts};
use crate::{
    check_per_layer_len, meta_f64, meta_pos_f32, meta_u64, meta_value_kind, positive_finite_f32,
};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// The trailing NextN blocks split off the trunk, refused on an arch that does not handle
    /// the split.
    pub(super) fn block_counts(&self) -> Result<BlockCounts> {
        let Self {
            g,
            arch,
            deepseek32,
            glm_dsa,
            glm5_next,
            hy_v3,
            hy_v4_flash,
            nemotron_h,
            bailingmoe2,
            bailingmoe3,
            dots3note,
            mellum,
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
        // and USES the block, and `deepseek2` / `deepseek32` split and SKIP it, which is exactly
        // what `deepseek2.cpp::load_arch_tensors` and `deepseek32.cpp::load_arch_tensors` do
        // with their `i >= n_layer` → `TENSOR_SKIP` arm. So the arch list here is "arches that
        // handle the split", and an arch missing from it still fails loudly rather than silently.
        if n_layer_nextn > 0
            && arch != crate::arch::QWEN35
            && arch != crate::arch::QWEN35_MOE
            && arch != crate::arch::QWEN3NEXT
            && arch != crate::arch::QWEN4EXP
            && arch != crate::arch::STEP35
            && !nemotron_h
            && arch != crate::arch::DEEPSEEK2
            && !deepseek32
            && !glm_dsa
            && !glm5_next
            && !hy_v3
            && !hy_v4_flash
            && arch != crate::arch::MIMO2
            && arch != crate::arch::COHERE2MOE
            && !bailingmoe2
            && !bailingmoe3
            && !dots3note
            && !mellum
            && arch != crate::arch::GEMMA4_ASSISTANT
        {
            bail!(
                "{arch}.nextn_predict_layers is only supported on arch={}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{}|{} \
                 (MTP/NextN); got nextn_predict_layers={n_layer_nextn} on arch={arch:?}",
                crate::arch::QWEN35,
                crate::arch::QWEN35_MOE,
                crate::arch::QWEN3NEXT,
                crate::arch::QWEN4EXP,
                crate::arch::STEP35,
                crate::arch::NEMOTRON_H,
                crate::arch::NEMOTRON_H_MOE,
                crate::arch::DEEPSEEK2,
                crate::arch::DEEPSEEK32,
                crate::arch::GLM_DSA,
                crate::arch::GLM5_NEXT,
                crate::arch::HY_V3,
                crate::arch::HY_V4_FLASH,
                crate::arch::MIMO2,
                crate::arch::COHERE2MOE,
                crate::arch::BAILINGMOE2,
                crate::arch::BAILINGMOE3,
                crate::arch::DOTS3NOTE,
                crate::arch::MELLUM,
            );
        }
        // The reference caps qwen35, qwen4exp, and glm-dsa MTP graphs at a single MTP block, while
        // infr skips trailing NextN blocks cleanly across deepseek2, deepseek32, glm-dsa, glm5-next,
        // hy_v3, hy_v4_flash, mimo2, step35, nemotron_h*, cohere2moe, bailingmoe2, bailingmoe3,
        // dots3note, mellum, and qwen3next.
        if n_layer_nextn > 1
            && arch != crate::arch::DEEPSEEK2
            && !deepseek32
            && !glm_dsa
            && !glm5_next
            && !hy_v3
            && !hy_v4_flash
            && !nemotron_h
            && !bailingmoe2
            && !bailingmoe3
            && !dots3note
            && !mellum
            && arch != crate::arch::MIMO2
            && arch != crate::arch::STEP35
            && arch != crate::arch::QWEN3NEXT
            && arch != crate::arch::COHERE2MOE
            && arch != crate::arch::GEMMA4_ASSISTANT
        {
            bail!(
                "{arch} MTP: nextn_predict_layers={n_layer_nextn} > 1 not supported (the \
                 reference implementation caps at a single MTP block — see docs/models/mtp.md)",
            );
        }
        if arch == crate::arch::GEMMA4_ASSISTANT {
            if n_layer_nextn != 0 && n_layer_nextn != n_layer_all {
                bail!(
                    "{arch} NextN: nextn_predict_layers={n_layer_nextn} must equal block_count={n_layer_all} (or 0)"
                );
            }
            return Ok(BlockCounts {
                total: n_layer_all,
                trunk: n_layer_all,
                nextn: 0,
            });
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
    pub(super) fn ff_widths(&self, blocks: BlockCounts, moe_layers: &[bool]) -> Result<Vec<usize>> {
        let Self {
            g,
            qwen35_moe,
            qwen3next,
            qwen4exp,
            qwen3vl_moe,
            deepseek4,
            glm_dsa,
            glm5_next,
            mistral_large4,
            kimi_linear,
            kimi_k3,
            minimax_m2,
            minimax_m3,
            lfm2_moe,
            cohere2_moe,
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
            None if minimax_m2
                || self.llada_moe
                || lfm2_moe
                || cohere2_moe
                || self.bailingmoe2
                || self.bailingmoe3
                || self.dots1
                || self.dots3note
                || self.minicpm5_moe
                || self.afmoe
                || self.mellum
                || self.mimo2
                || self.nemotron_h
                || qwen3vl_moe
                || self.zonos3 =>
            {
                // `minimax-m2.cpp` never reads `feed_forward_length`, and an all-MoE `lfm2moe` /
                // `cohere2moe` / `bailingmoe2` / `dots1` / `mimo2` or FFN-less `nemotron_h` file
                // needs no dense FFN scratch (`lfm2_checks` / `cohere2_checks` /
                // `bailingmoe2_dots1_checks` / `mimo2_checks` / `nemotron_h_layout` inspect layer
                // roles).
                vec![0; blocks.trunk]
            }
            None if glm_dsa
                || glm5_next
                || mistral_large4
                || kimi_linear
                || kimi_k3
                || minimax_m3
                || self.deepseek2_ocr =>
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
    pub(super) fn head_dim(
        &self,
        key_length_mla: usize,
        n_embd: usize,
        n_head: usize,
    ) -> Result<usize> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            bailingmoe3,
            dots3note,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        Ok(
            if deepseek2
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || glm5_next
                || bailingmoe3
                || dots3note
            {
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
    pub(super) fn rms_eps(&self) -> Result<f32> {
        let Self {
            g,
            lfm2,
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
            bailingmoe3,
            mimo2,
            step35,
            glm_dsa,
            mistral_large4,
            nemotron_h,
            falcon_h1,
            granite_hybrid,
            plamo2,
            cohere2_moe,
            bailingmoe2,
            dots1,
            dots3note,
            minicpm5_moe,
            afmoe,
            mellum,
            qwen35,
            qwen3next,
            qwen4exp,
            mistral3,
            gemma3n,
            gemma_embedding,
            gemma_embedding2,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let rms_key = mk("attention.layer_norm_rms_epsilon");
        if nemotron_h {
            // `nemotron-h.cpp`: `layer_norm_epsilon` required; `layer_norm_rms_epsilon` falls back
            // to it when absent.
            let norm_eps = self.req_pos_f32("attention.layer_norm_epsilon")?;
            let rms_eps = meta_pos_f32(g, &rms_key)?;
            return Ok(rms_eps.unwrap_or(norm_eps));
        }
        if cohere2_moe {
            // `cohere2moe.cpp`: at least one of `layer_norm_epsilon` or `layer_norm_rms_epsilon`
            // must be present; absent or zero `layer_norm_rms_epsilon` resolves to `0.0`
            // (LayerNorm).
            let has_norm = g
                .metadata()
                .get(&mk("attention.layer_norm_epsilon"))
                .is_some();
            let raw_rms = meta_f64(g, &rms_key)?;
            if !has_norm && raw_rms.is_none() {
                bail!("missing Cohere2 MoE norm epsilon");
            }
            let rms_eps = match raw_rms {
                Some(v) if v != 0.0 => positive_finite_f32(&rms_key, v)?,
                _ => 0.0,
            };
            return Ok(rms_eps);
        }
        let rms_eps = meta_pos_f32(g, &rms_key)?;
        // `lfm3.cpp`, `openai-moe.cpp`, `mistral3.cpp`, `minimax-m2.cpp`, `hunyuan-vl.cpp`,
        // `hunyuan-moe.cpp`, `qwen4exp.cpp`, `qwen3next.cpp`, `seed-oss.cpp`, `hy-v3.cpp`,
        // `hy-v4.cpp`, `mimo2.cpp`, `step35.cpp`, `glm-dsa.cpp`, `mistral-large4.cpp`, and
        // `kimi-linear.cpp` read the epsilon with a plain `get_key`: required there.
        if (lfm2
            || lfm3
            || gpt_oss
            || mistral3
            || minimax_m2
            || minimax_m3
            || seed_oss
            || hunyuan_dense
            || hunyuan_moe
            || self.hunyuan_vl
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
            || kimi_k3
            || bailingmoe3
            || falcon_h1
            || granite_hybrid
            || plamo2
            || bailingmoe2
            || dots1
            || dots3note
            || minicpm5_moe
            || afmoe
            || mellum
            || gemma3n
            || gemma_embedding
            || gemma_embedding2
            || self.dream
            || self.llada
            || self.llada_moe
            || self.eagle3
            || self.dflash
            || self.gemma4_assistant
            || self.paddleocr
            || self.deepseek2_ocr
            || self.moshi
            || self.zonos3)
            && rms_eps.is_none()
        {
            bail!("{rms_key} missing");
        }
        // qwen35's old seam (`Cfg::from_gguf`) defaults this to 1e-6, not the generic 1e-5.
        Ok(rms_eps.unwrap_or(if qwen35 || qwen4exp { 1e-6 } else { 1e-5 }))
    }

    /// `(swa_window, swa_pattern, swa_rope_theta)`, `rope_theta` being the full layers' base.
    pub(super) fn sliding_window(
        &self,
        n_layer: usize,
        rope_theta: f32,
    ) -> Result<(usize, usize, f32)> {
        let Self {
            g,
            deepseek4,
            lfm2,
            lfm2_moe,
            cohere2,
            lfm3,
            mimo2,
            gemma,
            gemma3n,
            gemma_embedding,
            gemma_embedding2,
            gpt_oss,
            step35,
            hy_v4_flash,
            dots3note,
            afmoe,
            mellum,
            modern_bert,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // deepseek4 keeps `attention.sliding_window` required; LFM3, `openai-moe.cpp`, `mimo2.cpp`,
        // `step35.cpp`, `hy-v4-flash.cpp`, `dots3note.cpp`, `cohere2.cpp`, and `cohere2moe.cpp`
        // read it too. `lfm2`, `afmoe`, and `mellum` read it optionally (like `gemma`), while
        // `lfm2moe` does not enable SWA.
        let swa_window = if deepseek4
            || lfm3
            || gpt_oss
            || mimo2
            || step35
            || hy_v4_flash
            || dots3note
            || cohere2
            || gemma3n
            || gemma_embedding
            || gemma_embedding2
            || self.gemma4_assistant
            || self.moshi
        {
            self.req_dim("attention.sliding_window")?
        } else if gemma || (lfm2 && !lfm2_moe) || afmoe || mellum || modern_bert || self.dflash {
            self.opt_number("attention.sliding_window")?
        } else {
            0
        };
        let swa_pattern = self.swa_pattern(swa_window, n_layer)?;
        // gemma3's SWA layers rope at a SMALLER base than its full layers, which is what this
        // field is for. deepseek4's sliding-window layers do not, and `lfm2.cpp::get_rope_params` /
        // `cohere2*.cpp::get_rope_params` keep the global `rope_theta` on SWA layers too.
        let swa_base_key = mk("rope.freq_base_swa");
        let swa_rope_theta = if lfm3 || hy_v4_flash || dots3note {
            // Required, as `lfm3.cpp` reads it with a plain `get_key`.
            meta_pos_f32(g, &swa_base_key)?.with_context(|| format!("{swa_base_key} missing"))?
        } else if gpt_oss || ((afmoe || mellum) && swa_window > 0) {
            // `openai-moe.cpp`, `afmoe.cpp`, and `mellum.cpp` start the window layers' base at the
            // model's own, which the key overrides when present.
            meta_pos_f32(g, &swa_base_key)?.unwrap_or(rope_theta)
        } else if swa_window > 0 && !deepseek4 && !lfm2 && !cohere2 && !self.dflash && !self.moshi {
            meta_pos_f32(g, &swa_base_key)?.unwrap_or(10000.0)
        } else {
            rope_theta
        };
        Ok((swa_window, swa_pattern, swa_rope_theta))
    }

    /// `(n_kv, n_kv_swa, shortconv_layers)` from `attention.head_count_kv`.
    #[expect(
        clippy::too_many_arguments,
        reason = "takes precomputed block, head, SWA, and recurrent layer geometry"
    )]
    pub(super) fn kv_layout(
        &self,
        blocks: BlockCounts,
        n_head: usize,
        full_attn_interval: usize,
        swa_window: usize,
        swa_pattern: usize,
        mimo2_swa: &[bool],
        zonos3_recr: &[bool],
    ) -> Result<(usize, usize, Vec<bool>)> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            bailingmoe3,
            dots3note,
            lfm2,
            lfm3,
            granite_hybrid,
            plamo2,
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
            if deepseek2
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || glm5_next
                || bailingmoe3
                || dots3note
            {
                if hy_v4_flash || dots3note {
                    check_hy_v4_flash_kv_heads(g, self.arch, blocks.total, blocks.trunk)?;
                }
                // MLA: one key head shared by all query heads.
                (1, 1, Vec::new())
            } else if lfm2 {
                let (n_kv, shortconv) =
                    lfm2_layer_kinds(g, &kv_key, blocks.trunk, &head_key, n_head)?;
                (n_kv, n_kv, shortconv)
            } else if lfm3 {
                // LFM3's `attention.head_count_kv` is a per-layer array whose zeros are the
                // short-convolution layers (`lfm3.cpp`: `is_recr = n_head_kv(il) == 0`); the
                // attention layers' shared count is the model's `n_kv`.
                let (n_kv, shortconv) =
                    lfm3_layer_kinds(g, &kv_key, blocks.trunk, &head_key, n_head)?;
                (n_kv, n_kv, shortconv)
            } else if granite_hybrid || plamo2 {
                let (n_kv, mamba2) = granite_hybrid_layer_kinds(
                    g,
                    &kv_key,
                    blocks.total,
                    blocks.trunk,
                    &head_key,
                    n_head,
                )?;
                (n_kv, n_kv, mamba2)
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
            } else if self.zonos3 {
                let n_kv = zonos3_kv_heads(
                    g,
                    &kv_key,
                    blocks.total,
                    blocks.trunk,
                    zonos3_recr,
                    &head_key,
                    n_head,
                )?;
                (n_kv, n_kv, Vec::new())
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
    pub(super) fn rope_dim(&self, qk_rope_dim: usize, head_dim: usize) -> Result<usize> {
        let Self {
            g,
            deepseek2,
            hy_v4,
            hy_v4_flash,
            kimi_linear,
            kimi_k3,
            glm5_next,
            bailingmoe3,
            dots3note,
            nemotron_h,
            jina_bert_v2,
            kokoro,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        Ok(
            if deepseek2
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || glm5_next
                || bailingmoe3
                || dots3note
            {
                qk_rope_dim
            } else if nemotron_h || jina_bert_v2 || kokoro {
                // Nemotron-H, JinaBERT v2, and Kokoro are NoPE (`LLAMA_ROPE_TYPE_NONE`): RoPE is
                // never applied.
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
    pub(super) fn rope_width_key(&self, swa: &str) -> String {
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
    pub(super) fn check_head_rows(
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
            || self.bailingmoe3
            || self.dots3note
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
    pub(super) fn shared_expert_ff(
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
            granite_hybrid,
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
            if qwen35_moe
                || ernie4_5_moe
                || step35
                || ((nemotron_h || granite_hybrid) && moe.is_some())
            {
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
            } else if self.cohere2_moe {
                let n_shared = self.opt_number("expert_shared_count")?;
                if n_shared > 0 {
                    match self.opt_number("expert_shared_feed_forward_length")? {
                        0 => self.shared_experts_width(moe.map_or(0, |m| m.n_ff_exp))?,
                        w => w,
                    }
                } else {
                    0
                }
            } else if self.bailingmoe2 {
                let count_key = self.mk("expert_shared_count");
                let n_shared = model_number(
                    &count_key,
                    meta_u64(g, &count_key)?.with_context(|| format!("{count_key} missing"))?,
                )?;
                if n_shared == 0 {
                    0
                } else {
                    let shexp_len = self.opt_number("expert_shared_feed_forward_length")?;
                    let base = if shexp_len > 0 {
                        shexp_len
                    } else {
                        moe.map_or(0, |m| m.n_ff_exp)
                    };
                    model_number(
                        &format!("{count_key} x expert_shared_feed_forward_length"),
                        base as u64 * n_shared as u64,
                    )?
                }
            } else if self.bailingmoe3 {
                let count_key = self.mk("expert_shared_count");
                let n_shared = model_number(
                    &count_key,
                    meta_u64(g, &count_key)?.with_context(|| format!("{count_key} missing"))?,
                )?;
                let shexp_len = self.opt_number("expert_shared_feed_forward_length")?;
                if shexp_len > 0 {
                    shexp_len
                } else {
                    let n_ff_exp = moe.map_or(0, |m| m.n_ff_exp);
                    model_number(
                        &format!("{count_key} x expert_feed_forward_length"),
                        n_ff_exp as u64 * n_shared.max(1) as u64,
                    )?
                }
            } else if self.dots1 || self.dots3note || self.minicpm5_moe || self.afmoe {
                let count_key = self.mk("expert_shared_count");
                let n_shared = model_number(
                    &count_key,
                    meta_u64(g, &count_key)?.with_context(|| format!("{count_key} missing"))?,
                )?;
                let n_ff_exp = moe.map_or(0, |m| m.n_ff_exp);
                model_number(
                    &format!("{count_key} x expert_feed_forward_length"),
                    n_ff_exp as u64 * n_shared as u64,
                )?
            } else if llama4 {
                moe.map_or(0, |m| m.n_ff_exp)
            } else if deepseek
                || deepseek2
                || self.deepseek2_ocr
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
