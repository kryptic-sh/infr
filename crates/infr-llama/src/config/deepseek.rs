//! The DeepSeek family's reader: MLA, the MoE router keys, the lightning indexer and V4.

use super::dimensions::{loop_count, model_number, positive_model_dimension};
use super::rope::even_rope_dimension;
use super::{ArchCtx, Config};
use crate::yarn::{YARN_EXT_FACTOR, yarn_freq_divisors};
use crate::{meta_bool, meta_f32_per_layer, meta_f64, meta_u8, meta_u32, meta_u64};
use anyhow::{Context, Result, bail};
use infr_core::WeightSource;
use infr_core::loader::MetaValue;

/// `get_mscale(f, mscale) / get_mscale(f, mscale_all_dims)`: what `llama-context.cpp` sets a
/// YaRN file's `cparams.yarn_attn_factor` to when it declares a `yarn_log_multiplier` (`log_mul`,
/// the `mscale_all_dims` there), before dividing it by `1 + 0.1·ln(f)` and multiplying in
/// `rope.scaling.attn_factor`. `get_mscale(f, m) = 0.1·m·ln(f) + 1` for `f > 1`, else 1.
///
/// The rule is keyed on the arch string: `mscale` is the multiplier (`mscale_all_dim`) only on
/// `deepseek2` itself, which carries `llama_model_deepseek2::get_yarn_attn_factor`'s special case
/// so a multiplier other than 1 leaves a ratio of exactly 1. Every other arch — `deepseek32` and
/// `mistral4` included — takes the generic ratio `get_mscale(f, 1) / get_mscale(f, m)`, in the
/// rope magnitude ([`mla_rope_mscale`]) and in the MLA score scale the runner derives from it.
pub fn yarn_mscale_ratio(deepseek2_arch: bool, factor: f32, log_mul: f32) -> f32 {
    let get_mscale = |m: f32| {
        if factor <= 1.0 {
            1.0
        } else {
            0.1 * m * infr_core::math::ln(factor) + 1.0
        }
    };
    let mscale = if deepseek2_arch && log_mul != 1.0 {
        log_mul
    } else {
        1.0
    };
    get_mscale(mscale) / get_mscale(log_mul)
}

/// The magnitude ggml's rope gives a DeepSeek MLA model's `q_pe`/`k_pe` (and V3.2's indexer
/// q/k): llama.cpp's `attn_factor_org`.
///
/// `ggml_rope_ext` multiplies both `cos` and `sin` by `mscale = attn_factor`, times
/// `1 + 0.1·ln(1/freq_scale)` when `ext_factor != 0` (`rope_yarn`). `llama-context.cpp` sets
/// `attn_factor` (`cparams.yarn_attn_factor`) for YaRN to [`yarn_mscale_ratio`] —
/// `get_mscale(f, 1)` when there is no `yarn_log_multiplier` — divided by that same
/// `1 + 0.1·ln(f)` and times `rope.scaling.attn_factor`; without YaRN it is
/// `rope.scaling.attn_factor` alone. The two `1 + 0.1·ln(f)` cancel, leaving the ratio times
/// `rope.scaling.attn_factor`, which on `deepseek2` with a multiplier is that factor alone.
///
/// With `ext_factor == 0` (a `mistral4` file's to declare) neither `get_yarn_attn_factor` nor
/// `rope_yarn` computes anything: `attn_factor` is `rope.scaling.yarn_attn_factor` (`yarn_attn`)
/// times `rope.scaling.attn_factor`, YaRN or not.
///
/// [`Config::mla_rope_magnitude`] hands this to the runner, which applies it.
pub(super) fn mla_rope_mscale(
    deepseek2_arch: bool,
    yarn: bool,
    ext_factor: f32,
    yarn_attn: f32,
    factor: f32,
    log_mul: f32,
    attn_factor: f32,
) -> f32 {
    if ext_factor == 0.0 {
        return yarn_attn * attn_factor;
    }
    if !yarn {
        return attn_factor;
    }
    let ratio = if log_mul != 0.0 {
        yarn_mscale_ratio(deepseek2_arch, factor, log_mul)
    } else if factor > 1.0 {
        // `get_mscale(f, 1)`.
        0.1 * infr_core::math::ln(factor) + 1.0
    } else {
        1.0
    };
    ratio * attn_factor
}

/// The `mscale` whose square `Op::Mla` multiplies its scores by (over `√q_head_dim`):
/// `attn_factor_org · (1 + 0.1·log_mul·ln(factor))` under YaRN, and the attention factor alone
/// without it (llama.cpp `src/models/deepseek2.cpp`). `attn_factor_org` is
/// `attn_factor · (1 + 0.1·ln(factor))`, and `attn_factor` is `llama-context.cpp`'s
/// `cparams.yarn_attn_factor`, `rope.scaling.attn_factor` included. The parameters are
/// [`mla_rope_mscale`]'s.
pub fn mla_score_mscale(
    deepseek2_arch: bool,
    yarn: bool,
    ext_factor: f32,
    yarn_attn: f32,
    factor: f32,
    log_mul: f32,
    attn_factor: f32,
) -> f32 {
    // fs_inv = ln(1/freq_scale) = ln(factor) — NOT ln(1/factor) (that is the negative; the
    // GGUF's factor=40 gives +ln 40 = +3.6889). Without YaRN `freq_scale` is 1.
    let fs_inv = if yarn {
        infr_core::math::ln(factor)
    } else {
        0.0
    };
    let yarn_attn_factor = if ext_factor == 0.0 {
        // No ramp: llama.cpp takes `rope.scaling.yarn_attn_factor` as it stands.
        yarn_attn
    } else if yarn && log_mul != 0.0 {
        // `yarn_mscale_ratio` is exactly 1 on the `deepseek2` arch string, and differs from it on
        // `deepseek32` and `mistral4` with a multiplier other than 1 (the reference keys that rule
        // on the arch string).
        yarn_mscale_ratio(deepseek2_arch, factor, log_mul) * (1.0 / (1.0 + 0.1 * fs_inv))
    } else {
        1.0
    };
    let attn_factor_org = yarn_attn_factor * attn_factor * (1.0 + 0.1 * fs_inv);
    attn_factor_org * (1.0 + 0.1 * log_mul * fs_inv)
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// The DeepSeek2 MLA metadata keys, as `(q_lora_rank, kv_lora_rank, key_length_mla,
    /// value_length_mla, qk_rope_dim)`; all zero on every other arch.
    pub(super) fn mla_keys(&self) -> Result<(usize, usize, usize, usize, usize)> {
        let Self {
            g,
            arch,
            deepseek2,
            deepseek32,
            glm_dsa,
            glm5_next,
            hy_v4,
            hy_v4_flash,
            mistral_large4,
            kimi_linear,
            kimi_k3,
            kimi_k31,
            bailingmoe3,
            dots3note,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // MLA metadata: shared across deepseek2/32/mistral4/glm-dsa, hy_v4/hy_v4_flash,
        // kimi-linear, kimi-k3/kimi-k31, glm5-next, bailingmoe3, and dots3note.
        let (q_lora_rank, kv_lora_rank, key_length_mla, value_length_mla, qk_rope_dim) =
            if deepseek2
                || hy_v4
                || hy_v4_flash
                || kimi_linear
                || kimi_k3
                || glm5_next
                || bailingmoe3
                || dots3note
            {
                let require_mla = deepseek32
                    || glm_dsa
                    || hy_v4
                    || hy_v4_flash
                    || mistral_large4
                    || kimi_linear
                    || kimi_k3
                    || glm5_next
                    || bailingmoe3
                    || dots3note;
                let require_q_lora =
                    deepseek32 || glm_dsa || hy_v4 || hy_v4_flash || glm5_next || dots3note;
                if require_mla {
                    // `deepseek32.cpp`, `glm-dsa.cpp`, `mistral-large4.cpp`, `hy-v4.cpp`, and
                    // `kimi-linear.cpp` all require MLA
                    // (`if (!hparams.is_mla()) throw "... architecture requires MLA"`), and
                    // `llama_hparams::is_mla()` is "both MLA head-length keys are non-zero".
                    for key in ["attention.key_length_mla", "attention.value_length_mla"] {
                        if meta_u64(g, &mk(key))?.unwrap_or(0) == 0 {
                            bail!(
                                "{arch} architecture requires MLA: {} is missing or zero",
                                mk(key)
                            );
                        }
                    }
                }
                // `deepseek32.cpp`, `glm-dsa.cpp`, and `hy-v4.cpp` read `q_lora_rank`
                // unconditionally — none of them has a "lite" variant carrying a direct `wq`.
                // `mistral-large4.cpp` and `kimi-linear.cpp` use direct `attn_q` (`is_lite = true`,
                // `q_lora_rank = 0`).
                let qlr_key = mk("attention.q_lora_rank");
                let qlr = if kimi_linear {
                    0
                } else if kimi_k31 {
                    meta_u64(g, &qlr_key)?.unwrap_or(0)
                } else if require_q_lora {
                    meta_u64(g, &qlr_key)?.with_context(|| qlr_key.clone())?
                } else {
                    meta_u64(g, &qlr_key)?.unwrap_or(0)
                };
                let qlr = model_number(&qlr_key, qlr)?;
                let kvlr_key = mk("attention.kv_lora_rank");
                let kvlr =
                    meta_u64(g, &kvlr_key)?.with_context(|| format!("{kvlr_key} missing"))?;
                let kvlr = model_number(&kvlr_key, kvlr)?;
                // No default for either MLA length: `head_k_mla`/`v_head_dim` below are derived
                // from them and nothing downstream can detect a wrong guess — the attention is
                // simply mis-shaped. llama.cpp routes a GGUF that carries neither key through
                // `is_mla() == false` (`llama_hparams::is_mla`), the unabsorbed `wkv_b` path,
                // which infr does not implement; refuse the file instead.
                let key_mla = mk("attention.key_length_mla");
                let Some(klen) = meta_u64(g, &key_mla)? else {
                    bail!("{key_mla} missing: {arch} MLA head dims cannot be derived");
                };
                let value_mla = mk("attention.value_length_mla");
                let Some(vlen) = meta_u64(g, &value_mla)? else {
                    bail!("{value_mla} missing: {arch} MLA head dims cannot be derived");
                };
                let rope_key = mk("rope.dimension_count");
                let qkr = if glm5_next {
                    let raw = meta_u64(g, &rope_key)?
                        .with_context(|| format!("{rope_key} missing (must be 0 for glm5-next)"))?;
                    if raw != 0 {
                        bail!("{rope_key} = {raw}: glm5-next MLA is nope-only and requires 0");
                    }
                    0
                } else if kimi_k3 {
                    match meta_u64(g, &rope_key)? {
                        Some(0) | None => 0,
                        Some(v) => even_rope_dimension(&rope_key, v)?,
                    }
                } else {
                    even_rope_dimension(&rope_key, meta_u64(g, &rope_key)?.unwrap_or(64))?
                };
                let klen = model_number(&key_mla, klen)?;
                let vlen = model_number(&value_mla, vlen)?;
                (qlr, kvlr, klen, vlen, qkr)
            } else {
                (0, 0, 0, 0, 0)
            };
        Ok((
            q_lora_rank,
            kv_lora_rank,
            key_length_mla,
            value_length_mla,
            qk_rope_dim,
        ))
    }

    /// DeepSeek's MoE router keys and MLA score multiplier, as `(expert_gating_func,
    /// expert_weights_norm, rope_yarn_log_mul)`.
    pub(super) fn moe_gating_keys(&self) -> Result<(u8, bool, f32)> {
        let Self {
            g,
            deepseek2,
            deepseek32,
            deepseek4,
            glm_dsa,
            glm5_next,
            hy_v4,
            hy_v4_flash,
            mistral_large4,
            kimi_linear,
            kimi_k3,
            bailingmoe3,
            dots3note,
            lfm2_moe,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let (expert_gating_func, expert_weights_norm, rope_yarn_log_mul) = if deepseek2
            || deepseek4
            || hy_v4
            || hy_v4_flash
            || kimi_linear
            || kimi_k3
            || glm5_next
            || bailingmoe3
            || dots3note
            || lfm2_moe
        {
            // deepseek2 tolerates the key's absence (0), which the MoE mapping below fills in by
            // `deepseek2.cpp`'s rule for files written before the key existed; `glm-dsa.cpp`
            // defaults absent/0 to SIGMOID; `hy-v4.cpp` aborts on `NONE = 0` when MoE layers
            // are present. `deepseek32.cpp`, `mistral-large4.cpp`, `deepseek4.cpp`,
            // `kimi-linear.cpp`, `kimi-k3.cpp`, `bailingmoe3.cpp`, `dots3note.cpp`, and
            // `lfm2moe.cpp` require the key.
            let gf = if deepseek32
                || deepseek4
                || mistral_large4
                || kimi_linear
                || kimi_k3
                || bailingmoe3
                || dots3note
                || lfm2_moe
            {
                let key = mk("expert_gating_func");
                let gf = meta_u8(g, &key)?.with_context(|| format!("{key} missing"))?;
                // An explicit 0 is "no gating function": the reference keeps it, and
                // `build_moe_ffn` (`llama-graph.cpp`) aborts on it at the first MoE layer, so
                // llama.cpp cannot run the file. (deepseek4 refuses every value but
                // sqrt-softplus further down.)
                if (deepseek32
                    || mistral_large4
                    || kimi_linear
                    || kimi_k3
                    || bailingmoe3
                    || dots3note
                    || lfm2_moe)
                    && gf == 0
                {
                    bail!("{key} = 0 names no gating function (llama.cpp aborts on it)");
                }
                gf
            } else {
                meta_u8(g, &mk("expert_gating_func"))?.unwrap_or(0)
            };
            let norm = if kimi_linear || lfm2_moe {
                true
            } else {
                meta_bool(g, &mk("expert_weights_norm"))?.unwrap_or(false)
            };
            // `yarn_log_multiplier` is the input to deepseek2's MLA score mscale. Neither V4,
            // `glm-dsa.cpp`, nor `hy-v4.cpp` reads it, so leave it at 0.0 for them.
            // `mistral-large4.cpp` reads it raw without `deepseek2`'s `0.1` scaling fix.
            let mut ylm = if deepseek2 && !glm_dsa {
                meta_f64(g, &mk("rope.scaling.yarn_log_multiplier"))?.unwrap_or(0.0) as f32
            } else {
                0.0
            };
            if ylm != 0.0 && !mistral_large4 {
                ylm /= 0.1_f32; // convert-script fix
            }
            (gf, norm, ylm)
        } else {
            (0, false, 0.0)
        };
        Ok((expert_gating_func, expert_weights_norm, rope_yarn_log_mul))
    }

    /// Refuse a DeepSeek MLA file whose rope magnitude or score scale has a square that is not
    /// finite.
    pub(super) fn check_mla_rope(
        &self,
        rope_scaling_yarn: bool,
        rope_yarn_ext_factor: f32,
        rope_yarn_attn_factor: f32,
        rope_scaling_factor: f32,
        rope_yarn_log_mul: f32,
        rope_attn_factor: f32,
    ) -> Result<()> {
        let Self {
            arch, deepseek2, ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        if deepseek2 {
            let m = mla_rope_mscale(
                arch == crate::arch::DEEPSEEK2,
                rope_scaling_yarn,
                rope_yarn_ext_factor,
                rope_yarn_attn_factor,
                rope_scaling_factor,
                rope_yarn_log_mul,
                rope_attn_factor,
            );
            // The runner applies the magnitude as its square (`Config::mla_rope_magnitude`,
            // `mla_q_rope_gain`); a square that is not finite would put NaN or infinity into every
            // score. NaN fails this too.
            if !(m * m).is_finite() {
                bail!(
                    "{arch} MLA rope: ggml_rope_ext would scale the rotary halves of Q and K by \
                     {m} ({} = {rope_attn_factor}, {} = {}, {} = {rope_scaling_factor}, {} = \
                     {rope_yarn_attn_factor}, YaRN {})",
                    mk("rope.scaling.attn_factor"),
                    mk("rope.scaling.yarn_log_multiplier"),
                    rope_yarn_log_mul * 0.1,
                    mk("rope.scaling.factor"),
                    mk("rope.scaling.yarn_attn_factor"),
                    if rope_scaling_yarn { "on" } else { "off" },
                );
            }
            let s = mla_score_mscale(
                arch == crate::arch::DEEPSEEK2,
                rope_scaling_yarn,
                rope_yarn_ext_factor,
                rope_yarn_attn_factor,
                rope_scaling_factor,
                rope_yarn_log_mul,
                rope_attn_factor,
            );
            if !(s * s).is_finite() {
                bail!(
                    "{arch} MLA rope: the attention scores would be scaled by the square of {s} \
                     ({} = {}, {} = {rope_scaling_factor}, {} = {rope_attn_factor}, {} = \
                     {rope_yarn_attn_factor})",
                    mk("rope.scaling.yarn_log_multiplier"),
                    rope_yarn_log_mul * 0.1,
                    mk("rope.scaling.factor"),
                    mk("rope.scaling.attn_factor"),
                    mk("rope.scaling.yarn_attn_factor"),
                );
            }
        }
        Ok(())
    }

    /// The MLA per-head dims, as `(head_k_mla, v_head_dim)`; zero on every other arch.
    pub(super) fn mla_head_dims(
        &self,
        key_length_mla: usize,
        value_length_mla: usize,
        qk_rope_dim: usize,
    ) -> Result<(usize, usize)> {
        let deepseek2 = self.deepseek2
            || self.hy_v4
            || self.hy_v4_flash
            || self.kimi_linear
            || self.kimi_k3
            || self.glm5_next
            || self.bailingmoe3
            || self.dots3note;
        // MLA per-head dims, derived exactly as the reference does (`src/models/deepseek2.cpp`
        // and `llama_hparams::n_embd_head_v_mla`): the NOPE width is the full per-head key width
        // minus the rotary part, and the V width is the GGUF key verbatim.
        let (head_k_mla, v_head_dim) = if deepseek2 {
            // Mirrors `GGML_ASSERT(n_embd_head_qk_nope >= 1)`. Clamping instead would hand the
            // MLA kernels a one-wide NOPE dim and produce garbage with no error.
            let Some(qk_nope) = key_length_mla
                .checked_sub(qk_rope_dim)
                .filter(|nope| *nope > 0)
            else {
                bail!(
                    "{} MLA: attention.key_length_mla ({key_length_mla}) must exceed \
                     rope.dimension_count ({qk_rope_dim})",
                    self.arch
                );
            };
            if value_length_mla == 0 {
                bail!(
                    "{} MLA: attention.value_length_mla must be positive",
                    self.arch
                );
            }
            (qk_nope, value_length_mla)
        } else {
            (0, 0)
        };
        Ok((head_k_mla, v_head_dim))
    }

    /// DeepSeek and `hy_v3` group-limited routing keys, as
    /// `(n_expert_groups, n_expert_groups_used)`.
    pub(super) fn expert_groups(&self) -> Result<(u32, u32)> {
        let Self {
            g,
            deepseek2,
            hy_v3,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        let n_expert_groups = if deepseek2 || hy_v3 {
            meta_u32(g, &mk("expert_group_count"))?.unwrap_or(0)
        } else {
            0
        };
        let n_expert_groups_used = if deepseek2 || hy_v3 {
            meta_u32(g, &mk("expert_group_used_count"))?.unwrap_or(0)
        } else {
            0
        };
        Ok((n_expert_groups, n_expert_groups_used))
    }

    /// The DeepSeek / GLM-DSA / Mistral-Large-4 lightning indexer's `(head_count, key_length,
    /// top_k)`.
    pub(super) fn indexer_keys(&self) -> Result<(usize, usize, usize)> {
        let Self {
            g,
            deepseek32,
            deepseek4,
            glm_dsa,
            glm5_next,
            hy_v4,
            mistral_large4,
            kimi_k31,
            dots3note,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // Lightning indexer (V3.2, V4, GLM-DSA, GLM5-Next, Mistral Large 4, and Dots3Note require
        // all three keys; Kimi-K3.1 requires them when `top_k > 0`; `hy_v4` enables optionally).
        let (indexer_n_head, indexer_head_size, indexer_top_k) =
            if deepseek32 || deepseek4 || glm_dsa || glm5_next || mistral_large4 || dots3note {
                let ix = |k: &str| -> Result<usize> {
                    let key = mk(k);
                    let v = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
                    positive_model_dimension(&key, v)
                };
                (
                    ix("attention.indexer.head_count")?,
                    ix("attention.indexer.key_length")?,
                    ix("attention.indexer.top_k")?,
                )
            } else if kimi_k31 {
                let req_num = |k: &str| -> Result<usize> {
                    let key = mk(k);
                    let v = meta_u64(g, &key)?.with_context(|| format!("{key} missing"))?;
                    model_number(&key, v)
                };
                let top_k = req_num("attention.indexer.top_k")?;
                let nh = req_num("attention.indexer.head_count")?;
                let hd = req_num("attention.indexer.key_length")?;
                if top_k > 0 && (nh == 0 || hd == 0) {
                    bail!(
                        "{}: {} ({nh}) and {} ({hd}) must be positive when {} = {top_k}",
                        self.arch,
                        mk("attention.indexer.head_count"),
                        mk("attention.indexer.key_length"),
                        mk("attention.indexer.top_k"),
                    );
                }
                (nh, hd, top_k)
            } else if hy_v4 {
                let top_k = self.opt_number("attention.indexer.top_k")?;
                if top_k > 0 {
                    (
                        self.opt_number("attention.indexer.head_count")?,
                        self.opt_number("attention.indexer.key_length")?,
                        top_k,
                    )
                } else {
                    (0, 0, 0)
                }
            } else {
                (0, 0, 0)
            };
        Ok((indexer_n_head, indexer_head_size, indexer_top_k))
    }

    /// Hold the lightning indexer's key width to what its heads carry: even, the indexer cache
    /// being read as packed pairs, and wide enough for the rope. V3.2's indexer head is
    /// `[rope | nope]` with a non-rotary part; `glm-dsa`, `mistral-large4`, and V4 allow
    /// `indexer_head_size == rope_dim` (every dim rotated).
    pub(super) fn check_indexer_width(
        &self,
        indexer_head_size: usize,
        rope_dim: usize,
        compress_ratios: &[usize],
    ) -> Result<()> {
        let Self {
            deepseek32,
            deepseek4,
            deepseek41,
            glm_dsa,
            mistral_large4,
            dots3note,
            ..
        } = *self;
        if !deepseek32 && !deepseek4 && !glm_dsa && !mistral_large4 && !dots3note {
            return Ok(());
        }
        let key = self.mk("attention.indexer.key_length");
        let rope_key = self.mk("rope.dimension_count");
        if !indexer_head_size.is_multiple_of(2) {
            bail!("{key} = {indexer_head_size} must be even");
        }
        if deepseek32 && indexer_head_size <= rope_dim {
            bail!("{key} = {indexer_head_size} must exceed {rope_key} = {rope_dim}");
        }
        let has_indexed_tier = if deepseek41 {
            compress_ratios.iter().any(|&r| r != 0)
        } else {
            compress_ratios.contains(&4)
        };
        if ((deepseek4 && has_indexed_tier) || glm_dsa || mistral_large4 || dots3note)
            && indexer_head_size < rope_dim
        {
            bail!("{key} = {indexer_head_size} is narrower than {rope_key} = {rope_dim}");
        }
        Ok(())
    }

    /// `{arch}.{k}` as one value per layer, or `None` when the file omits it.
    pub(super) fn clamp_arr(
        &self,
        k: &str,
        n_layer_all: usize,
        n_layer: usize,
    ) -> Result<Option<Vec<f32>>> {
        let g = self.g;
        let mk = |k: &str| self.mk(k);
        Ok(meta_f32_per_layer(g, &mk(k), n_layer_all)?.map(|mut v| {
            v.truncate(n_layer);
            v
        }))
    }

    /// deepseek4's count hyperparameters, as `(o_group_count, o_lora_rank, hc_mult,
    /// hc_sinkhorn_iters, hash_layer_count)`; zero on every other arch.
    pub(super) fn v4_counts(&self) -> Result<(usize, usize, usize, usize, usize)> {
        let deepseek4 = self.deepseek4;
        let req_u64 = |k: &str| self.req_u64(k);
        let req_dim = |k: &str| self.req_dim(k);
        // Widths that shape a tensor (`hc_dim = hc_mult * n_embd`, `wo_a`'s group split, `wo_b`'s
        // `o_groups * o_lora_rank` input) are held to positive; a zero would divide by zero or
        // silently collapse a dimension. The remaining three are counts and an epsilon, where zero
        // is a legal — if degenerate — value, so they are only required to be PRESENT.
        let (o_group_count, o_lora_rank, hc_mult, hc_sinkhorn_iters, hash_layer_count) =
            if deepseek4 {
                (
                    req_dim("attention.output_group_count")?,
                    req_dim("attention.output_lora_rank")?,
                    req_dim("hyper_connection.count")?,
                    loop_count(
                        &self.mk("hyper_connection.sinkhorn_iterations"),
                        req_u64("hyper_connection.sinkhorn_iterations")?,
                    )?,
                    model_number(&self.mk("hash_layer_count"), req_u64("hash_layer_count")?)?,
                )
            } else {
                (0, 0, 0, 0, 0)
            };
        Ok((
            o_group_count,
            o_lora_rank,
            hc_mult,
            hc_sinkhorn_iters,
            hash_layer_count,
        ))
    }

    /// deepseek4's `(compress_rope_theta, hc_eps)`; zero on every other arch.
    pub(super) fn v4_floats(&self) -> Result<(f32, f32)> {
        let deepseek4 = self.deepseek4;
        let req_f32 = |k: &str| self.req_f32(k);
        let (compress_rope_theta, hc_eps) = if deepseek4 {
            (
                req_f32("attention.compress_rope_freq_base")?,
                req_f32("hyper_connection.epsilon")?,
            )
        } else {
            (0.0, 0.0)
        };
        Ok((compress_rope_theta, hc_eps))
    }

    /// deepseek4's per-layer compression ratios (`Config::compress_ratios`); empty on every
    /// other arch.
    pub(super) fn compress_ratios(&self, n_layer: usize) -> Result<Vec<usize>> {
        let Self {
            g,
            deepseek4,
            deepseek41,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // `compress_ratios` is the master per-layer switch (see `Config::compress_ratios`). The
        // reference reads the array length FIRST and throws when it is shorter than `block_count`,
        // because `load_arch_tensors` then indexes `[il]` for every layer; the extra entries a
        // longer array carries are simply unused, which is why this takes a prefix rather than
        // demanding an exact length.
        let compress_ratios: Vec<usize> = if deepseek4 {
            let key = mk("attention.compress_ratios");
            let arr = g
                .metadata()
                .get(&key)
                .and_then(MetaValue::as_arr)
                .with_context(|| format!("{key} missing (or not an array)"))?;
            if arr.len() < n_layer {
                bail!(
                    "{key} is shorter than block_count: {} entries for {n_layer} layers",
                    arr.len()
                );
            }
            arr[..n_layer]
                .iter()
                .enumerate()
                .map(|(il, v)| {
                    let r = v.as_u64().unwrap_or(u64::MAX) as usize;
                    if deepseek41 {
                        if !matches!(r, 0..=2) {
                            bail!("{key}[{il}] = {v:?} is not one of 0, 1, 2");
                        }
                    } else if !matches!(r, 0 | 4 | 128) {
                        // `deepseek4.cpp::load_arch_tensors`: "DeepSeek-V4 loader only supports
                        // compression ratios 0, 4, and 128".
                        bail!("{key}[{il}] = {v:?} is not one of 0, 4, 128");
                    }
                    Ok(r)
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        Ok(compress_ratios)
    }

    /// deepseek4's and step35's `(swiglu_clamp_exp, swiglu_clamp_shexp)`; empty on every other
    /// arch.
    pub(super) fn swiglu_clamps(
        &self,
        n_layer_all: usize,
        n_layer: usize,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let deepseek4 = self.deepseek4;
        let glm5_next = self.glm5_next;
        let step35 = self.step35;
        let mk = |k: &str| self.mk(k);
        let clamp_arr = |k: &str| self.clamp_arr(k, n_layer_all, n_layer);
        // `get_key_or_arr(.., n_layer_all)` in the reference: ONE scalar broadcast to every layer, or a
        // per-layer array. `swiglu_clamp_shexp` is the same key with `required = 0` and falls back
        // to the routed clamp when absent on `deepseek4` / `glm5_next`, or defaults to `0.0` on
        // `step35` (matching `llama-model.cpp` where both arrays are zero-filled before
        // `load_arch_hparams`). The reference sizes it by `n_layer_all` (`block_count`), so that
        // is the length checked; only the first `n_layer` entries are layers infr runs.
        let (swiglu_clamp_exp, swiglu_clamp_shexp) = if deepseek4 {
            let key = mk("swiglu_clamp_exp");
            let exp = clamp_arr("swiglu_clamp_exp")?.with_context(|| format!("{key} missing"))?;
            let shexp = match clamp_arr("swiglu_clamp_shexp")? {
                Some(v) => v,
                None => exp.clone(),
            };
            (exp, shexp)
        } else if glm5_next {
            let exp = clamp_arr("swiglu_clamp_exp")?.unwrap_or_else(|| vec![0.0; n_layer]);
            let shexp = match clamp_arr("swiglu_clamp_shexp")? {
                Some(v) => v,
                None => exp.clone(),
            };
            (exp, shexp)
        } else if step35 {
            let exp = clamp_arr("swiglu_clamp_exp")?.unwrap_or_else(|| vec![0.0; n_layer]);
            let shexp = clamp_arr("swiglu_clamp_shexp")?.unwrap_or_else(|| vec![0.0; n_layer]);
            (exp, shexp)
        } else {
            (Vec::new(), Vec::new())
        };
        Ok((swiglu_clamp_exp, swiglu_clamp_shexp))
    }

    /// The deepseek4 router and the keys it requires; nothing on every other arch.
    pub(super) fn check_v4_keys(&self, expert_gating_func: u8) -> Result<()> {
        let Self { g, deepseek4, .. } = *self;
        let mk = |k: &str| self.mk(k);
        if deepseek4 {
            // `deepseek4.cpp::load_arch_hparams` throws on anything but sqrt-softplus. That is not
            // a placeholder for "the others are untested": the router this arch was trained with is
            // the one that must run, and every other value here names a DIFFERENT function.
            const SQRT_SOFTPLUS: u8 = 4;
            if expert_gating_func != SQRT_SOFTPLUS {
                bail!(
                    "deepseek4 requires sqrt-softplus MoE scoring ({}={SQRT_SOFTPLUS}); got {}",
                    mk("expert_gating_func"),
                    expert_gating_func
                );
            }
            // Keys the reference requires that the SHARED parses further down would otherwise
            // default silently — and each default is wrong in a way nothing downstream can detect:
            // `expert_weights_scale` falls back to unscaled, `expert_feed_forward_length` falls
            // back to `n_ff / n_used`, and `attention.layer_norm_rms_epsilon` falls back to the
            // generic 1e-5.
            for key in [
                "attention.layer_norm_rms_epsilon",
                "expert_feed_forward_length",
                "expert_shared_count",
                "expert_weights_scale",
                "expert_weights_norm",
            ] {
                let key = mk(key);
                if g.metadata().get(&key).is_none() {
                    bail!("{key} missing");
                }
            }
        }
        Ok(())
    }

    /// Whether a DeepSeek2 file is the "lite" variant.
    pub(super) fn is_lite(&self) -> bool {
        let Self {
            g,
            deepseek2,
            deepseek32,
            glm_dsa,
            mistral_large4,
            kimi_linear,
            kimi_k3,
            bailingmoe3,
            ..
        } = *self;
        // DeepSeek2 "lite" detection: the direct `wq` is present instead of the
        // wq_a/q_a_norm/wq_b LoRA triple — a tensor-presence test, per docs/models/deepseek.md § Stage 2.
        // llama.cpp reaches the same conclusion from a layer-count table
        // (`deepseek2.cpp::load_arch_hparams`), which misclassifies any other model with the same
        // depth; the tensors say it directly.
        // Neither V3.2 nor GLM-DSA is ever lite — both read `q_lora_rank` unconditionally and have
        // no `attn_q` arm — while Mistral Large 4 and Kimi-Linear always use direct `attn_q`
        // (`is_lite = true`), and Kimi-K3 / K3.1 / BailingMoe3 check whether any MLA layer carries
        // `attn_q_a_norm.weight`.
        if mistral_large4 || kimi_linear {
            return true;
        }
        if kimi_k3 {
            return super::kimi_k3::kimi_k3_is_lite(g);
        }
        if bailingmoe3 {
            return super::bailingmoe3::bailingmoe3_is_lite(g);
        }
        deepseek2
            && !deepseek32
            && !glm_dsa
            && g.tensors().iter().any(|t| t.name == "blk.0.attn_q.weight")
    }

    /// `(attn_temp_scale, attn_temp_floor_scale)`: the attention temperature of a `deepseek2`
    /// or `mistral3` file (`n_ctx_train` is the latter's fallback floor scale).
    pub(super) fn attn_temperature(&self, n_ctx_train: usize) -> Result<(f32, u32)> {
        let Self {
            g,
            deepseek2,
            deepseek32,
            glm_dsa,
            mistral_large4,
            mistral3,
            ..
        } = *self;
        if mistral3 {
            return self.mistral3_temperature(n_ctx_train);
        }
        let mk = |k: &str| self.mk(k);
        // See `Config::attn_temp_scale`. Neither `deepseek32.cpp`, `glm-dsa.cpp`, nor
        // `mistral-large4.cpp` uses `Op::AttnTemp` (`mistral-large4` uses per-head `Op::Ssmax`),
        // so only `deepseek2` / `mistral4` check these keys.
        let (attn_temp_scale, attn_temp_floor_scale) = if deepseek2
            && !deepseek32
            && !glm_dsa
            && !mistral_large4
        {
            let scale_key = mk("attention.temperature_scale");
            match meta_f64(g, &scale_key)? {
                Some(scale) if scale != 0.0 => {
                    let len_key = mk("attention.temperature_length");
                    // `llm_graph_input_attn_temp::set_input` asserts a nonzero floor scale.
                    let len = meta_u64(g, &len_key)?.unwrap_or(0);
                    if len == 0 {
                        bail!(
                            "{scale_key} = {scale} needs a positive {len_key} (the position the \
                             attention temperature starts from); the file has none"
                        );
                    }
                    let Ok(len) = u32::try_from(len) else {
                        bail!("{len_key} = {len} does not fit the reference's u32");
                    };
                    (scale as f32, len)
                }
                _ => (0.0, 0),
            }
        } else {
            (0.0, 0)
        };
        Ok((attn_temp_scale, attn_temp_floor_scale))
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// deepseek4's per-layer compression ratio (`{arch}.attention.compress_ratios[il]`) — the
    /// master switch over which caches and which tensors layer `il` has. One of `{0, 4, 128}`;
    /// `0` for every layer of every other arch, which is also what a ratio-0 V4 layer means (pure
    /// sliding window, no compressor).
    pub fn layer_compress_ratio(&self, il: usize) -> usize {
        self.compress_ratios.get(il).copied().unwrap_or(0)
    }

    /// deepseek4: whether layer `il` is HASH-routed — it carries a `ffn_gate_tid2eid` token-id →
    /// expert-id table and NO `exp_probs_b` router bias. `false` for every layer of every other
    /// arch (`hash_layer_count == 0`).
    pub fn is_hash_moe_layer(&self, il: usize) -> bool {
        !self.deepseek41 && il < self.hash_layer_count
    }

    /// deepseek4: the per-pair rope frequency divisors (`rope_dim / 2` floats) of every rope on a
    /// COMPRESSED layer (ratio 4 or 128), at base [`Config::compress_rope_theta`]. `None` for
    /// every other arch. The compressed-layer emit applies it through `Op::Rope::freq_factors` (the runner's
    /// `yarn_ff` Input); ratio-0 layers rope plain at [`Config::rope_theta`] (`deepseek4.cpp`
    /// passes them `freq_scale = 1` and `ext_factor = 0`).
    ///
    /// How the reference's rope maps onto `Op::Rope`. `deepseek4.cpp` ropes the query, the kv
    /// row, the attention output's de-rope, each compressed row and the indexer query of a
    /// compressed layer with `ggml_rope_ext(…, n_rot, rope_type, n_ctx_orig,
    /// compress_rope_base, freq_scale, ext_factor, dsv4_rope_attn_factor(freq_scale, ext_factor),
    /// beta_fast, beta_slow)` and no `freq_factors` tensor, then `ggml_rope_set_offset(…, nope)`:
    /// - **Angle.** `freq_scale = 1/rope.scaling.factor`; `ext_factor` is 1 for a `"yarn"` file
    ///   and 0 otherwise; the betas are `llama_hparams`' defaults. With `ext_factor = 1`, ggml's
    ///   `rope_yarn` angle is the plain angle divided by `yarn_freq_divisors`' entry (the same
    ///   real number; the f32 roundings differ), which is what `Op::Rope::freq_factors` divides
    ///   by (pair `p`, angle `pos · theta^(-2p/rope_dim) / ff[p]`), with
    ///   `theta = compress_rope_theta`. With `ext_factor = 0` the angle is `freq_scale · θe`, a
    ///   uniform divisor of `1/freq_scale`. The divisor is the whole of what `freq_factors`
    ///   expects: the reference passes no `freq_factors` tensor of its own to multiply in.
    /// - **Magnitude.** None is left over: ggml multiplies cos and sin by `attn_factor`, and by
    ///   `1 + 0.1·ln(1/freq_scale)` when `ext_factor != 0`; `dsv4_rope_attn_factor` is the
    ///   reciprocal of that second factor (or 1 when `ext_factor == 0`), so the product is 1 up
    ///   to one f32 rounding — and `Op::Rope` applies no magnitude at all.
    /// - **Pairing and span.** `llama_model::rope_type` puts DEEPSEEK4 in the NORM group, so
    ///   `Op::Rope { neox: false }` (adjacent pairs). `ggml_rope_set_offset(nope)` rotates the
    ///   LAST `n_rot` dims of each head (`[nope, nope + n_rot)`), so the head's tail is gathered
    ///   to a packed `rope_dim`-wide row first, as the ratio-0 arm already does.
    /// - **Width.** Every one of those ropes rotates `hparams.n_rot()` dims, the indexer's too, so
    ///   one vector of `rope_dim / 2` divisors serves all of them.
    pub fn dsv4_compressed_rope_divisors(&self) -> Option<Vec<f32>> {
        if !self.deepseek4 {
            return None;
        }
        let pairs = self.rope_dim / 2;
        Some(if self.rope_scaling_yarn {
            yarn_freq_divisors(
                self.rope_dim,
                self.compress_rope_theta,
                self.rope_scaling_orig_ctx,
                self.rope_scaling_factor,
                YARN_EXT_FACTOR,
                self.rope_yarn_beta_fast,
                self.rope_yarn_beta_slow,
            )
        } else {
            let freq_scale = 1.0 / self.rope_scaling_factor;
            vec![1.0 / freq_scale; pairs]
        })
    }

    /// The magnitude ggml's rope gives a DeepSeek MLA model's rotary halves — `q_pe`, `k_pe` and
    /// V3.2's indexer q/k (`mla_rope_mscale`); `1.0` for every non-MLA model. infr's ropes take
    /// frequency divisors only, so the runner applies it itself: `m` on both the query's and the
    /// key's rotary half is `m²` on the query's alone, because the key's rotary half reaches
    /// nothing but its dot product with the query's.
    pub fn mla_rope_magnitude(&self) -> f32 {
        if !self.deepseek2 {
            return 1.0;
        }
        mla_rope_mscale(
            self.deepseek2_arch,
            self.rope_scaling_yarn,
            self.rope_yarn_ext_factor,
            self.rope_yarn_attn_factor,
            self.rope_scaling_factor,
            self.rope_yarn_log_mul,
            self.rope_attn_factor,
        )
    }
}
