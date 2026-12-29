//! Rotary-embedding parameters: their validators, the file's scaling and the run-time YaRN.

use super::dimensions::positive_model_dimension;
use super::{ArchCtx, Config};
use crate::yarn::{YARN_BETA_FAST, YARN_BETA_SLOW, YARN_EXT_FACTOR, Yarn};
use crate::{meta_f64, meta_u64, meta_value_kind};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_core::config::RopeCfg;
use infr_core::loader::MetaValue;
use infr_gguf::Gguf;

/// A rotary dimension count (`rope.dimension_count` or `rope.dimension_count_swa`): positive,
/// fits 32 bits, and even (RoPE rotates pairs of dimensions).
pub(super) fn even_rope_dimension(key: &str, value: u64) -> Result<usize> {
    let dim = positive_model_dimension(key, value)?;
    if !dim.is_multiple_of(2) {
        bail!("{key} = {dim} must be even (RoPE rotates pairs of dimensions)");
    }
    Ok(dim)
}

/// [`even_rope_dimension`] additionally bounded by the attention head width `head_dim`: rotating
/// more dims than the head carries reads past the head (and overflows `permute_rows` / `Dsv4Rope`).
pub(super) fn rope_dimension_count(key: &str, value: u64, head_dim: usize) -> Result<usize> {
    let dim = even_rope_dimension(key, value)?;
    if dim > head_dim {
        bail!("{key} ({dim}) exceeds head_dim ({head_dim})");
    }
    Ok(dim)
}

/// The YaRN fields of a file's rope scaling, each the value of the [`Config`] field its name ends.
pub(super) struct RopeScaling {
    pub(super) yarn: bool,
    pub(super) factor: f32,
    pub(super) orig_ctx: usize,
    pub(super) attn_factor: f32,
    pub(super) beta_fast: f32,
    pub(super) beta_slow: f32,
    pub(super) ext_factor: f32,
    pub(super) yarn_attn_factor: f32,
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl ArchCtx<'_> {
    /// The YaRN fields of the file's rope scaling.
    pub(super) fn rope_scaling(
        &self,
        n_ctx_train: usize,
        yarn_file: Option<Yarn>,
    ) -> Result<RopeScaling> {
        let Self {
            g,
            deepseek2,
            deepseek4,
            ..
        } = *self;
        let mk = |k: &str| self.mk(k);
        // DeepSeek V2+ YaRN: `rope.scaling.type` (string; `"yarn"` enables the full frequency
        // ramp), `rope.scaling.factor` (the interpolate factor; llama.cpp defaults it to 1.0 when
        // the GGUF omits it), and `rope.scaling.original_context_length` (the corr_dim ramp's
        // `n_ctx_orig`; absent or zero, it falls back to `context_length` like llama.cpp's
        // `n_ctx_orig_yarn`).
        // `rope.scaling.attn_factor` and the two ramp corners come along here: all three feed the
        // same YaRN arithmetic (`seam::runner`'s `yarn_ff` ramp and `mla_scale`), and their
        // defaults are llama.cpp's `llama_hparams` initializers. `llama_model_base::load_hparams`
        // reads the corners (`rope.scaling.yarn_beta_fast` / `_slow`) for every arch. `mistral4`
        // takes them from the file, and `rope.scaling.yarn_ext_factor` / `yarn_attn_factor` with
        // them; the `deepseek2` and `deepseek32` arch strings keep the defaults, an open owner
        // decision (docs/backlog/rope-scaling-left.md).
        let scaling = if deepseek2 {
            let type_key = mk("rope.scaling.type");
            let yarn = match g.metadata().get(&type_key) {
                None => false,
                Some(v) => {
                    let Some(s) = v.as_str() else {
                        bail!("{type_key} is {}, not a string", meta_value_kind(v));
                    };
                    s == "yarn"
                }
            };
            // `load_hparams` takes the factor from `rope.scaling.factor`, else the older
            // `rope.scale_linear`, and reads an absent or zero one as no scaling.
            let mut factor_key = mk("rope.scaling.factor");
            let mut factor = meta_f64(g, &factor_key)?;
            if factor.is_none() {
                factor_key = mk("rope.scale_linear");
                factor = meta_f64(g, &factor_key)?;
            }
            let factor = factor.filter(|&f| f != 0.0).unwrap_or(1.0) as f32;
            // Its logarithm and reciprocal reach the score scale and the frequencies for every type
            // but `"none"`, under which llama.cpp never scales. An absent type is `linear` there,
            // which infr refuses with a factor (`refuse_unapplied_rope`).
            let scales = g.metadata().get(&type_key).and_then(MetaValue::as_str) != Some("none");
            let usable = factor > 0.0 && factor.is_finite() && (1.0 / factor).is_finite();
            if scales && !usable {
                bail!(
                    "{factor_key} = {factor} is not a finite positive number with a finite \
                     reciprocal"
                );
            }
            let orig_ctx = meta_u64(g, &mk("rope.scaling.original_context_length"))?
                .filter(|&n| n != 0)
                .map_or(n_ctx_train, |n| n as usize);
            let attn_factor = meta_f64(g, &mk("rope.scaling.attn_factor"))?.unwrap_or(1.0) as f32;
            let knob = |key: &str, default: f32| -> Result<f32> {
                if self.arch != crate::arch::MISTRAL4 && !self.mistral_large4 {
                    return Ok(default);
                }
                Ok(meta_f64(g, &mk(key))?.map_or(default, |b| b as f32))
            };
            // `llama-context.cpp` reads a negative extrapolation factor as unset, which a `"yarn"`
            // type resolves to 1 and every other to 0.
            let unset_ext = if yarn { YARN_EXT_FACTOR } else { 0.0 };
            let ext_factor = knob("rope.scaling.yarn_ext_factor", -1.0)?;
            if !ext_factor.is_finite() {
                bail!(
                    "{} = {ext_factor} is not a finite number",
                    mk("rope.scaling.yarn_ext_factor")
                );
            }
            RopeScaling {
                yarn,
                factor,
                orig_ctx,
                attn_factor,
                beta_fast: knob("rope.scaling.yarn_beta_fast", YARN_BETA_FAST)?,
                beta_slow: knob("rope.scaling.yarn_beta_slow", YARN_BETA_SLOW)?,
                ext_factor: if ext_factor < 0.0 {
                    unset_ext
                } else {
                    ext_factor
                },
                yarn_attn_factor: knob("rope.scaling.yarn_attn_factor", 1.0)?,
            }
        } else if deepseek4 {
            // V4 reads only what the generic `llama_model::load_hparams` reads — no deepseek4
            // loader key touches rope scaling — and applies it on the compressed tiers alone
            // (`Config::dsv4_compressed_rope_divisors`). Absent, the type is `"linear"` and the
            // factor 0, i.e. no scaling; `"none"` forces `freq_scale = 1` whatever the factor
            // (`llama-context.cpp`); an unknown string trips the reference's
            // `GGML_ASSERT(rope_scaling_type_train != UNSPECIFIED)`. `longrope` is a type the
            // reference knows and V4 does not use, so it is refused here rather than given a
            // meaning no file has been checked against.
            let type_key = mk("rope.scaling.type");
            let ty = match g.metadata().get(&type_key) {
                None => "linear",
                Some(v) => {
                    let Some(s) = v.as_str() else {
                        bail!("{type_key} is {}, not a string", meta_value_kind(v));
                    };
                    s
                }
            };
            let factor = match meta_f64(g, &mk("rope.scaling.factor"))? {
                Some(f) => Some(f),
                None => meta_f64(g, &mk("rope.scale_linear"))?,
            }
            .unwrap_or(0.0) as f32;
            let factor = if factor == 0.0 { 1.0 } else { factor };
            let (yarn, factor) = match ty {
                "yarn" => (true, factor),
                "linear" => (false, factor),
                "none" => (false, 1.0),
                other => bail!("{type_key} = {other:?}: deepseek4 supports none, linear and yarn"),
            };
            let orig_ctx = meta_u64(g, &mk("rope.scaling.original_context_length"))?
                .filter(|&n| n != 0)
                .map_or(n_ctx_train, |n| n as usize);
            // `rope.scaling.attn_factor` is not read: `deepseek4.cpp` passes its own
            // `dsv4_rope_attn_factor` to every rope instead of `cparams.yarn_attn_factor`, the
            // only place that key lands. Nor are the beta keys read here.
            RopeScaling {
                yarn,
                factor,
                orig_ctx,
                attn_factor: 1.0,
                beta_fast: YARN_BETA_FAST,
                beta_slow: YARN_BETA_SLOW,
                ext_factor: 0.0,
                yarn_attn_factor: 1.0,
            }
        } else if let Some(y) = yarn_file {
            RopeScaling {
                yarn: true,
                factor: y.factor,
                orig_ctx: y.orig_ctx,
                attn_factor: y.attn_factor,
                beta_fast: y.beta_fast,
                beta_slow: y.beta_slow,
                ext_factor: y.ext_factor,
                yarn_attn_factor: y.attn_override,
            }
        } else {
            RopeScaling {
                yarn: false,
                factor: 1.0,
                orig_ctx: 0,
                attn_factor: 1.0,
                beta_fast: YARN_BETA_FAST,
                beta_slow: YARN_BETA_SLOW,
                ext_factor: 0.0,
                yarn_attn_factor: 1.0,
            }
        };
        Ok(scaling)
    }
}

#[cfg_attr(feature = "profile", infr_prof::instrument)]
impl Config {
    /// RoPE base for layer `il`: gemma3 SWA (local) layers use the smaller `swa_rope_theta`, full
    /// (global) layers use `rope_theta`. Non-gemma models return `rope_theta` for every layer.
    pub fn layer_rope_theta(&self, il: usize) -> f32 {
        if self.is_swa_layer(il) {
            self.swa_rope_theta
        } else {
            self.rope_theta
        }
    }

    /// RoPE rotation dim for layer `il` (gemma4 SWA vs full; uniform elsewhere).
    pub fn layer_rope_dim(&self, il: usize) -> usize {
        if self.is_swa_layer(il) {
            self.rope_dim_swa
        } else {
            self.rope_dim
        }
    }

    /// The YaRN of a model that applies it on the generic rope, declared by its file
    /// (`Yarn::declared`) or asked for at run time (`Yarn::opt_in`): not DeepSeek's or
    /// `mistral4`'s, which have their own magnitude and ramp.
    pub(super) fn generic_yarn(&self) -> Option<Yarn> {
        (self.rope_scaling_yarn && !self.deepseek2 && !self.deepseek4).then_some(Yarn {
            factor: self.rope_scaling_factor,
            orig_ctx: self.rope_scaling_orig_ctx,
            attn_factor: self.rope_attn_factor,
            ext_factor: self.rope_yarn_ext_factor,
            beta_fast: self.rope_yarn_beta_fast,
            beta_slow: self.rope_yarn_beta_slow,
            log_mul: self.rope_yarn_log_mul,
            attn_override: self.rope_yarn_attn_factor,
        })
    }

    /// The per-pair rope divisors (`rope_dim / 2` floats) of a qwen2, qwen3, qwen3moe, gpt-oss or
    /// mistral3 file that declares YaRN, or of any model taking run-time YaRN (qwen2, qwen3,
    /// qwen3moe and smollm3), which the runner binds as `Op::Rope::freq_factors` on every layer
    /// that ropes (smollm3's NoPE layers emit no rope); `None` for every other model. The angle
    /// half of llama.cpp's `rope_yarn`; the magnitude half is [`Config::yarn_score_gain_for`].
    pub fn yarn_rope_divisors(&self) -> Option<Vec<f32>> {
        self.generic_yarn()
            .map(|y| y.divisors(self.rope_dim, self.rope_theta))
    }

    /// Whether layer `il` ropes at `1 / rope_linear_factor` (gemma3's global layers under `linear`
    /// scaling): the sliding-window layers keep their angles.
    pub fn layer_linear_rope(&self, il: usize) -> bool {
        self.rope_linear_factor != 1.0 && !self.is_swa_layer(il)
    }

    /// The per-pair rope divisors (`rope_dim / 2` floats, all `rope_linear_factor`) of a gemma3
    /// file declaring `linear` scaling, which the runner binds as `Op::Rope::freq_factors` on the
    /// layers [`Config::layer_linear_rope`] names; `None` for every other model.
    pub fn linear_rope_divisors(&self) -> Option<Vec<f32>> {
        (self.rope_linear_factor != 1.0).then(|| vec![self.rope_linear_factor; self.rope_dim / 2])
    }

    /// The factor the attention score scale takes for the magnitude ggml's rope gives a YaRN
    /// file's `cos` and `sin` (`Yarn::score_gain`); exactly `1.0` for every model whose rope is
    /// not YaRN on the generic path.
    pub fn yarn_score_gain(&self) -> f32 {
        self.generic_yarn().map_or(1.0, |y| y.score_gain())
    }

    /// [`Config::yarn_score_gain`] for layer `il`: exactly `1.0` on a NoPE layer, which ropes
    /// nothing in llama.cpp (`n_rot = 0`), so YaRN's magnitude never reaches its score. Every
    /// other layer takes the whole-model gain, bit for bit.
    pub fn yarn_score_gain_for(&self, il: usize) -> f32 {
        if self.is_nope_layer(il) {
            1.0
        } else {
            self.yarn_score_gain()
        }
    }

    /// Switch on the run-time YaRN `rope` asks for (`rope.scaling = yarn`), through the same fields
    /// and so the same divisors and score gain a file declaring YaRN gets
    /// ([`Config::yarn_rope_divisors`], [`Config::yarn_score_gain_for`]). `rope.scaling = file`
    /// changes nothing.
    ///
    /// Refused, naming the keys: an invalid request ([`RopeCfg::yarn_opt_in`]); an arch outside
    /// [`crate::yarn::opt_in_supported`]; a file that already changes an angle (declared YaRN or
    /// a `rope_freqs.weight` tensor; a declared `linear` factor other than 1 is refused when the
    /// file loads, on these archs), since two scalings would compound where llama.cpp applies
    /// one; and a rope narrower than the head, as for a file declaring YaRN, since the magnitude
    /// reaches the attention score and is exact only when the rope covers the head.
    pub(super) fn apply_rope_opt_in(&mut self, g: &Gguf, rope: &RopeCfg) -> Result<()> {
        let Some(want) = rope.yarn_opt_in().map_err(anyhow::Error::msg)? else {
            return Ok(());
        };
        let arch = g.metadata().str("general.architecture").unwrap_or("");
        let yarn = Yarn::opt_in(g, arch, self.n_ctx_train, want.factor, want.orig_ctx)
            .map_err(anyhow::Error::msg)?;
        if self.rope_scaling_yarn {
            bail!(
                "rope.scaling = yarn: the {arch} file already declares YaRN (factor {}); \
                 run-time YaRN needs a file with none (set rope.scaling = file)",
                self.rope_scaling_factor
            );
        }
        if g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
            bail!(
                "rope.scaling = yarn: the {arch} file carries rope_freqs.weight, which already \
                 divides its rope angles; run-time YaRN needs a file with none (set \
                 rope.scaling = file)"
            );
        }
        if self.rope_dim != self.head_dim {
            bail!(
                "rope.scaling = yarn: {arch} ropes {} dims of heads of {}; YaRN's magnitude \
                 reaches the attention score, which is exact only when the rope covers the whole \
                 head",
                self.rope_dim,
                self.head_dim
            );
        }
        self.rope_scaling_yarn = true;
        self.rope_scaling_factor = yarn.factor;
        self.rope_scaling_orig_ctx = yarn.orig_ctx;
        self.rope_attn_factor = yarn.attn_factor;
        self.rope_yarn_ext_factor = yarn.ext_factor;
        self.rope_yarn_beta_fast = yarn.beta_fast;
        self.rope_yarn_beta_slow = yarn.beta_slow;
        Ok(())
    }
}
