//! YaRN rope scaling, derived the way llama.cpp derives it, for every arch that applies it.
//!
//! llama.cpp has one YaRN path (`llama_model::load_hparams` → `llama-context.cpp` →
//! `ggml_rope_ext`) and its rope does two things with it:
//!
//! - **The angle**: a blend of the plain angle and the angle divided by the factor, ramped by pair
//!   index between two correction dims ([`yarn_freq_divisors`]). Every backend's rope takes it as
//!   the per-pair divisor `Op::Rope::freq_factors` already carries.
//! - **The magnitude**: both `cos` and `sin` are multiplied by [`Yarn::magnitude`]. No backend's
//!   rope has a magnitude input, so the seam folds it into the attention score instead (see
//!   [`Yarn::score_gain`]).
//!
//! DeepSeek's MLA reads the same divisors and its own magnitude (`Config::mla_rope_magnitude`);
//! the arithmetic below is the one both use.

use crate::{meta_f64, meta_u64, meta_value_kind};
use anyhow::{Result, bail};
use infr_core::WeightSource;
use infr_gguf::Gguf;

/// The ramp corners `llama_hparams` starts from (`yarn_beta_fast` / `yarn_beta_slow`,
/// `src/llama-hparams.h`), which a file overrides with `rope.scaling.yarn_beta_fast` / `_slow`.
pub const YARN_BETA_FAST: f32 = 32.0;
pub const YARN_BETA_SLOW: f32 = 1.0;

/// The `ext_factor` `llama-context.cpp` resolves for a `"yarn"` type when no
/// `rope.scaling.yarn_ext_factor` is given: the full ramp.
pub const YARN_EXT_FACTOR: f32 = 1.0;

/// The archs whose files may declare YaRN on the generic path (`Config::yarn_rope_divisors`,
/// `Config::yarn_score_gain_for`): every layer ropes the whole head with one base, which is what
/// lets the magnitude fold into the attention score. [`OPT_IN_ARCHS`] adds smollm3, whose NoPE
/// layers rope nothing and so take no magnitude (the per-layer gain).
const GENERIC_ARCHS: [&str; 5] = [
    crate::arch::QWEN2,
    crate::arch::QWEN3,
    crate::arch::QWEN3_MOE,
    crate::arch::GPT_OSS,
    crate::arch::MISTRAL3,
];

/// The archs that take run-time YaRN (`rope.scaling = yarn`): the generic ones, and smollm3, whose
/// NoPE layers rope nothing and so take no YaRN magnitude either (`Config::yarn_score_gain_for`).
const OPT_IN_ARCHS: [&str; 4] = [
    crate::arch::QWEN2,
    crate::arch::QWEN3,
    crate::arch::QWEN3_MOE,
    crate::arch::SMOLLM3,
];

/// Whether `arch` takes run-time YaRN.
pub fn opt_in_supported(arch: &str) -> bool {
    OPT_IN_ARCHS.contains(&arch)
}

/// What a YaRN file declares, and what llama.cpp resolves it to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Yarn {
    /// `rope.scaling.factor`, else `rope.scale_linear`.
    pub factor: f32,
    /// `rope.scaling.original_context_length`, else the trained context (`n_ctx_orig_yarn`).
    pub orig_ctx: usize,
    /// `rope.scaling.attn_factor` (`hparams.rope_attn_factor`).
    pub attn_factor: f32,
    /// How much of the ramp applies: `rope.scaling.yarn_ext_factor`, else [`YARN_EXT_FACTOR`].
    pub ext_factor: f32,
    /// `rope.scaling.yarn_beta_fast`, else [`YARN_BETA_FAST`].
    pub beta_fast: f32,
    /// `rope.scaling.yarn_beta_slow`, else [`YARN_BETA_SLOW`].
    pub beta_slow: f32,
    /// `rope.scaling.yarn_log_multiplier`, which only `mistral3` among these archs reads
    /// (`mistral3.cpp`); 0 is llama.cpp's "not set".
    pub log_mul: f32,
    /// `rope.scaling.yarn_attn_factor` of a `mistral3` file, which llama.cpp takes as the rope's
    /// attention factor when [`Yarn::ext_factor`] is 0; 1 on the other archs.
    pub attn_override: f32,
}

/// Read `{arch}.rope.scaling.factor`, else `{arch}.rope.scale_linear`, treating absent or zero
/// as `1.0` (no scaling, matching llama.cpp's `load_hparams`). Refuses any non-finite,
/// non-positive, or subnormal factor whose reciprocal overflows `f32`, naming the key it came
/// from.
pub fn rope_scaling_factor(g: &Gguf, arch: &str) -> Result<f32> {
    let mut key = format!("{arch}.rope.scaling.factor");
    let mut raw = meta_f64(g, &key)?;
    if raw.is_none() {
        key = format!("{arch}.rope.scale_linear");
        raw = meta_f64(g, &key)?;
    }
    let factor = raw.filter(|&f| f != 0.0).unwrap_or(1.0) as f32;
    if !(factor > 0.0 && factor.is_finite() && (1.0 / factor).is_finite()) {
        bail!("{key} = {factor} is not a finite positive number with a finite reciprocal");
    }
    Ok(factor)
}

impl Yarn {
    /// The YaRN a file of `arch` declares on the generic path, or `None` for an arch that does not
    /// apply it here, a type other than `"yarn"`, an `ext_factor` of 0 (which makes it plain
    /// `linear` scaling, applied to `mistral3` alone), or a file whose factor and `attn_factor`
    /// are both 1 (the rope is then plain).
    ///
    /// `rope.scaling.yarn_attn_factor` is read for `mistral3` alone, and counts only with an
    /// `ext_factor` of 0: with a non-zero one, `llama_model::get_yarn_attn_factor` returns its
    /// own value instead of that key's.
    pub(crate) fn declared(g: &Gguf, arch: &str, n_ctx_train: usize) -> Result<Option<Self>> {
        if !GENERIC_ARCHS.contains(&arch) {
            return Ok(None);
        }
        let mk = |k: &str| format!("{arch}.{k}");
        let type_key = mk("rope.scaling.type");
        let Some(ty_val) = g.metadata().get(&type_key) else {
            return Ok(None);
        };
        let Some(ty) = ty_val.as_str() else {
            bail!("{type_key} is {}, not a string", meta_value_kind(ty_val));
        };
        if ty != "yarn" {
            return Ok(None);
        }
        let factor = rope_scaling_factor(g, arch)?;
        let yarn = Self::with_file_knobs(g, arch, factor, n_ctx_train, YARN_EXT_FACTOR, false)?;
        let no_ramp = yarn.ext_factor == 0.0;
        let plain =
            factor == 1.0 && yarn.attn_factor == 1.0 && (!no_ramp || yarn.attn_override == 1.0);
        if (no_ramp && arch != crate::arch::MISTRAL3) || plain {
            return Ok(None);
        }
        Ok(Some(yarn))
    }

    /// A YaRN of `factor` with every other knob read from the file as `load_hparams` reads it:
    /// the original context (`rope.scaling.original_context_length`, else `n_ctx_train`), the
    /// extrapolation mix (`unset_ext` when absent or negative: [`YARN_EXT_FACTOR`] for a `"yarn"`
    /// file, `0.0` otherwise), `rope.scaling.attn_factor` and the two ramp corners. Whether the
    /// file declares YaRN does not matter here; the callers decide that.
    ///
    /// `rope.scaling.yarn_attn_factor` is read when `read_attn_override` is true (on `mistral3`,
    /// the only generic arch that keeps an `ext_factor` of 0, and on the `deepseek2` family).
    pub(crate) fn with_file_knobs(
        g: &Gguf,
        arch: &str,
        factor: f32,
        n_ctx_train: usize,
        unset_ext: f32,
        read_attn_override: bool,
    ) -> Result<Self> {
        let mk = |k: &str| format!("{arch}.{k}");
        // A negative `ext_factor` is llama.cpp's "not set", which a `"yarn"` type resolves to 1
        // (`YARN_EXT_FACTOR`) and every other type to 0.
        let ext_raw = meta_f64(g, &mk("rope.scaling.yarn_ext_factor"))?.map_or(-1.0, |e| e as f32);
        if !ext_raw.is_finite() {
            bail!(
                "{} = {ext_raw} is not a finite number",
                mk("rope.scaling.yarn_ext_factor")
            );
        }
        let ext_factor = if ext_raw < 0.0 { unset_ext } else { ext_raw };
        let attn_factor = meta_f64(g, &mk("rope.scaling.attn_factor"))?.map_or(1.0, |a| a as f32);
        let orig_ctx = meta_u64(g, &mk("rope.scaling.original_context_length"))?
            .filter(|&n| n != 0)
            .map_or(n_ctx_train, |n| n as usize);
        let knob = |key: &str, default: f32| -> Result<f32> {
            Ok(meta_f64(g, &mk(key))?.map_or(default, |b| b as f32))
        };
        let log_mul = if arch == crate::arch::MISTRAL3 {
            knob("rope.scaling.yarn_log_multiplier", 0.0)?
        } else {
            0.0
        };
        let attn_override = if arch == crate::arch::MISTRAL3 || read_attn_override {
            knob("rope.scaling.yarn_attn_factor", 1.0)?
        } else {
            1.0
        };
        Ok(Self {
            factor,
            orig_ctx,
            attn_factor,
            ext_factor,
            beta_fast: knob("rope.scaling.yarn_beta_fast", YARN_BETA_FAST)?,
            beta_slow: knob("rope.scaling.yarn_beta_slow", YARN_BETA_SLOW)?,
            log_mul,
            attn_override,
        })
    }

    /// The YaRN `--rope-scaling yarn --rope-scale <factor> --yarn-orig-ctx <orig_ctx>` gives a
    /// file of `arch`, resolved as `llama-context.cpp` resolves a user-set one: the extrapolation
    /// mix and the ramp corners the command line does not carry come from the file as
    /// [`Yarn::declared`] reads them, and the original context is the request's, else the file's
    /// `original_context_length`, else `n_ctx_train` (`cparams.n_ctx_orig_yarn`).
    ///
    /// `rope.scaling.attn_factor` is read the same way but is always 1 here: `Config::from_gguf`
    /// refuses a file that sets it without declaring YaRN (`refuse_unapplied_rope`), so a file
    /// reaching this has none.
    ///
    /// Errors for an arch outside [`opt_in_supported`], and for a file whose
    /// `rope.scaling.yarn_ext_factor` is 0, which llama.cpp then runs as plain `linear` scaling.
    pub(crate) fn opt_in(
        g: &Gguf,
        arch: &str,
        n_ctx_train: usize,
        factor: f32,
        orig_ctx: Option<usize>,
    ) -> Result<Self, String> {
        if !opt_in_supported(arch) {
            return Err(format!(
                "rope.scaling = yarn: not applied to {arch} models (supported: {})",
                OPT_IN_ARCHS.join(", ")
            ));
        }
        let mut yarn = Self::with_file_knobs(g, arch, factor, n_ctx_train, YARN_EXT_FACTOR, false)
            .map_err(|e| e.to_string())?;
        if let Some(n) = orig_ctx {
            yarn.orig_ctx = n;
        }
        if yarn.ext_factor == 0.0 {
            return Err(format!(
                "rope.scaling = yarn: {arch}.rope.scaling.yarn_ext_factor is 0, which llama.cpp \
                 runs as plain linear scaling, and infr does not apply that to {arch}"
            ));
        }
        Ok(yarn)
    }

    /// The per-pair divisors of a rope of `n_rot` dims at base `base`: [`yarn_freq_divisors`] with
    /// this file's parameters.
    pub(crate) fn divisors(&self, n_rot: usize, base: f32) -> Vec<f32> {
        yarn_freq_divisors(
            n_rot,
            base,
            self.orig_ctx,
            self.factor,
            self.ext_factor,
            self.beta_fast,
            self.beta_slow,
        )
    }

    /// The magnitude ggml's rope gives `cos` and `sin`, in the order and precision llama.cpp
    /// computes it:
    ///
    /// - `llama_model::get_yarn_attn_factor` returns `get_mscale(factor, 1)` =
    ///   `1 + 0.1·ln(factor)`, divided by `get_mscale(factor, log_mul)` when the file carries a
    ///   `yarn_log_multiplier` (`mistral3`), or [`Yarn::attn_override`] when `ext_factor` is 0;
    /// - when `ext_factor != 0`, `llama-context.cpp` multiplies that by
    ///   `1 / (1 + 0.1·ln(factor))`, cancelling the factor ggml adds back;
    /// - either way it multiplies by `rope.scaling.attn_factor`;
    /// - `rope_yarn` multiplies in `1 + 0.1·ln(1 / freq_scale)` when `ext_factor != 0`.
    ///
    /// So without a log multiplier the result is `attn_factor · (1 + 0.1·ln(factor))` up to
    /// those roundings.
    pub(crate) fn magnitude(&self) -> f32 {
        if self.ext_factor == 0.0 {
            return self.attn_override * self.attn_factor;
        }
        let ln = infr_core::math::ln;
        let freq_scale = 1.0 / self.factor;
        let factor = 1.0 / freq_scale;
        let get_mscale = |mscale: f32| {
            if factor <= 1.0 {
                1.0
            } else {
                0.1 * mscale * ln(factor) + 1.0
            }
        };
        let yarn = if self.log_mul == 0.0 {
            get_mscale(1.0)
        } else {
            get_mscale(1.0) / get_mscale(self.log_mul)
        };
        let attn_factor = yarn * (1.0 / (1.0 + 0.1 * ln(factor))) * self.attn_factor;
        attn_factor * (1.0 + 0.1 * ln(1.0 / freq_scale))
    }

    /// The factor the attention score takes for ggml's rope magnitude: `m` on the query's rotary
    /// half and `m` on the key's multiply into `m²` on their dot product.
    ///
    /// Exact only where the rotary half is the whole head (`rope_dim == head_dim`), so that no
    /// unrotated dims contribute to the score unscaled; the loader refuses a YaRN file whose rope
    /// is narrower. Folding it into the score scale rather than the rope keeps every backend's
    /// rope kernel unchanged, and rope being linear, both orders agree to f32 rounding.
    pub(crate) fn score_gain(&self) -> f32 {
        let m = self.magnitude();
        m * m
    }
}

/// The YaRN per-pair rope frequency DIVISORS (`n_rot / 2` floats) for an `Op::Rope`'s
/// `freq_factors`: pair `p`'s angle is the plain `pos · base^(-2p/n_rot)` divided by entry `p`.
///
/// Ported from ggml's `rope_yarn` (`ggml/src/ggml-cpu/ops.cpp`). ggml blends the interpolated and
/// extrapolated angles, `θ = fs·θe·(1 − m) + θe·m` with `fs = freq_scale = 1/factor` and
/// `m = ext_factor · rope_yarn_ramp(corr_dims, 2p)`, which is `θe / (1 / (fs + (1 − fs)·m))` — so
/// the divisor is `1 / (fs + (1 − fs)·m)`: 1 on the high-frequency pairs below the ramp, `factor`
/// past it at `ext_factor = 1`. `corr_dims` is `ggml_rope_yarn_corr_dims` with ggml's default
/// truncation (start floored, end ceiled), and `n_ctx_orig` is the ramp's original context. Both
/// corners are clamped into `[0, n_rot)`, where ggml clamps only the start's floor and the end's
/// ceiling; the two agree unless the corrected start lies past the last pair or the end before the
/// first.
///
/// This is only the ANGLE half of `rope_yarn`: its magnitude factor `mscale` is not represented.
/// Each caller says where it goes for its arch: the MLA runner applies it separately
/// (`Config::mla_rope_magnitude`), the generic path folds it into the attention score
/// ([`Yarn::score_gain`]).
pub fn yarn_freq_divisors(
    n_rot: usize,
    base: f32,
    n_ctx_orig: usize,
    factor: f32,
    ext_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    if n_rot < 2 {
        return Vec::new();
    }
    let hi = i64::try_from(n_rot - 1).unwrap_or(i64::MAX);
    let n_rot = n_rot as f32;
    let n_ctx_orig = n_ctx_orig as f32;
    let freq_scale = 1.0 / factor;
    // corr_dim(n_rot): the dim below which the ramp is fully active — `ggml_rope_yarn_corr_dim`.
    let ln = infr_core::math::ln;
    let corr = |nr: f32| n_rot * ln(n_ctx_orig / (nr * std::f32::consts::TAU)) / (2.0 * ln(base));
    let start = (corr(beta_fast).floor() as i64).clamp(0, hi);
    let end = (corr(beta_slow).ceil() as i64).clamp(0, hi);
    let span = ((end - start) as f32).max(0.001);
    (0..(n_rot as usize / 2))
        .map(|p| {
            let ramp = 1.0 - (((p as f32) - start as f32) / span).clamp(0.0, 1.0);
            let s = freq_scale + (1.0 - freq_scale) * (ramp * ext_factor);
            1.0 / s
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A qwen3-style rope: head 128, base 1e6, original context 8192, factor 4, ggml's default
    /// corners. Every number below is written out from llama.cpp's formulas in f64, apart from
    /// the code under test:
    ///
    /// - `corr_dim(nr) = 128 · ln(8192 / (nr · 2π)) / (2 · ln 1e6)`: 32 gives 17.17 and 1 gives
    ///   33.23, so the ramp runs from dim 17 (floor) to dim 34 (ceil);
    /// - pair `p` has `ramp = 1 − clamp((p − 17) / 17, 0, 1)`, and the divisor is
    ///   `1 / (1/4 + (3/4) · ramp)`;
    /// - `mscale = 1 + 0.1 · ln 4`.
    fn qwen3_style() -> Yarn {
        Yarn {
            factor: 4.0,
            orig_ctx: 8192,
            attn_factor: 1.0,
            ext_factor: 1.0,
            beta_fast: 32.0,
            beta_slow: 1.0,
            log_mul: 0.0,
            attn_override: 1.0,
        }
    }

    /// `mistral3`'s two ways off the plain magnitude, written out in f64: a log multiplier
    /// divides `get_mscale(factor, 1)` by `get_mscale(factor, log_mul)`, so a multiplier of 1
    /// leaves a magnitude of 1, and with no ramp the file's `yarn_attn_factor` is the factor.
    #[test]
    fn a_log_multiplier_and_a_missing_ramp_change_the_magnitude() {
        for (log_mul, want) in [
            (1.0, 1.0),
            (0.5, (1.0 + 0.1 * 4f64.ln()) / (1.0 + 0.05 * 4f64.ln())),
        ] {
            let y = Yarn {
                log_mul,
                ..qwen3_style()
            };
            let m = y.magnitude() as f64;
            assert!((m - want).abs() <= 1e-6, "log_mul {log_mul}: {m} vs {want}");
        }
        let y = Yarn {
            ext_factor: 0.0,
            attn_override: 1.5,
            attn_factor: 2.0,
            log_mul: 0.5,
            ..qwen3_style()
        };
        assert_eq!(y.magnitude(), 3.0);
    }

    #[test]
    fn a_qwen3_style_ramp_divides_the_low_frequency_pairs_by_the_factor() {
        let corr =
            |nr: f64| 128.0 * (8192.0 / (nr * std::f64::consts::TAU)).ln() / (2.0 * 1e6f64.ln());
        let (start, end) = (corr(32.0).floor(), corr(1.0).ceil());
        assert_eq!(
            (start, end),
            (17.0, 34.0),
            "the corners the pairs below assume"
        );
        let want: Vec<f64> = (0..64)
            .map(|p| {
                let ramp = 1.0 - ((p as f64 - start) / (end - start)).clamp(0.0, 1.0);
                1.0 / (0.25 + 0.75 * ramp)
            })
            .collect();
        let got = qwen3_style().divisors(128, 1e6);
        assert_eq!(got.len(), want.len());
        for (p, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (*g as f64 - w).abs() <= 1e-6 * w,
                "pair {p}: divisor {g}, llama.cpp's formula {w}"
            );
        }
        // The shape the formula implies: untouched below the ramp, the whole factor past it.
        assert_eq!((got[0], got[17], got[34], got[63]), (1.0, 1.0, 4.0, 4.0));
    }

    #[test]
    fn the_rope_magnitude_is_one_plus_a_tenth_of_the_log_factor() {
        let want = 1.0 + 0.1 * 4f64.ln();
        let m = qwen3_style().magnitude() as f64;
        assert!((m - want).abs() <= 1e-6, "magnitude {m}, formula {want}");
        // `rope.scaling.attn_factor` multiplies it, and its square is the score's gain.
        let y = Yarn {
            attn_factor: 1.5,
            ..qwen3_style()
        };
        let want = 1.5 * (1.0 + 0.1 * 4f64.ln());
        assert!((y.magnitude() as f64 - want).abs() <= 1e-6);
        assert!((y.score_gain() as f64 - want * want).abs() <= 1e-5);
    }

    /// The ramp's `ext_factor` scales its mix: 0 leaves every pair at the plain `factor` divisor
    /// (ggml's `theta_interp`), and the pair below the ramp stays at 1 only for a full ramp.
    #[test]
    fn ext_factor_scales_the_ramp_mix() {
        let half = Yarn {
            ext_factor: 0.5,
            ..qwen3_style()
        }
        .divisors(128, 1e6);
        // Pair 0: ramp 1, mix 0.5: 1 / (1/4 + 3/4 · 0.5).
        assert!((half[0] as f64 - 1.0 / 0.625).abs() <= 1e-6, "{}", half[0]);
        let off = Yarn {
            ext_factor: 0.0,
            ..qwen3_style()
        }
        .divisors(128, 1e6);
        assert!(off.iter().all(|&d| d == 4.0), "{off:?}");
    }

    /// DeepSeek's divisors, before `ext_factor` became a parameter, written out as they were: at
    /// the full ramp they must be bit-identical to what this function now returns.
    #[test]
    fn the_full_ramp_is_bit_identical_to_the_divisors_deepseek_ran_before() {
        let before = |n_rot: usize, base: f32, n_ctx_orig: usize, factor: f32| {
            let n_rot = n_rot as f32;
            let n_ctx_orig = n_ctx_orig as f32;
            let freq_scale = 1.0 / factor;
            let ln = infr_core::math::ln;
            let corr =
                |nr: f32| n_rot * ln(n_ctx_orig / (nr * std::f32::consts::TAU)) / (2.0 * ln(base));
            let start = (corr(32.0).floor() as i64).clamp(0, (n_rot as i64) - 1);
            let end = (corr(1.0).ceil() as i64).clamp(0, (n_rot as i64) - 1);
            let span = ((end - start) as f32).max(0.001);
            (0..(n_rot as usize / 2))
                .map(|p| {
                    let ramp = 1.0 - (((p as f32) - start as f32) / span).clamp(0.0, 1.0);
                    1.0 / (freq_scale + (1.0 - freq_scale) * ramp)
                })
                .collect::<Vec<f32>>()
        };
        for (n_rot, base, orig, factor) in [
            (64, 10000.0, 4096, 40.0),
            (64, 10000.0, 65536, 16.0),
            (64, 160000.0, 65536, 16.0),
            (128, 160000.0, 4096, 4.0),
            (128, 1e6, 8192, 4.0),
        ] {
            let now = yarn_freq_divisors(n_rot, base, orig, factor, YARN_EXT_FACTOR, 32.0, 1.0);
            let (a, b): (Vec<u32>, Vec<u32>) = (
                now.iter().map(|x| x.to_bits()).collect(),
                before(n_rot, base, orig, factor)
                    .iter()
                    .map(|x| x.to_bits())
                    .collect(),
            );
            assert_eq!(
                a, b,
                "n_rot {n_rot} base {base} orig {orig} factor {factor}"
            );
        }
    }

    #[test]
    fn yarn_freq_divisors_handles_zero_and_one_without_panicking() {
        assert!(yarn_freq_divisors(0, 10000.0, 4096, 4.0, 1.0, 32.0, 1.0).is_empty());
        assert!(yarn_freq_divisors(1, 10000.0, 4096, 4.0, 1.0, 32.0, 1.0).is_empty());
    }
}
