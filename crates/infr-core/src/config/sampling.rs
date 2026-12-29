//! Process-default sampling and the ranges its values must lie in.

use super::ConfigError;
use super::partial::cfg_struct;

/// The `temperature` values a sampler accepts. Shared with the server's request check so a value
/// refused there is refused in the config, and the reverse.
pub const TEMPERATURE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

/// The `top_p` values a sampler accepts; shared with the server like [`TEMPERATURE_RANGE`].
pub const TOP_P_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;

/// The `min_p` values a sampler accepts; shared with the server like [`TEMPERATURE_RANGE`].
pub const MIN_P_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;

/// The OpenAI `presence_penalty` / `frequency_penalty` values a sampler accepts; shared with the
/// server like [`TEMPERATURE_RANGE`].
pub const PENALTY_RANGE: std::ops::RangeInclusive<f32> = -2.0..=2.0;

/// Upper bound for `repeat_last_n`, matching llama.cpp's signed 32-bit window size.
pub const MAX_REPEAT_LAST_N: usize = i32::MAX as usize;

/// Whether `repeat_penalty` is valid (finite, strictly positive, with a finite reciprocal).
pub fn valid_repeat_penalty(p: f32) -> bool {
    p.is_finite() && p > 0.0 && (1.0_f32 / p).is_finite()
}

cfg_struct! {
    /// Process-default sampling. A server request's `RequestCtx` layers OVER this.
    SamplingCfg / PartialSamplingCfg {
        /// `INFR_TEMP`. `0.0` = greedy: the doc contract that keeps library callers and the
        /// goldens deterministic.
        temp: f32 = 0.0,
        /// `INFR_TOP_K`.
        top_k: usize = 20,
        /// `INFR_TOP_P`.
        top_p: f32 = 0.95,
        /// `INFR_MIN_P`. `0.0` = disabled.
        min_p: f32 = 0.0,
        /// `INFR_REPEAT_PENALTY`. `1.0` = disabled.
        repeat_penalty: f32 = 1.0,
        /// `INFR_REPEAT_LAST_N`. `64` matches llama.cpp; `0` disables `repeat_penalty`.
        repeat_last_n: usize = 64,
        /// `INFR_FREQUENCY_PENALTY`. `0.0` = disabled.
        frequency_penalty: f32 = 0.0,
        /// `INFR_PRESENCE_PENALTY`. `0.0` = disabled.
        presence_penalty: f32 = 0.0,
        /// `INFR_SEED`. Deliberately `Option`: each reader has its own fallback (the wall clock
        /// in `seed_rng`, a fixed seed in `infr bench` and the diffusion chat).
        seed: Option<u64> = None,
        /// `INFR_MAX_NEW`.
        max_new: usize = 2048,
        /// `INFR_IGNORE_EOS`.
        ignore_eos: bool = false,
        /// `INFR_THINK`: let the model think, where its template supports it.
        think: bool = true,
    }
}

impl SamplingCfg {
    /// Refuse a value the sampler would silently misread (`NaN` temperature samples at 1, `NaN`
    /// top-p never cuts). Runs on the merged config, so a value from the file, the environment, a
    /// flag or `--set` is checked by the same code.
    pub fn validate(&self) -> Result<(), ConfigError> {
        let in_range = |path: &str, v: f32, range: &std::ops::RangeInclusive<f32>| {
            if range.contains(&v) {
                Ok(())
            } else {
                Err(ConfigError::Value {
                    path: path.to_string(),
                    message: format!(
                        "must be between {} and {}, got {v}",
                        range.start(),
                        range.end()
                    ),
                })
            }
        };
        in_range("sampling.temp", self.temp, &TEMPERATURE_RANGE)?;
        in_range("sampling.top_p", self.top_p, &TOP_P_RANGE)?;
        in_range("sampling.min_p", self.min_p, &MIN_P_RANGE)?;
        in_range(
            "sampling.frequency_penalty",
            self.frequency_penalty,
            &PENALTY_RANGE,
        )?;
        in_range(
            "sampling.presence_penalty",
            self.presence_penalty,
            &PENALTY_RANGE,
        )?;
        if !valid_repeat_penalty(self.repeat_penalty) {
            return Err(ConfigError::Value {
                path: "sampling.repeat_penalty".to_string(),
                message: format!(
                    "must be finite and > 0 with a finite reciprocal, got {}",
                    self.repeat_penalty
                ),
            });
        }
        if self.repeat_last_n > MAX_REPEAT_LAST_N {
            return Err(ConfigError::Value {
                path: "sampling.repeat_last_n".to_string(),
                message: format!(
                    "must be at most {MAX_REPEAT_LAST_N}, got {}",
                    self.repeat_last_n
                ),
            });
        }
        Ok(())
    }
}
