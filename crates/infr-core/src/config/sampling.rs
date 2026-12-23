//! Process-default sampling and the ranges its values must lie in.

use super::partial::cfg_struct;
use super::ConfigError;

/// The `temperature` values a sampler accepts. Shared with the server's request check so a value
/// refused there is refused in the config, and the reverse.
pub const TEMPERATURE_RANGE: std::ops::RangeInclusive<f32> = 0.0..=2.0;

/// The `top_p` values a sampler accepts; shared with the server like [`TEMPERATURE_RANGE`].
pub const TOP_P_RANGE: std::ops::RangeInclusive<f32> = 0.0..=1.0;

cfg_struct! {
    /// Process-default sampling. A server request's `RequestCtx` still layers OVER this, exactly
    /// as it layered over `Sampler::from_env()` in the past — that precedence is unchanged.
    SamplingCfg / PartialSamplingCfg {
        /// `INFR_TEMP`. `0.0` = greedy: the doc contract that keeps library callers and the
        /// goldens deterministic.
        temp: f32 = 0.0,
        /// `INFR_TOP_K`.
        top_k: usize = 20,
        /// `INFR_TOP_P`.
        top_p: f32 = 0.95,
        /// `INFR_SEED`. Deliberately `Option`: the knob has TWO defaults in the tree (wall-clock
        /// nanos in `seed_rng`, `42` in the CLI/diffusion paths) and BOTH stay at their sites.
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
        in_range("sampling.top_p", self.top_p, &TOP_P_RANGE)
    }
}
