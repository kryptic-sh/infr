//! Run-time rope scaling.

use super::partial::cfg_struct;

/// Where a model's rope scaling comes from (`rope.scaling`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RopeScaling {
    /// Whatever the model file declares: no run-time scaling is added.
    #[default]
    File,
    /// Run-time YaRN over a file that declares none, from [`RopeCfg::scale`] and
    /// [`RopeCfg::yarn_orig_ctx`] (llama.cpp's `--rope-scaling yarn --rope-scale N
    /// --yarn-orig-ctx M`).
    Yarn,
}

impl std::str::FromStr for RopeScaling {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, ()> {
        match s.trim().to_ascii_lowercase().as_str() {
            "file" => Ok(Self::File),
            "yarn" => Ok(Self::Yarn),
            _ => Err(()),
        }
    }
}

impl std::fmt::Display for RopeScaling {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::File => "file",
            Self::Yarn => "yarn",
        })
    }
}

/// A resolved run-time YaRN request: what [`RopeCfg::yarn_opt_in`] hands the model loader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct YarnOptIn {
    /// The YaRN factor, above 1.
    pub factor: f32,
    /// The original context the ramp is computed for; `None` is the model's trained context.
    pub orig_ctx: Option<usize>,
}

cfg_struct! {
    /// Run-time rope scaling, for a model whose file declares none. The default leaves every
    /// model exactly as its file declares it.
    RopeCfg / PartialRopeCfg {
        /// `INFR_ROPE_SCALING`: `file` (the default) or `yarn`. A bad value in the environment is
        /// refused, so a typo cannot leave the file's rope in place unnoticed.
        scaling: RopeScaling = RopeScaling::File,
        /// `INFR_ROPE_SCALE`: the YaRN factor. Required, and above 1, with `scaling = yarn`;
        /// refused without it.
        scale: Option<f32> = None,
        /// `INFR_ROPE_YARN_ORIG_CTX`: the context the model was trained for, which YaRN's ramp
        /// is computed against. `None` is the model's trained context length. Refused without
        /// `scaling = yarn`.
        yarn_orig_ctx: Option<usize> = None,
    }
}

impl RopeCfg {
    /// The run-time YaRN this configuration asks for, `None` for `rope.scaling = file`.
    ///
    /// Errors, naming the key, when `scale` or `yarn_orig_ctx` is set without `yarn` (a typo must
    /// not silently do nothing), when `yarn` has no `scale` or one that is not a finite number
    /// above 1, or when `yarn_orig_ctx` is 0.
    pub fn yarn_opt_in(&self) -> Result<Option<YarnOptIn>, String> {
        if self.scaling == RopeScaling::File {
            if self.scale.is_some() {
                return Err("rope.scale is set but rope.scaling is not `yarn`".to_string());
            }
            if self.yarn_orig_ctx.is_some() {
                return Err("rope.yarn_orig_ctx is set but rope.scaling is not `yarn`".to_string());
            }
            return Ok(None);
        }
        let factor = self
            .scale
            .ok_or_else(|| "rope.scaling = yarn needs rope.scale".to_string())?;
        if !(factor.is_finite() && factor > 1.0) {
            return Err(format!(
                "rope.scale = {factor}: YaRN needs a finite factor above 1"
            ));
        }
        if self.yarn_orig_ctx == Some(0) {
            return Err("rope.yarn_orig_ctx = 0: expected a context length".to_string());
        }
        Ok(Some(YarnOptIn {
            factor,
            orig_ctx: self.yarn_orig_ctx,
        }))
    }
}
